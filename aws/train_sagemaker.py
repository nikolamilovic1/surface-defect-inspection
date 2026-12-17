"""Train on Amazon SageMaker: upload the data to S3, run `sdi.train` as a training job, fetch the model.

    python aws/train_sagemaker.py --bucket <your-bucket> --role <SageMaker execution role ARN>
    python aws/train_sagemaker.py --local --epochs 1 --epoch-size 16 --limit 64   # test it in Docker first

What happens:
1. The KolektorSDD2 folders are uploaded once to s3://<bucket>/kolektorsdd2/ (skipped if present).
2. A training job runs the same `python -m sdi.train` as locally, inside AWS's PyTorch training
   container on a GPU instance, then `python -m sdi.evaluate` on the test split. Managed spot
   capacity is used by default (often ~70% cheaper); SageMaker restarts the job if the instance
   is reclaimed. Only sdi/ and requirements.txt are uploaded as the job's code.
3. SageMaker copies the model folder (model.pt, history.json, test_metrics.json) to S3 as
   model.tar.gz; this script downloads and unpacks it into runs/sagemaker/.

--local runs the same job through the SDK's local mode: the CPU build of the same AWS image starts
in Docker on this machine, the data folder is mounted as the train channel, and model.tar.gz is
unpacked into runs/sagemaker-local/. It needs no AWS account and costs nothing.

Costs money: an ml.g4dn.xlarge is about $0.74 an hour on demand in us-east-1 and less on spot.
Set a budget alarm before the first run, and delete the bucket when you no longer need it.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# CPU build of the image SageMaker runs, on ECR Public: pulling it needs no AWS account.
LOCAL_IMAGE = "public.ecr.aws/deep-learning-containers/pytorch-training:{version}-cpu-{py}-ubuntu22.04-sagemaker"


def upload_dataset(session, local: Path, bucket: str, prefix: str) -> str:
    """Upload train/ and test/ unless the prefix already holds files; returns the S3 URI."""
    s3 = session.boto_session.client("s3")
    existing = s3.list_objects_v2(Bucket=bucket, Prefix=f"{prefix}/train/", MaxKeys=1)
    if existing.get("KeyCount", 0) == 0:
        print(f"Uploading {local} to s3://{bucket}/{prefix}/ ...", flush=True)
        session.upload_data(str(local), bucket=bucket, key_prefix=prefix)
    return f"s3://{bucket}/{prefix}"


def stage_code(folder: Path) -> Path:
    """Copy only what the job needs (the package and its requirements), not data, runs or .venv."""
    shutil.copytree(ROOT / "sdi", folder / "sdi", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "requirements.txt", folder / "requirements.txt")
    return folder


def job_command(args, workers: int) -> str:
    """Train, then score the test split; both read the folders SageMaker sets in the container."""
    limit = f" --limit {args.limit}" if args.limit else ""
    return (
        f"python -m sdi.train --epochs {args.epochs} --epoch-size {args.epoch_size}"
        f" --architecture {args.architecture} --workers {workers}{limit}"
        " && python -m sdi.evaluate --checkpoint $SM_MODEL_DIR/model.pt --data $SM_CHANNEL_TRAIN"
        f" --workers {workers}{limit}"
    )


def unpack(archive: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(out, filter="data")


def clean_up_local(folder: Path, image: str) -> None:
    """Remove what local mode leaves behind: the stopped container, its network, and the working
    folder, where the container (it runs as root) owns some files."""
    compose = folder / "docker-compose.yaml"
    if compose.exists():
        subprocess.run(["docker", "compose", "-f", str(compose), "down"], check=False, capture_output=True)
    subprocess.run(["docker", "run", "--rm", "-v", f"{folder}:/work", image, "chmod", "-R", "a+rwX", "/work"],
                   check=False, capture_output=True)
    shutil.rmtree(folder, ignore_errors=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local", action="store_true", help="run the job in Docker here (SageMaker local mode)")
    parser.add_argument("--bucket", help="S3 bucket for the data and the model (not needed with --local)")
    parser.add_argument("--role", help="ARN of an IAM role SageMaker may assume (not needed with --local)")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--data", default=str(ROOT / "data" / "KolektorSDD2"))
    parser.add_argument("--instance-type", default="ml.g4dn.xlarge")
    parser.add_argument("--no-spot", action="store_true", help="on-demand instead of managed spot capacity")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--epoch-size", type=int, default=480, help="images drawn per epoch")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N images of each split (smoke tests)")
    parser.add_argument("--architecture", default="unet", choices=["unet", "deeplabv3plus"])
    parser.add_argument("--workers", type=int, help="data-loading processes (default: 4; 0 with --local)")
    parser.add_argument("--pytorch-version", default="2.8.0")
    parser.add_argument("--py-version", default="py312")
    parser.add_argument("--image", help="training image; default: AWS's PyTorch image for the instance type")
    args = parser.parse_args(argv)
    if not args.local and not (args.bucket and args.role):
        parser.error("--bucket and --role are required unless --local is given")

    from sagemaker.train import ModelTrainer
    from sagemaker.train.configs import Compute, InputData, SourceCode, StoppingCondition
    from sagemaker.train.model_trainer import Mode

    # Docker gives a container 64 MB of shared memory and local mode cannot raise it, which is too
    # little for DataLoader worker processes (they die with a bus error). SageMaker instances have plenty.
    workers = args.workers if args.workers is not None else (0 if args.local else 4)
    command = job_command(args, workers)
    if args.local:
        # No session: with a local data folder and an image already pulled, local mode makes no AWS
        # calls and passes no credentials into the container.
        image = args.image or LOCAL_IMAGE.format(version=args.pytorch_version, py=args.py_version)
        work = Path(tempfile.mkdtemp(prefix=".sagemaker-local-", dir=ROOT / "runs"))
        try:
            with tempfile.TemporaryDirectory() as code:
                trainer = ModelTrainer(
                    training_mode=Mode.LOCAL_CONTAINER,
                    local_container_root=str(work),
                    training_image=image,
                    source_code=SourceCode(source_dir=str(stage_code(Path(code))), requirements="requirements.txt", command=command),
                    compute=Compute(instance_type="local_cpu", instance_count=1),
                    base_job_name=f"defect-{args.architecture}",
                )
                archive = trainer.train(
                    input_data_config=[InputData(channel_name="train", data_source=str(Path(args.data).resolve()))],
                    wait=True,
                )
            out = ROOT / "runs" / "sagemaker-local"
            unpack(Path(archive.removeprefix("file://")), out)
        finally:
            clean_up_local(work, image)
        print(f"Local training job {trainer.latest_local_training_result.training_job_name}: unpacked to {out}")
        return

    import boto3
    from sagemaker.core import image_uris
    from sagemaker.core.helper.session_helper import Session

    session = Session(boto_session=boto3.Session(region_name=args.region))
    data_uri = upload_dataset(session, Path(args.data), args.bucket, "kolektorsdd2")
    image = args.image or image_uris.retrieve(
        framework="pytorch",
        region=args.region,
        version=args.pytorch_version,
        py_version=args.py_version,
        instance_type=args.instance_type,
        image_scope="training",
    )
    spot = not args.no_spot
    with tempfile.TemporaryDirectory() as code:
        trainer = ModelTrainer(
            training_image=image,
            source_code=SourceCode(source_dir=str(stage_code(Path(code))), requirements="requirements.txt", command=command),
            compute=Compute(instance_type=args.instance_type, instance_count=1, enable_managed_spot_training=spot),
            stopping_condition=StoppingCondition(
                max_runtime_in_seconds=2 * 3600,
                max_wait_time_in_seconds=4 * 3600 if spot else None,
            ),
            role=args.role,
            base_job_name=f"defect-{args.architecture}",
            sagemaker_session=session,
        )
        trainer.train(input_data_config=[InputData(channel_name="train", data_source=data_uri)], wait=True)

    job = trainer.latest_training_job
    artifact = job.model_artifacts.s3_model_artifacts
    out = ROOT / "runs" / "sagemaker"
    bucket, key = artifact.removeprefix("s3://").split("/", 1)
    out.mkdir(parents=True, exist_ok=True)
    session.boto_session.client("s3").download_file(bucket, key, str(out / "model.tar.gz"))
    unpack(out / "model.tar.gz", out)
    seconds = getattr(job, "billable_time_in_seconds", None)
    print(f"Training job {job.training_job_name}: billable {seconds} s")
    print(f"Model artifacts: {artifact}\nUnpacked to {out}")


if __name__ == "__main__":
    main()
