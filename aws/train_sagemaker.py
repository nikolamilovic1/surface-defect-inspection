"""Train on Amazon SageMaker: upload the data to S3, run `sdi.train` as a training job, fetch the model.

    python aws/train_sagemaker.py --bucket <your-bucket> --role <SageMaker execution role ARN>

What happens:
1. The KolektorSDD2 folders are uploaded once to s3://<bucket>/kolektorsdd2/ (skipped if present).
2. A training job runs the same `python -m sdi.train` as locally, inside AWS's PyTorch training
   container on a GPU instance, then `python -m sdi.evaluate` on the test split. Managed spot
   capacity is used by default (often ~70% cheaper); SageMaker restarts the job if the instance
   is reclaimed. Only sdi/ and requirements.txt are uploaded as the job's code.
3. SageMaker copies the model folder (model.pt, history.json, test_metrics.json) to S3 as
   model.tar.gz; this script downloads and unpacks it into runs/sagemaker/.

Costs money: an ml.g4dn.xlarge is about $0.74 an hour on demand in us-east-1 and less on spot.
Set a budget alarm before the first run, and delete the bucket when you no longer need it.
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--role", required=True, help="ARN of an IAM role SageMaker may assume")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--data", default=str(ROOT / "data" / "KolektorSDD2"))
    parser.add_argument("--instance-type", default="ml.g4dn.xlarge")
    parser.add_argument("--no-spot", action="store_true", help="on-demand instead of managed spot capacity")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--architecture", default="unet", choices=["unet", "deeplabv3plus"])
    parser.add_argument("--pytorch-version", default="2.8.0")
    parser.add_argument("--py-version", default="py312")
    args = parser.parse_args(argv)

    import boto3
    from sagemaker.core import image_uris
    from sagemaker.core.helper.session_helper import Session
    from sagemaker.train import ModelTrainer
    from sagemaker.train.configs import Compute, InputData, SourceCode, StoppingCondition

    session = Session(boto_session=boto3.Session(region_name=args.region))
    data_uri = upload_dataset(session, Path(args.data), args.bucket, "kolektorsdd2")
    image = image_uris.retrieve(
        framework="pytorch",
        region=args.region,
        version=args.pytorch_version,
        py_version=args.py_version,
        instance_type=args.instance_type,
        image_scope="training",
    )
    spot = not args.no_spot
    command = (
        f"python -m sdi.train --epochs {args.epochs} --architecture {args.architecture} --workers 4"
        " && python -m sdi.evaluate --checkpoint $SM_MODEL_DIR/model.pt --data $SM_CHANNEL_TRAIN --workers 4"
    )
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
    out.mkdir(parents=True, exist_ok=True)
    bucket, key = artifact.removeprefix("s3://").split("/", 1)
    session.boto_session.client("s3").download_file(bucket, key, str(out / "model.tar.gz"))
    with tarfile.open(out / "model.tar.gz") as tar:
        tar.extractall(out, filter="data")
    seconds = getattr(job, "billable_time_in_seconds", None)
    print(f"Training job {job.training_job_name}: billable {seconds} s")
    print(f"Model artifacts: {artifact}\nUnpacked to {out}")


if __name__ == "__main__":
    main()
