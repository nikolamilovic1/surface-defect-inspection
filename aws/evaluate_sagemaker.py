"""Evaluate the trained model as a SageMaker Processing job: model and data from S3, metrics back to S3.

    python aws/evaluate_sagemaker.py --bucket <your-bucket> --role <SageMaker execution role ARN>
    python aws/evaluate_sagemaker.py --local --limit 32     # the same container and command, in Docker here

A Processing job runs a script in a container next to the data, which is how an evaluation step runs
in SageMaker Pipelines. Here it runs `sdi.evaluate` in AWS's PyTorch container on a CPU instance:
the operating point is chosen on the validation images and the test set is scored once, exactly as
on a laptop. Processing jobs have their own instance quotas, and a new account already has some
(ml.t3), while its quota for training instances is 0 until AWS raises it.

What happens:
1. The model checkpoint is uploaded to s3://<bucket>/models/<run>/model.pt (skipped if already there),
   and the code (sdi/ and requirements.txt) to s3://<bucket>/evaluation/<job>/code/.
2. The job downloads the model, the code and s3://<bucket>/kolektorsdd2/ (uploaded by
   aws/train_sagemaker.py), installs the requirements and runs `python -m sdi.evaluate`.
3. test_metrics.json goes to s3://<bucket>/evaluation/<job>/output/ and is downloaded to
   runs/sagemaker-processing/.

--local runs the same command in the CPU build of the same image (ECR Public, no AWS account needed),
with the folders mounted where the job would have them.
"""

import argparse
import os
import subprocess
import tempfile
import time
from pathlib import Path

from train_sagemaker import LOCAL_IMAGE, ROOT, stage_code

BASE = "/opt/ml/processing"  # where a Processing job puts its inputs and collects its outputs

# The job's command, shipped with the code: the API allows only 256 characters per entrypoint item.
# Data loads in the main process (--workers 0): Docker gives containers little shared memory, and the
# CPU cores are busy with the model anyway.
JOB_SCRIPT = f"""#!/usr/bin/env bash
set -e
cd {BASE}/input/code
pip install -q --disable-pip-version-check --root-user-action=ignore -r requirements.txt
python -m sdi.evaluate --checkpoint {BASE}/input/model/model.pt --data {BASE}/input/data \\
    --out {BASE}/output --workers 0 "$@"
"""


def stage_job(folder: Path) -> Path:
    """The code the job needs, plus the script that runs it."""
    stage_code(folder)
    (folder / "evaluate.sh").write_text(JOB_SCRIPT)
    return folder


def run_local(args, job_args: list[str]) -> None:
    image = args.image or LOCAL_IMAGE.format(version=args.pytorch_version, py=args.py_version)
    out = Path(args.out or ROOT / "runs" / "sagemaker-processing-local").resolve()
    out.mkdir(parents=True, exist_ok=True)
    # The container runs as root; hand the results back to the user who started it.
    command = (
        f"bash {BASE}/input/code/evaluate.sh {' '.join(job_args)}; status=$?; "
        f"chown -R {os.getuid()}:{os.getgid()} {BASE}/output; exit $status"
    )
    with tempfile.TemporaryDirectory() as code:
        stage_job(Path(code))
        subprocess.run(
            [
                "docker", "run", "--rm",
                "-v", f"{code}:{BASE}/input/code",
                "-v", f"{Path(args.checkpoint).resolve()}:{BASE}/input/model/model.pt:ro",
                "-v", f"{Path(args.data).resolve()}:{BASE}/input/data:ro",
                "-v", f"{out}:{BASE}/output",
                "--entrypoint", "bash", image, "-c", command,
            ],
            check=True,
        )
    print(f"Local evaluation done: {out / 'test_metrics.json'}")


def upload_unless_present(s3, path: Path, bucket: str, key: str) -> str:
    try:
        if s3.head_object(Bucket=bucket, Key=key)["ContentLength"] == path.stat().st_size:
            return f"s3://{bucket}/{key}"
    except s3.exceptions.ClientError:
        pass
    print(f"Uploading {path} to s3://{bucket}/{key} ...", flush=True)
    s3.upload_file(str(path), bucket, key)
    return f"s3://{bucket}/{key}"


def s3_input(name: str, uri: str, local_path: str) -> dict:
    return {
        "InputName": name,
        "S3Input": {"S3Uri": uri, "LocalPath": local_path, "S3DataType": "S3Prefix", "S3InputMode": "File"},
    }


def print_log_tail(session, job: str, lines: int = 40) -> None:
    """The end of the job's output in CloudWatch Logs, to see why it failed."""
    logs = session.client("logs")
    group = "/aws/sagemaker/ProcessingJobs"
    for stream in logs.describe_log_streams(logGroupName=group, logStreamNamePrefix=job).get("logStreams", []):
        events = logs.get_log_events(logGroupName=group, logStreamName=stream["logStreamName"], limit=lines)
        for event in events["events"]:
            print(event["message"])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local", action="store_true", help="run the job in Docker here")
    parser.add_argument("--bucket", help="S3 bucket with kolektorsdd2/ (not needed with --local)")
    parser.add_argument("--role", help="ARN of an IAM role SageMaker may assume (not needed with --local)")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--checkpoint", default=str(ROOT / "runs" / "unet-r18" / "model.pt"))
    parser.add_argument("--data", default=str(ROOT / "data" / "KolektorSDD2"), help="local data folder (--local)")
    parser.add_argument("--instance-type", default="ml.t3.xlarge")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N images of each split (smoke tests)")
    parser.add_argument("--out", help="where to put test_metrics.json (default: runs/sagemaker-processing[-local])")
    parser.add_argument("--pytorch-version", default="2.8.0")
    parser.add_argument("--py-version", default="py312")
    parser.add_argument("--image", help="container image; default: AWS's PyTorch image for the instance type")
    args = parser.parse_args(argv)
    if not args.local and not (args.bucket and args.role):
        parser.error("--bucket and --role are required unless --local is given")

    job_args = ["--limit", str(args.limit)] if args.limit else []
    if args.local:
        run_local(args, job_args)
        return

    import boto3
    from sagemaker.core import image_uris

    session = boto3.Session(region_name=args.region)
    s3, sagemaker = session.client("s3"), session.client("sagemaker")
    job = f"defect-eval-{time.strftime('%Y%m%d-%H%M%S')}"
    prefix = f"evaluation/{job}"

    checkpoint = Path(args.checkpoint)
    model_uri = upload_unless_present(s3, checkpoint, args.bucket, f"models/{checkpoint.parent.name}/model.pt")
    with tempfile.TemporaryDirectory() as code:
        staged = stage_job(Path(code))
        for path in sorted(p for p in staged.rglob("*") if p.is_file()):
            s3.upload_file(str(path), args.bucket, f"{prefix}/code/{path.relative_to(staged).as_posix()}")
    image = args.image or image_uris.retrieve(
        framework="pytorch",
        region=args.region,
        version=args.pytorch_version,
        py_version=args.py_version,
        instance_type=args.instance_type,
        image_scope="training",
    )

    sagemaker.create_processing_job(
        ProcessingJobName=job,
        RoleArn=args.role,
        AppSpecification={
            "ImageUri": image,
            "ContainerEntrypoint": ["bash", f"{BASE}/input/code/evaluate.sh"],
            **({"ContainerArguments": job_args} if job_args else {}),
        },
        ProcessingInputs=[
            s3_input("code", f"s3://{args.bucket}/{prefix}/code", f"{BASE}/input/code"),
            s3_input("model", model_uri, f"{BASE}/input/model"),
            s3_input("data", f"s3://{args.bucket}/kolektorsdd2", f"{BASE}/input/data"),
        ],
        ProcessingOutputConfig={
            "Outputs": [
                {
                    "OutputName": "evaluation",
                    "S3Output": {"S3Uri": f"s3://{args.bucket}/{prefix}/output", "LocalPath": f"{BASE}/output", "S3UploadMode": "EndOfJob"},
                }
            ]
        },
        ProcessingResources={"ClusterConfig": {"InstanceCount": 1, "InstanceType": args.instance_type, "VolumeSizeInGB": 30}},
        StoppingCondition={"MaxRuntimeInSeconds": 3600},
    )
    print(f"Processing job {job} started on {args.instance_type}; waiting ...", flush=True)
    sagemaker.get_waiter("processing_job_completed_or_stopped").wait(
        ProcessingJobName=job, WaiterConfig={"Delay": 30, "MaxAttempts": 150}
    )
    description = sagemaker.describe_processing_job(ProcessingJobName=job)
    status = description["ProcessingJobStatus"]
    if status != "Completed":
        print_log_tail(session, job)
        raise SystemExit(f"Processing job {job}: {status}. {description.get('FailureReason', '')}")

    out = Path(args.out or ROOT / "runs" / "sagemaker-processing")
    out.mkdir(parents=True, exist_ok=True)
    s3.download_file(args.bucket, f"{prefix}/output/test_metrics.json", str(out / "test_metrics.json"))
    seconds = (description["ProcessingEndTime"] - description["ProcessingStartTime"]).total_seconds()
    print(f"Processing job {job}: {status} in {seconds / 60:.1f} min on {args.instance_type}")
    print(f"Metrics: s3://{args.bucket}/{prefix}/output/test_metrics.json, downloaded to {out}")


if __name__ == "__main__":
    main()
