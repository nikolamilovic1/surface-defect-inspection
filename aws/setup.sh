#!/usr/bin/env bash
# One-time AWS setup for aws/train_sagemaker.py: the IAM role SageMaker runs the job as and the
# S3 bucket for data and results. Safe to run again. Prints the command that launches training.
#
#   aws/setup.sh [region]        # default: us-east-1
set -euo pipefail
region="${1:-us-east-1}"
role=SageMakerExecutionRole-sdi
account=$(aws sts get-caller-identity --query Account --output text)
# The SageMaker SDK's default bucket name. AmazonSageMakerFullAccess allows object access only
# to buckets with "sagemaker" in the name.
bucket="sagemaker-${region}-${account}"

if ! aws iam get-role --role-name "$role" >/dev/null 2>&1; then
  aws iam create-role --role-name "$role" \
    --description "Runs surface-defect-inspection training jobs on SageMaker" \
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"sagemaker.amazonaws.com"},"Action":"sts:AssumeRole"}]}' \
    >/dev/null
  echo "created role $role"
fi
aws iam attach-role-policy --role-name "$role" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess

if ! aws s3api head-bucket --bucket "$bucket" 2>/dev/null; then
  if [ "$region" = us-east-1 ]; then
    aws s3api create-bucket --bucket "$bucket" --region "$region" >/dev/null
  else
    aws s3api create-bucket --bucket "$bucket" --region "$region" \
      --create-bucket-configuration LocationConstraint="$region" >/dev/null
  fi
  echo "created bucket s3://$bucket"
fi

role_arn=$(aws iam get-role --role-name "$role" --query Role.Arn --output text)
echo
echo "Launch training with:"
echo "  python aws/train_sagemaker.py --region $region --bucket $bucket --role $role_arn"
