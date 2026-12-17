#!/usr/bin/env bash
# Ask AWS for SageMaker training-instance quotas. New accounts start at 0 for these, so a
# training job fails with ResourceLimitExceeded until the increase is approved (minutes to days).
#
#   aws/request_quotas.sh [region]        # default: us-east-1
#
# Quota codes come from:
#   aws service-quotas list-aws-default-service-quotas --service-code sagemaker
set -euo pipefail
region="${1:-us-east-1}"

quotas=(
  "L-944F78BB ml.g4dn.xlarge for spot training job usage"  # train_sagemaker.py default
  "L-3F53BF0F ml.g4dn.xlarge for training job usage"       # train_sagemaker.py --no-spot
  "L-CCE2AFA6 ml.m5.xlarge for training job usage"         # CPU fallback
)

for q in "${quotas[@]}"; do
  code="${q%% *}"
  name="${q#* }"
  printf '%s (%s) -> 1: ' "$name" "$code"
  aws service-quotas request-service-quota-increase --service-code sagemaker \
    --quota-code "$code" --desired-value 1 --region "$region" \
    --query 'RequestedQuota.Status' --output text \
    || echo "not submitted (see the error above; an open request for the same quota is one cause)"
done

echo
echo "Follow the requests with:"
echo "  aws service-quotas list-requested-service-quota-change-history --service-code sagemaker --region $region"
