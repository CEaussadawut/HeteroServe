#!/usr/bin/env bash
# Launch the Experiment F VM: Spot only (the handoff's billing rule), self-deleting after 3 h at most; zones b, a, c.
set -uo pipefail
G=/mnt/data/KMITL/HPC/Project/google-cloud-sdk/bin/gcloud
P=gcp-project
D=$(dirname "$(readlink -f "$0")")
NAME=hs-g2-l4
for Z in asia-southeast1-b asia-southeast1-a asia-southeast1-c; do
  echo ">>> trying $NAME in $Z (g2-standard-4, 1x L4, SPOT, max 3 h, DELETE)"
  if $G -q compute instances create "$NAME" --project="$P" --zone="$Z" \
      --machine-type=g2-standard-4 \
      --provisioning-model=SPOT --instance-termination-action=DELETE --max-run-duration=10800s \
      --maintenance-policy=TERMINATE \
      --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
      --boot-disk-type=pd-ssd --boot-disk-size=250GB --boot-disk-auto-delete \
      --metadata=install-nvidia-driver=True \
      --metadata-from-file=startup-script="$D/startup_f.sh",hs-common="$D/common_models.py",hs-runner="$D/exp_gpu_l4.py" \
      --tags=heteroserve-exp; then
    echo "ZONE=$Z"; exit 0
  fi
done
echo "NO SPOT CAPACITY in asia-southeast1-a/b/c"; exit 2
