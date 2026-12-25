#!/usr/bin/env bash
# Experiment F VM startup (g2-standard-4, image common-cu129-ubuntu-2204-nvidia-580): build llama.cpp b23701f7 with CUDA
# for the L4 (sm_89) while the pinned models download and verify, then run exp_gpu_l4.py. Progress in /data/results/STATUS.
set -uxo pipefail
export HOME=/root DEBIAN_FRONTEND=noninteractive PATH=/usr/local/cuda/bin:$PATH
exec > /var/log/hs-f.log 2>&1
R=/data/results
mkdir -p /opt/heteroserve /data/models $R && chmod 777 /data /data/models $R
[ -f $R/STATUS ] && grep -q -E '^(DONE|FAILED|RUNNING|BUILT)' $R/STATUS && exit 0      # a reboot: do not start over
echo "BOOT $(date -Is)" > $R/STATUS
MD=http://metadata.google.internal/computeMetadata/v1/instance/attributes
curl -sf -H "Metadata-Flavor: Google" $MD/hs-common > /opt/heteroserve/common_models.py
curl -sf -H "Metadata-Flavor: Google" $MD/hs-runner > /opt/heteroserve/exp_gpu_l4.py

for i in $(seq 1 90); do nvidia-smi && break; sleep 10; done
nvidia-smi || { echo "FAILED no GPU driver $(date -Is)" > $R/STATUS; exit 1; }
nvidia-smi -q > $R/node_info_gpu.txt
{ echo "HOSTNAME=$(hostname)"; echo "NPROC=$(nproc)"; lscpu | head -n 25; free -m; nvcc --version; } > $R/node_info_g2.txt 2>&1

for i in $(seq 1 60); do apt-get update -qq && break; sleep 10; done
for i in $(seq 1 30); do apt-get install -y -qq build-essential cmake git aria2 curl python3 ninja-build pkg-config && break; sleep 10; done
command -v aria2c && command -v cmake && command -v ninja || { echo "FAILED apt $(date -Is)" > $R/STATUS; exit 1; }

( cd /opt/heteroserve && python3 -c "
from common_models import ensure_model
for k in ['qwen35_9b_q4km', 'qwen3_14b_q4km', 'qwen3_30b_q6k', 'qwen36_35b_q6k', 'qwen3_32b_q6k']:
    ensure_model(k)
" > $R/models_download.log 2>&1; echo $? > $R/models.rc ) &
MPID=$!

echo "BUILDING $(date -Is)" > $R/STATUS
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git /opt/heteroserve/llama.cpp
cd /opt/heteroserve/llama.cpp && git checkout b23701f77d47dad9de834d59ebfcbe25c9e8b46f
git rev-parse HEAD > $R/llama_sha.txt
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON \
  -DGGML_RPC=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF > $R/build.log 2>&1 \
  && cmake --build build -j"$(nproc)" --target llama-bench llama-server >> $R/build.log 2>&1 \
  || { echo "FAILED build $(date -Is)" > $R/STATUS; exit 1; }
echo "BUILT $(date -Is)" > $R/STATUS

wait $MPID
[ "$(cat $R/models.rc)" = 0 ] || { echo "FAILED models $(date -Is)" > $R/STATUS; exit 1; }
echo "RUNNING $(date -Is)" > $R/STATUS
python3 /opt/heteroserve/exp_gpu_l4.py > $R/runner.log 2>&1 \
  && echo "DONE $(date -Is)" > $R/STATUS || echo "FAILED runner $(date -Is)" > $R/STATUS
