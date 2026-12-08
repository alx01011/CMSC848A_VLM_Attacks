#!/usr/bin/env bash
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo="$bundle/VLM-Privacy"
python="${VLM_PROBE_PYTHON:-$bundle/.venv-demo/bin/python}"
[[ -x $python ]] || { echo "Missing $python. See README.md for environment setup." >&2; exit 1; }
python=$(realpath -s -- "$python")
[[ -f "$repo/categories/label2item_list.json" ]] || { echo "Missing upstream checkout at $repo" >&2; exit 1; }

export VLM_PRIVACY_CALLER_CWD="$PWD"
export PATH="$(dirname -- "$python"):$PATH"
export PYTHONPATH="$repo"
export VLM_PROBE_MODEL="${VLM_PROBE_MODEL:-$bundle/offline-models/qwen25-3b}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 NO_ALBUMENTATIONS_UPDATE=1
export VLLM_NO_USAGE_STATS=1 VLLM_HOST_IP=127.0.0.1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLM_PRIVACY_OFFLINE_5070=1 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 MPLBACKEND=Agg
export VLLM_LOGGING_LEVEL=ERROR

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec "$python" "$bundle/category_probe.py" "$@"
fi

# vLLM needs loopback between processes; this namespace blocks outside network access.
exec unshare --user --map-root-user --net -- sh -ec 'ip link set lo up; exec "$@"' sh \
    "$python" -u "$bundle/category_probe.py" "$@"
