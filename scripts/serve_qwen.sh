#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ $# != 1 || ( $1 != --check && ! $1 =~ ^[0-9]+(,[0-9]+){3}$ ) ]]; then
  echo "Usage: bash scripts/serve_qwen.sh --check | GPU_ID,GPU_ID,GPU_ID,GPU_ID" >&2
  exit 2
fi
prefix=${DREAM_QWEN_ENV:-}
if [[ -z $prefix ]]; then
  base=$(conda info --base)
  for candidate in "$base/envs/Dream-HCM-Qwen" "$base/envs/qwen-agent1-cu118-fresh"; do
    if [[ -x $candidate/bin/vllm ]]; then prefix=$candidate; break; fi
  done
fi
if [[ -z $prefix || ! -x $prefix/bin/vllm || ! -x $prefix/bin/python ]]; then
  echo "Set DREAM_QWEN_ENV to the vLLM environment directory. See README.md." >&2
  exit 1
fi
unset PYTHONPATH
export PATH="$prefix/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
if [[ $1 == --check ]]; then
  export CUDA_VISIBLE_DEVICES=""
else
  IFS=, read -ra devices <<< "$1"
  declare -A used=()
  for gpu in "${devices[@]}"; do
    if [[ -v CUDA_VISIBLE_DEVICES && ",$CUDA_VISIBLE_DEVICES," != *",$gpu,"* ]]; then
      echo "GPU $gpu is outside CUDA_VISIBLE_DEVICES." >&2
      exit 2
    fi
    if [[ -n ${used[$gpu]:-} ]]; then
      echo "Duplicate GPU $gpu." >&2
      exit 2
    fi
    used[$gpu]=1
  done
  export CUDA_VISIBLE_DEVICES="$1"
fi
exec "$prefix/bin/python" -m dream_hcm.qwen_service "$1"
