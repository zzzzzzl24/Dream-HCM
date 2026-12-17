#!/usr/bin/env bash
set -euo pipefail
umask 077
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"
cd "$(dirname "$0")/.."
case "${1:-}" in
  check-qwen)
    python -m dream_hcm.qwen_service check-client
    python -m cro_agent --config configs/cro_selection.yaml --phase check-qwen
    ;;
  checkpoints)
    python -m dream_hcm.qwen_service check-client
    python -m cer_agent.runner --checkpoints checkpoint --phase all
    python evaluate.py --study "$HOME/.local/share/Dream-HCM/frozen" --out outputs/checkpoint_metrics
    ;;
  branches) python -m dream_hcm train ;;
  cro)
    python -m cro_agent --config configs/cro_selection.yaml --phase search
    python -m cro_agent.train_table --phase train-b
    python -m cro_agent.nonlinear_search --config configs/cro_nonlinear.yaml
    python -m cro_agent.train_table --phase finalize-c
    ;;
  fusion) python -m dream_hcm.train_fusion ;;
  cer)
    python -m cer_agent.runner --phase all
    python evaluate.py
    ;;
  all)
    for stage in check-qwen branches cro fusion cer; do
      bash scripts/reproduce.sh "$stage"
    done
    ;;
  *) echo "Usage: bash scripts/reproduce.sh {check-qwen|checkpoints|branches|cro|fusion|cer|all}" >&2; exit 2 ;;
esac
