#!/usr/bin/env bash
# 用法: bash scripts/run_financial_experiments.sh <run|launch> <实验名> [GPU序号]
set -euo pipefail
ACTION="${1:?run 或 launch}"
NAME="${2:?实验名}"
GPU="${3:-0}"
if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"
elif [[ -x "venv/bin/python" ]]; then PY="venv/bin/python"
else PY="python3"; fi
"$PY" -c "import torch" >/dev/null 2>&1 || { echo "[error] $PY 无法 import torch" >&2; exit 1; }
mkdir -p logs outputs
export CUDA_VISIBLE_DEVICES="$GPU"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

case "$NAME" in
  qwen_financial_frozen)
    CMD=("$PY" -m src.pii_train --config configs/pii_classifier_qwen35_financial_frozen.yaml) ;;
  qwen_financial_full)
    CMD=("$PY" -m src.pii_train --config configs/pii_classifier_qwen35_financial_full.yaml) ;;
  qwen_finzh_frozen)
    CMD=("$PY" -m src.pii_train --config configs/pii_classifier_qwen35_finzh_frozen.yaml) ;;
  qwen_finzh_full)
    CMD=("$PY" -m src.pii_train --config configs/pii_classifier_qwen35_finzh_full.yaml) ;;
  openai_financial_frozen|openai_financial_full|openai_finzh_frozen|openai_finzh_full)
    DATA="train_financial"; VAL="val_financial"; SHORT="financial"
    if [[ "$NAME" == *finzh* ]]; then DATA="train_finzh"; VAL="val_finzh"; SHORT="finzh"; fi
    EXTRA=(--batch-size 1 --grad-accum 8 --lr 1e-5)
    if [[ "$NAME" == *frozen ]]; then EXTRA=(--batch-size 4 --grad-accum 1 --lr 1e-4 --freeze-backbone); fi
    CMD=("$PY" scripts/finetune_openai_privacy_filter.py
      --data "data/${DATA}.jsonl" --val-data "data/${VAL}.jsonl"
      --output "outputs/openai_pf_${SHORT}_${NAME##*_}" --epochs 1
      --eval-samples 300 --label-scheme financial --max-length 1024 "${EXTRA[@]}") ;;
  *)
    echo "未知实验名: $NAME" >&2
    echo "可选: qwen_financial_frozen qwen_financial_full qwen_finzh_frozen qwen_finzh_full openai_financial_frozen openai_financial_full openai_finzh_frozen openai_finzh_full" >&2
    exit 2 ;;
esac

LOG="logs/train_${NAME}.log"
echo "实验: $NAME | GPU: $GPU | 日志: $LOG"
case "$ACTION" in
  run)
    "${CMD[@]}" 2>&1 | tee "$LOG" ;;
  launch)
    nohup "${CMD[@]}" > "$LOG" 2>&1 &
    PID=$!
    echo "$PID" > "logs/${NAME}.pid"
    echo "已启动 PID=$PID，查看: tail -f $LOG" ;;
  *) echo "ACTION 只能是 run 或 launch" >&2; exit 2 ;;
esac
