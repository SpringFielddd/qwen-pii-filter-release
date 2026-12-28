#!/usr/bin/env bash
# OpenAI Privacy Filter：金融与通用验证集的 8 类公平评估。
set -euo pipefail
# Viterbi 在 CPU 上逐 token 解码；默认超线程会在多卡并行评估时造成严重争抢。
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
MODEL="${1:?用法: bash scripts/eval_openai_financial.sh <模型目录> [max_length] [输出目录]}"
MAXLEN="${2:-1024}"
OUTDIR="${3:-${MODEL%/}/eval}"
FIN_DATA="${FIN_DATA:-data/val_financial.jsonl}"
GEN_DATA="${GEN_DATA:-data/val_financial_general.jsonl}"
mkdir -p "$OUTDIR"
if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"
elif [[ -x "venv/bin/python" ]]; then PY="venv/bin/python"
else PY="python3"; fi
"$PY" -c "import torch" >/dev/null 2>&1 || { echo "[error] $PY 无法 import torch" >&2; exit 1; }

run_one() {
  local tag="$1" data="$2"
  echo ">>> [$tag] $data"
  "$PY" scripts/eval_openai_privacy_filter.py \
    --model "$MODEL" --data "$data" --label-scheme financial \
    --max-length "$MAXLEN" --output "$OUTDIR/$tag.json"
}
run_one financial "$FIN_DATA"
run_one general "$GEN_DATA"

"$PY" - "$OUTDIR" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
print("\n数据集           Token F1   Span精确F1  Span包含F1")
for name in ["financial", "general"]:
    path = root / f"{name}.json"
    if not path.exists():
        continue
    r = json.loads(path.read_text(encoding="utf-8"))
    print(f"{name:<18}{r['token_level']['f1']:.4f}     {r['span_level']['f1']:.4f}       {r['span_level_containment']['f1']:.4f}")
PY
echo "详细报告: $OUTDIR"
