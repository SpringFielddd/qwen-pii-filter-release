#!/usr/bin/env bash
# Qwen 金融模型：原生 29 类 + OpenAI 8 类投影评估。
set -euo pipefail
# Viterbi 在 CPU 上逐 token 解码；默认超线程会在多卡并行评估时造成严重争抢。
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
MODEL="${1:?用法: bash scripts/eval_financial.sh <模型目录> [max_length] [label_scheme]}"
MAXLEN="${2:-1024}"
SCHEME="${3:-}"
BIAS="${4:-default}"
FIN_DATA="${FIN_DATA:-data/val_financial.jsonl}"
GEN_DATA="${GEN_DATA:-data/val_financial_general.jsonl}"
OUTDIR="${MODEL%/}/eval"
mkdir -p "$OUTDIR"
if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"
elif [[ -x "venv/bin/python" ]]; then PY="venv/bin/python"
else PY="python3"; fi
"$PY" -c "import torch" >/dev/null 2>&1 || { echo "[error] $PY 无法 import torch" >&2; exit 1; }
SCHEME_ARG=()
if [[ -n "$SCHEME" ]]; then SCHEME_ARG=(--label-scheme "$SCHEME"); fi

run_one() {
  local tag="$1" data="$2"; shift 2
  echo ">>> [$tag] $data $*"
  "$PY" -m src.pii_eval \
    --model "$MODEL" --data "$data" --max-length "$MAXLEN" \
    --output "$OUTDIR/$tag.json" --bias-preset "$BIAS" "${SCHEME_ARG[@]}" "$@"
}
run_one financial "$FIN_DATA"
run_one general "$GEN_DATA"
run_one financial_openai8 "$FIN_DATA" --project-to-eight
run_one general_openai8 "$GEN_DATA" --project-to-eight

"$PY" - "$OUTDIR" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
print("\n数据集           Token F1   Span精确F1  Span包含F1")
for name in ["financial", "general", "financial_openai8", "general_openai8"]:
    path = root / f"{name}.json"
    if not path.exists():
        continue
    r = json.loads(path.read_text(encoding="utf-8"))
    print(f"{name:<18}{r['token_level']['f1']:.4f}     {r['span_level']['f1']:.4f}       {r['span_level_containment']['f1']:.4f}")
PY
echo "详细报告: $OUTDIR"
