#!/usr/bin/env bash
# 中文医疗 PII 模型评测：主报医疗 held-out，辅报通用中文（检验是否灾难性遗忘）。
#
# 用法:
#   bash scripts/eval_medical.sh <模型目录> [max_length] [label_scheme]
# 例:
#   bash scripts/eval_medical.sh outputs/runs/run_xxx/checkpoints/best 6144
#
# 说明:
#   - 两个评测集都已由 scripts/prepare_meddies_zh.py 统一到 Meddies 9 类标签，
#     且地址为整体 span，因此都不需要 --merge-address。
#   - 若要用未转换的原始 val_zh.jsonl（ai4privacy 27 类 + 地址碎片），
#     则需追加 --merge-address，否则地址粒度与模型口径不一致，address 指标会虚低。
#   - label_scheme 默认由 checkpoint 的 pii_config.json 自动决定；第三个参数可显式覆盖。
set -euo pipefail

MODEL="${1:?用法: bash scripts/eval_medical.sh <模型目录> [max_length] [label_scheme]}"
MAXLEN="${2:-6144}"
SCHEME="${3:-}"

OUTDIR="${MODEL%/}/eval"
mkdir -p "$OUTDIR"

SCHEME_ARG=()
if [[ -n "$SCHEME" ]]; then SCHEME_ARG=(--label-scheme "$SCHEME"); fi

# 解释器：远端系统 python3 通常没装 torch，必须用项目 venv。
# 可用环境变量 PYTHON 覆盖。
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "venv/bin/python" ]]; then
  PY="venv/bin/python"
else
  PY="python3"
fi
echo " 解释器    : $PY"
"$PY" -c "import torch" 2>/dev/null || {
  echo "[error] $PY 无法 import torch，请设 PYTHON=/path/to/venv/bin/python" >&2
  exit 1
}

echo "=============================================================="
echo " 模型      : $MODEL"
echo " max_length: $MAXLEN"
echo " 输出目录  : $OUTDIR"
echo "=============================================================="

run_one () {
  local tag="$1" data="$2" note="$3"
  echo
  echo ">>> [$tag] $data"
  echo "    $note"
  "$PY" -m src.pii_eval \
    --model "$MODEL" \
    --data "$data" \
    --max-length "$MAXLEN" \
    --output "$OUTDIR/$tag.json" \
    "${SCHEME_ARG[@]}"
}

# ---- 主指标：医疗 held-out（Meddies mixed 中文 10% 切分，4,305 篇）----
run_one medical data/val_medical.jsonl \
  "主指标。医疗 held-out，模型训练时未见（按 uid MD5 分桶切分）"

# ---- 辅指标：通用中文（openpii-1.5m validation 中文，地址已合并，4,972 篇）----
run_one general data/val_general.jsonl \
  "辅指标。通用中文，检验混训后是否丢失原有能力（旧基线 Span F1 精确 0.9754）"

echo
echo "=============================================================="
echo " 汇总（Span 级）"
echo "=============================================================="
"$PY" - "$OUTDIR" <<'PY'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1])
rows = []
for tag, label in [("medical", "医疗(主)"), ("general", "通用(辅)")]:
    p = d / f"{tag}.json"
    if not p.exists():
        print(f"  {label}: 缺 {p}"); continue
    r = json.loads(p.read_text(encoding="utf-8"))
    sl, sc, tl = r["span_level"], r.get("span_level_containment") or {}, r["token_level"]
    rows.append((label, tag, r, sl, sc, tl))

hdr = f"{'数据集':<10}{'样本':>7}{'真值span':>10}  {'Token P/R/F1':>26}  {'Span精确 P/R/F1':>30}  {'Span包含 F1':>12}"
print(hdr); print("-" * len(hdr))
for label, tag, r, sl, sc, tl in rows:
    print(f"{label:<10}{r['num_samples']:>7}{r['num_true_spans']:>10}"
          f"  {tl['precision']:>8.4f}{tl['recall']:>8.4f}{tl['f1']:>8.4f}"
          f"  {sl['precision']:>10.4f}{sl['recall']:>10.4f}{sl['f1']:>10.4f}"
          f"  {sc.get('f1', 0):>12.4f}")

# 分类别（per_category_metrics 返回 precision/recall/f1/tp/fp/fn/support，
# 其中 support = tp+fn = 真值 span 数；预测 span 数 = tp+fp）
for label, tag, r, sl, sc, tl in rows:
    pc = r.get("per_category") or {}
    if not pc: continue
    print(f"\n--- {label} 分类别 Span F1（精确匹配）---")
    print(f"  {'类别':<16}{'真值':>8}{'预测':>8}{'TP':>8}{'P':>9}{'R':>9}{'F1':>9}")
    for k in sorted(pc, key=lambda x: -pc[x].get('support', 0)):
        v = pc[k]
        print(f"  {k:<16}{v.get('support',0):>8}{v.get('tp',0)+v.get('fp',0):>8}"
              f"{v.get('tp',0):>8}"
              f"{v.get('precision',0):>9.4f}{v.get('recall',0):>9.4f}{v.get('f1',0):>9.4f}")

meta = rows[0][2].get("eval_meta") if rows else None
if meta:
    print(f"\n口径: label_scheme={meta.get('label_scheme')}  "
          f"max_length={meta.get('max_length')}  merge_address={meta.get('merge_address')}")
    print("注: 两套方案均 37 标签；max_length 截断会压低 recall，医疗集 P99≈4471。")
PY

echo
echo "详细报告: $OUTDIR/{medical,general}.json"
