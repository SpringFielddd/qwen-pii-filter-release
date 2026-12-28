"""从 ai4privacy/pii-masking-openpii-1.5m 中提取中文子集。

输出（与项目现有数据格式一致）:
    data/train_zh.jsonl
    data/val_zh.jsonl

每行: {"source_text": "...", "privacy_mask": [{"label","start","end","value"}], "uid": int}
"""
import json
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "ai4privacy/pii-masking-openpii-1.5m"
OUT_DIR = Path("data")
LANG = "zh"


def extract(split_file: str, out_path: Path, lang: str = LANG):
    n_total = n_keep = n_empty_mask = 0
    label_counter = Counter()
    span_len = Counter()

    with open(split_file, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("language") != lang:
                continue
            mask = row.get("privacy_mask") or []
            if not mask:
                n_empty_mask += 1
                continue
            n_keep += 1
            for m in mask:
                label_counter[m["label"]] += 1
                span_len[m["end"] - m["start"]] += 1
            fout.write(json.dumps({
                "source_text": row["source_text"],
                "privacy_mask": [
                    {"label": m["label"], "start": m["start"],
                     "end": m["end"], "value": m["value"]}
                    for m in mask
                ],
                "uid": row.get("uid"),
            }, ensure_ascii=False) + "\n")
            if n_total % 200000 == 0:
                print(f"  扫描 {n_total}, 保留 {n_keep}", flush=True)

    return n_total, n_keep, n_empty_mask, label_counter, span_len


def main():
    OUT_DIR.mkdir(exist_ok=True)

    print("=== 定位数据集文件 ===", flush=True)
    train_file = hf_hub_download(REPO, "data/train.jsonl", repo_type="dataset")
    val_file = hf_hub_download(REPO, "data/validation.jsonl", repo_type="dataset")
    print("train:", train_file, flush=True)
    print("val:  ", val_file, flush=True)

    print("\n=== 提取 train 中文 ===", flush=True)
    nt, nk, ne, labels, slens = extract(train_file, OUT_DIR / "train_zh.jsonl")
    print(f"train: 扫描 {nt}, 中文有效 {nk}, 无标注 {ne}", flush=True)

    print("\n=== 提取 validation 中文 ===", flush=True)
    nv, nvk, nve, vlabels, vslens = extract(val_file, OUT_DIR / "val_zh.jsonl")
    print(f"val:   扫描 {nv}, 中文有效 {nvk}, 无标注 {nve}", flush=True)

    labels.update(vlabels)
    slens.update(vslens)

    print("\n=== 中文标签分布（train+val）===", flush=True)
    total = sum(labels.values())
    for lab, c in labels.most_common():
        print(f"  {lab:30} {c:8d}  {c/total*100:5.1f}%", flush=True)
    print(f"  {'合计':30} {total:8d}", flush=True)

    print("\n=== span 长度分布（字符，前 20）===", flush=True)
    for L in sorted(slens)[:20]:
        print(f"  len={L:3d}: {slens[L]}", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
