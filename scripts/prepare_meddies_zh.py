"""准备「中文医疗 + 通用」混训数据（Meddies 9 类标签体系）。

输入:
    data/raw/meddies/*.parquet   Meddies/meddies-pii-mixed 全部 8 个分片
                                 （由 scripts/download_meddies.py 下载）
    data/train_zh.jsonl          openpii-1.5m 中文 train（ai4privacy 27 类标签）
    data/val_zh.jsonl            openpii-1.5m 中文 validation

输出（privacy_mask 的 label 统一为 Meddies 9 类命名）:
    data/train_medical.jsonl     医疗训练集 = mixed 中文 90%
    data/val_medical.jsonl       医疗评测集 = mixed 中文 10% held-out
    data/train_general.jsonl     通用训练集 = openpii 中文（地址碎片已合并）
    data/val_general.jsonl       通用评测集 = openpii 中文 validation（同上）
    data/train_medzh.jsonl       混训集 = train_medical + train_general

设计要点:
    1. 地址合并在本脚本完成，训练时 merge_address 保持 False，避免两个来源口径打架。
    2. held-out 切分按 uid 的 MD5 分桶，与行序无关，可复现。
    3. mixed 的 text 是纯原文、label 自带精确 offset（实测 61,490 span 全对齐），
       直接取用，无需从内联标注解析。
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 从 pii_labels（纯 Python，不依赖 torch）导入，使本脚本能在未装 torch 的环境下运行
from src.pii_labels import (  # noqa: E402
    MAPPING_27_TO_MEDDIES,
    MEDDIES_LABELS,
    merge_address_fragments,
    merge_adjacent_spans,
)

RAW_DIR = Path("data/raw/meddies")
DATA = Path("data")
VALID = set(MEDDIES_LABELS)


def split_bucket(uid: str, val_permille: int) -> str:
    """按 uid 的 MD5 稳定分桶，返回 "train" 或 "val"。"""
    h = int(hashlib.md5(str(uid).encode("utf-8")).hexdigest(), 16)
    return "val" if (h % 1000) < val_permille else "train"


def load_meddies_chinese(val_permille: int):
    """读全部 parquet 分片，提取中文医疗样本并按 uid 切分。"""
    import pyarrow.parquet as pq

    files = sorted(RAW_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{RAW_DIR} 下没有 parquet，请先跑 scripts/download_meddies.py")

    out = {"train": [], "val": []}
    cat = Counter()
    unknown = Counter()      # 不在 MEDDIES_LABELS 内的原始 category，必须为 0
    n_adj_merged = [0]       # 紧邻同类 span 合并数（用 list 便于闭包内累加）
    n_zh = n_rows = 0
    for fp in files:
        pf = pq.ParquetFile(str(fp))
        for batch in pf.iter_batches(batch_size=4096, columns=["text", "label", "info"]):
            texts = batch.column("text").to_pylist()
            labels = batch.column("label").to_pylist()
            info = batch.column("info")
            info = info.combine_chunks() if hasattr(info, "combine_chunks") else info
            langs = info.field("language").to_pylist()
            uids = info.field("uid").to_pylist()
            doms = info.field("domain_bucket").to_pylist()
            srcs = info.field("source_dataset").to_pylist()

            for t, ls, lg, uid, dom, src in zip(texts, labels, langs, uids, doms, srcs):
                n_rows += 1
                if lg != "chinese":
                    continue
                n_zh += 1
                if not t or not ls:
                    continue
                mask = [{"label": x["category"], "start": x["start"],
                         "end": x["end"], "value": x["text"]} for x in ls]
                # 丢掉不在 Meddies 9 类内的标注。正常应为 0；非 0 说明上游标签名与
                # MEDDIES_LABELS 不一致（曾踩坑：官方文档写 "secre*"，数据里是 "secre*"）
                kept = [m for m in mask if m["label"] in VALID]
                unknown.update(m["label"] for m in mask if m["label"] not in VALID)
                # 合并紧邻同类 span，避免跨界 token 被重复标注产生非法 BIOES 序列
                mask, n_adj = merge_adjacent_spans(kept, t)
                n_adj_merged[0] += n_adj
                cat.update(m["label"] for m in mask)
                out[split_bucket(uid, val_permille)].append({
                    "source_text": t,
                    "privacy_mask": sorted(mask, key=lambda m: m["start"]),
                    "uid": uid,
                    "source": "meddies_medical",
                    "domain": dom,
                    "source_dataset": src,
                })
        print(f"  {fp.name}: 累计扫描 {n_rows:,} 行，中文 {n_zh:,} 篇", flush=True)
    print(f"  紧邻同类 span 合并: {n_adj_merged[0]:,} 个")
    return out, cat, n_zh, unknown


def convert_general(src_path: Path, dst_path: Path, tag: str):
    """把 openpii 中文（27 类标签）转成 Meddies 9 类并合并地址碎片。"""
    n_in = n_out = 0
    dropped = Counter()
    addr_before = addr_after = 0
    adj_before = adj_after = adj_docs = 0
    cat = Counter()
    merged_docs = 0

    with open(src_path, "r", encoding="utf-8") as fin, \
         open(dst_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_in += 1
            row = json.loads(line)
            text = row["source_text"]
            raw_mask = row.get("privacy_mask") or []
            if not raw_mask:
                continue

            # 1) 27 类 -> Meddies 9 类
            mapped = []
            for m in raw_mask:
                lab = MAPPING_27_TO_MEDDIES.get(m["label"])
                if lab is None:
                    dropped[m["label"]] += 1
                    continue
                mapped.append({"label": lab, "start": m["start"],
                               "end": m["end"], "value": m.get("value")})
            if not mapped:
                continue

            # 2) 合并地址碎片（openpii 把地址拆成 CITY/STREET/BUILDINGNUM/ZIPCODE）
            n_a0 = sum(1 for m in mapped if m["label"] == "address")
            merged = merge_address_fragments(mapped, text, address_label="address")
            n_a1 = sum(1 for m in merged if m["label"] == "address")
            addr_before += n_a0
            addr_after += n_a1
            if n_a1 < n_a0:
                merged_docs += 1

            # 3) 合并紧邻同类 span。openpii 把人名拆成 TITLE+GIVENNAME+SURNAME 等
            #    字段级 span 且 gap=0，跨界 token 会被重复标注产生 "E 接 E" 非法序列。
            n_b0 = len(merged)
            merged, n_adj = merge_adjacent_spans(merged, text)
            adj_before += n_b0
            adj_after += len(merged)
            if n_adj:
                adj_docs += 1

            cat.update(m["label"] for m in merged)
            n_out += 1
            fout.write(json.dumps({
                "source_text": text,
                "privacy_mask": merged,
                "uid": row.get("uid"),
                "source": tag,
            }, ensure_ascii=False) + "\n")

    print(f"  {src_path.name} -> {dst_path.name}: {n_in:,} 行读入, {n_out:,} 行输出")
    print(f"    地址碎片 {addr_before:,} -> {addr_after:,} "
          f"(合并 {addr_before - addr_after:,} 个, 涉及 {merged_docs:,} 篇)")
    print(f"    紧邻同类 span {adj_before:,} -> {adj_after:,} "
          f"(合并 {adj_before - adj_after:,} 个, 涉及 {adj_docs:,} 篇)  <- 修复非法 BIOES")
    if dropped:
        top = ", ".join(f"{k}={v}" for k, v in dropped.most_common(8))
        print(f"    丢弃无对应类别的 span: {sum(dropped.values()):,} 个 ({top})")
    return cat, n_out


def write_jsonl(rows, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def report(name, path: Path):
    n = 0
    spans = 0
    cat = Counter()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            n += 1
            ms = d["privacy_mask"]
            spans += len(ms)
            cat.update(m["label"] for m in ms)
    print(f"\n=== {name}: {n:,} 篇, {spans:,} span, 均 {spans/max(n,1):.1f} span/篇 ===")
    for k, v in cat.most_common():
        print(f"    {k:<16}{v:>8,}  {v/max(spans,1)*100:5.2f}%")
    return n


def main():
    ap = argparse.ArgumentParser(description="准备中文医疗+通用混训数据（Meddies 标签体系）")
    ap.add_argument("--val-permille", type=int, default=100,
                    help="医疗 held-out 千分比，默认 100 即 10%%")
    ap.add_argument("--skip-medical", action="store_true", help="跳过医疗数据（只重做通用）")
    ap.add_argument("--skip-general", action="store_true", help="跳过通用数据（只重做医疗）")
    args = ap.parse_args()

    print(f"Meddies 9 类: {MEDDIES_LABELS}\n")

    med_cat = Counter()
    n_med = 0
    if not args.skip_medical:
        print("=== [1/4] 提取 mixed 中文医疗数据 ===", flush=True)
        splits, med_cat, n_med, unknown = load_meddies_chinese(args.val_permille)
        if unknown:
            print(f"\n  [ERROR] 有 {sum(unknown.values()):,} 个 span 的 category 不在 "
                  f"MEDDIES_LABELS 内，已被丢弃：")
            for k, v in unknown.most_common():
                print(f"      {v:>8,}  {k!r}  码位={[hex(ord(c)) for c in k]}")
            print("  这通常意味着上游标签名与 MEDDIES_LABELS 写法不一致，"
                  "请核对 src/pii_labels.py 后重跑，不要忽略此告警。")
        else:
            print("\n  [OK] 所有 span 的 category 都落在 MEDDIES_LABELS 内，无静默丢弃")
        write_jsonl(splits["train"], DATA / "train_medical.jsonl")
        write_jsonl(splits["val"], DATA / "val_medical.jsonl")
        tot = len(splits["train"]) + len(splits["val"])
        print(f"  中文医疗 {n_med:,} 篇 -> train {len(splits['train']):,} / "
              f"val {len(splits['val']):,} (held-out {len(splits['val'])/max(tot,1)*100:.2f}%)")
        print(f"  span 总数 {sum(med_cat.values()):,}")
        for k, v in med_cat.most_common():
            print(f"    {k:<16}{v:>8,}  {v/max(sum(med_cat.values()),1)*100:5.2f}%")
    else:
        print("=== [1/4] 跳过医疗数据 ===")

    gen_cat = Counter()
    if not args.skip_general:
        print("\n=== [2/4] 转换 openpii 中文通用数据（含地址碎片合并）===", flush=True)
        for src, dst, tag in [
            ("train_zh.jsonl", "train_general.jsonl", "openpii_general"),
            ("val_zh.jsonl", "val_general.jsonl", "openpii_general"),
        ]:
            sp = DATA / src
            if not sp.exists():
                print(f"  [warn] {sp} 不存在，跳过")
                continue
            c, _ = convert_general(sp, DATA / dst, tag)
            gen_cat.update(c)
    else:
        print("\n=== [2/4] 跳过通用数据 ===")

    print("\n=== [3/4] 合并混训集与混合验证集 ===", flush=True)
    for tag, parts in [
        ("train_medzh.jsonl", ["train_medical.jsonl", "train_general.jsonl"]),
        # 训练期验证集（select_best_by=val_loss 用）。医疗为主、通用为辅，
        # 与最终报告口径一致；正式评测仍分别跑 val_medical / val_general。
        ("val_medzh.jsonl", ["val_medical.jsonl", "val_general.jsonl"]),
    ]:
        rows = []
        for p in parts:
            fp = DATA / p
            if fp.exists():
                with open(fp, "r", encoding="utf-8") as f:
                    rows += [ln.rstrip("\n") for ln in f if ln.strip()]
        with open(DATA / tag, "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + ("\n" if rows else ""))
        print(f"  {tag}: {len(rows):,} 篇  <- {' + '.join(parts)}")

    print("\n=== [4/4] 产物统计 ===")
    for name, p in [("医疗训练集", "train_medical.jsonl"),
                    ("医疗评测集", "val_medical.jsonl"),
                    ("通用训练集", "train_general.jsonl"),
                    ("通用评测集", "val_general.jsonl"),
                    ("混训集", "train_medzh.jsonl"),
                    ("混合验证集", "val_medzh.jsonl")]:
        fp = DATA / p
        if fp.exists():
            report(name, fp)
        else:
            print(f"\n=== {name}: {fp} 不存在 ===")
    print("\nDONE")


if __name__ == "__main__":
    main()
