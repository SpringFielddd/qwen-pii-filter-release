"""生成按语言分层随机抽样的数据子集。

为什么需要这个脚本
------------------
`train_all.jsonl` 和 `val_all.jsonl` 都是**按语言分块排列**的，不是随机打乱：

    train_all.jsonl  前 29,908 条全是 English
    val_all.jsonl    前  7,946 条全是 English

实测：`train_all[:20000]` 的语言分布 = `{English: 20000 (100.0%)}`。

因此以下两种做法都会得到**纯英文子集**，而不是多语言子集：

    head -20000 data/train_all.jsonl          # ✗ 全是英文
    max_samples: 20000                        # ✗ 全是英文（pii_train.py 按顺序截断）

历史上 Qwen3-1.7B 的一次网格调参（run_000~run_008，`max_samples: 10000`）
就踩了这个坑，9 组实验实际只在英文上跑。

需要多语言子集时，必须用本脚本做分层随机抽样。

用法
----
    # 每语言等量抽样（用于评估对比，各语言权重相同）
    python scripts/make_stratified_sample.py \
        --input data/val_all.jsonl \
        --output data/val_all_sample600.jsonl \
        --per-language 100

    # 按原始比例抽样（用于训练子集，保持真实语言分布）
    python scripts/make_stratified_sample.py \
        --input data/train_all.jsonl \
        --output data/train_all_sample20k.jsonl \
        --total 20000

两种模式的区别
--------------
    --per-language N   每语言固定抽 N 条，输出语言分布均匀。
                       适合评估：各语言的指标有同等样本量，便于横向比较。
    --total N          按各语言在原始文件中的占比分配名额，保持真实分布。
                       适合训练：不改变模型看到的语言比例。

`--seed` 默认 42，固定后可精确复现同一份抽样。
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def group_by_language(records: list, lang_field: str) -> dict:
    """按语言分组。缺失语言字段的记录归入 'unknown'。"""
    groups = defaultdict(list)
    for r in records:
        groups[r.get(lang_field) or "unknown"].append(r)
    return dict(groups)


def allocate_quota(groups: dict, per_language: int, total: int) -> dict:
    """计算每种语言的抽样名额。"""
    if per_language:
        # 每语言等量；不足则取全部
        return {lang: min(per_language, len(rs)) for lang, rs in groups.items()}

    # 按原始比例分配 total 名额
    n_all = sum(len(rs) for rs in groups.values())
    quota = {}
    for lang, rs in groups.items():
        quota[lang] = min(len(rs), max(1, round(total * len(rs) / n_all)))

    # 修正四舍五入造成的总数偏差：从名额最多的语言增减
    diff = total - sum(quota.values())
    while diff != 0:
        order = sorted(quota, key=lambda l: -quota[l]) if diff < 0 else \
                sorted(quota, key=lambda l: -(len(groups[l]) - quota[l]))
        lang = order[0]
        step = 1 if diff > 0 else -1
        if 0 < quota[lang] + step <= len(groups[lang]):
            quota[lang] += step
            diff -= step
        else:
            break
    return quota


def main():
    ap = argparse.ArgumentParser(
        description="生成按语言分层随机抽样的数据子集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("用法\n----")[0],
    )
    ap.add_argument("--input", required=True, help="输入 JSONL（需含语言字段）")
    ap.add_argument("--output", required=True, help="输出 JSONL")
    ap.add_argument("--per-language", type=int, default=0,
                    help="每语言抽多少条（均匀分布，适合评估）")
    ap.add_argument("--total", type=int, default=0,
                    help="总共抽多少条（按原始比例，适合训练）")
    ap.add_argument("--lang-field", default="language",
                    help="语言字段名（默认 language）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    ap.add_argument("--no-shuffle", action="store_true",
                    help="不打乱输出顺序（默认按语言分组后整体打乱）")
    args = ap.parse_args()

    if bool(args.per_language) == bool(args.total):
        raise SystemExit("错误：--per-language 与 --total 必须且只能指定一个")

    inp, out = Path(args.input), Path(args.output)
    if not inp.exists():
        raise SystemExit(f"错误：输入文件不存在 {inp}")

    records = load_jsonl(inp)
    groups = group_by_language(records, args.lang_field)
    if len(groups) == 1 and "unknown" in groups:
        raise SystemExit(
            f"错误：{inp} 里没有 '{args.lang_field}' 字段，无法分层抽样。"
            f"单语言数据集不需要本脚本。"
        )

    quota = allocate_quota(groups, args.per_language, args.total)

    rng = random.Random(args.seed)
    sample = []
    print(f"输入: {inp}  共 {len(records):,} 条，{len(groups)} 种语言")
    print(f"种子: {args.seed}   模式: "
          f"{'每语言 ' + str(args.per_language) + ' 条' if args.per_language else '总计 ' + str(args.total) + ' 条（按比例）'}")
    print()
    print(f"{'语言':<12}{'原始':>9}{'抽取':>9}{'原始占比':>10}{'抽样占比':>10}")
    print("-" * 50)
    for lang in sorted(groups):
        picked = rng.sample(groups[lang], quota[lang])
        sample.extend(picked)
        orig_pct = len(groups[lang]) / len(records) * 100
        print(f"{lang:<12}{len(groups[lang]):>9,}{quota[lang]:>9,}"
              f"{orig_pct:>9.1f}%{'':>4}")

    if not args.no_shuffle:
        rng.shuffle(sample)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    got = Counter(r.get(args.lang_field) or "unknown" for r in sample)
    print("-" * 50)
    print(f"输出: {out}  共 {len(sample):,} 条")
    print(f"实际语言分布: {dict(sorted(got.items(), key=lambda x: -x[1]))}")
    if not args.no_shuffle:
        print("（已打乱顺序，避免下游按顺序读取时产生语言偏置）")


if __name__ == "__main__":
    main()
