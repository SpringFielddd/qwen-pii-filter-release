"""并行下载 Meddies/meddies-pii-mixed 的 8 个 parquet 分片到 data/raw/meddies/。

走 hf-mirror 镜像（huggingface.co 直连超时）。支持断点续传。
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://hf-mirror.com/datasets/Meddies/meddies-pii-mixed/resolve/main/data/"
OUT = Path("data/raw/meddies")
OUT.mkdir(parents=True, exist_ok=True)


def download(i: int) -> str:
    name = f"train-0000{i}-of-00008.parquet"
    url = BASE + name
    dst = OUT / name
    for attempt in range(1, 6):
        pos = dst.stat().st_size if dst.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        t0 = time.time()
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 600)) as r:
                if pos and r.status_code == 416:      # 已完整
                    return f"shard {i}: already complete ({pos:,} B)"
                r.raise_for_status()
                mode = "ab" if (pos and r.status_code == 206) else "wb"
                if mode == "wb":
                    pos = 0
                total = int(r.headers.get("content-length", 0)) + pos
                with open(dst, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            size = dst.stat().st_size
            dt = time.time() - t0
            if total and size < total:                 # 未下完，重试续传
                raise IOError(f"incomplete {size}/{total}")
            return (f"shard {i}: OK {size:,} B in {dt:.0f}s "
                    f"({size/1e6/max(dt,1e-6):.1f} MB/s)")
        except Exception as e:                          # noqa: BLE001
            print(f"  shard {i} attempt {attempt} failed: {e}", flush=True)
            time.sleep(5 * attempt)
    return f"shard {i}: FAILED after 5 attempts"


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as ex:
        for msg in ex.map(download, range(8)):
            print(msg, flush=True)
    files = sorted(OUT.glob("*.parquet"))
    tot = sum(f.stat().st_size for f in files)
    print(f"\n=== DONE: {len(files)} files, {tot/1e9:.2f} GB ===")
    sys.exit(0 if len(files) == 8 else 1)
