"""Download a single model's weight file via classic HTTP (Xet disabled), with
retry + resume. Writes progress to stdout AND a sidecar log so an external
poller can watch size growth.

    python scripts/dl_weights.py <repo> <filename> [filename2 ...]

Example:
    python scripts/dl_weights.py BAAI/bge-reranker-v2-m3 model.safetensors
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"

from huggingface_hub import hf_hub_download

LOG = Path("logs/dl_weights.log") if Path("logs").exists() else Path("dl_weights.log")


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: dl_weights.py <repo> <file> [file2 ...]")
        return 2
    repo = sys.argv[1]
    files = sys.argv[2:]
    log(f"start repo={repo} files={files} xet=disabled")
    ok = True
    for fname in files:
        for attempt in range(1, 6):
            try:
                t0 = time.time()
                log(f"downloading {fname} (attempt {attempt})")
                path = hf_hub_download(repo_id=repo, filename=fname)
                dt = time.time() - t0
                size = Path(path).stat().st_size
                log(f"OK {fname} {size/2**20:.1f} MB in {dt:.0f}s -> {path}")
                break
            except Exception as exc:
                log(f"FAIL {fname} attempt {attempt}: {type(exc).__name__}: {exc}")
                if attempt < 5:
                    wait = 5 * attempt
                    log(f"  retrying in {wait}s")
                    time.sleep(wait)
                else:
                    ok = False
    log("done" if ok else "done with failures")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
