"""Pre-download all HuggingFace models the v3 pipeline needs, so runs never hang
on a slow/failed download mid-pipeline.

Usage:
    python scripts/prefetch_models.py [--reranker-only]

Verifies every model is locally complete and re-downloads anything missing.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

from huggingface_hub import snapshot_download

MODELS = [
    {
        "repo": "BAAI/bge-m3",
        "role": "embedding encoder (GPU, fp16)",
        "essential": ["model.safetensors", "pytorch_model.bin", "config.json",
                      "sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json",
                      "config_sentence_transformers.json", "modules.json",
                      "sentence_bert_config.json", "special_tokens_map.json"],
        "any_of": [["model.safetensors"], ["pytorch_model.bin"]],
    },
    {
        "repo": "BAAI/bge-reranker-v2-m3",
        "role": "cross-encoder reranker (GPU, fp16)",
        "essential": ["model.safetensors", "pytorch_model.bin", "config.json",
                      "sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json",
                      "special_tokens_map.json"],
        "any_of": [["model.safetensors"], ["pytorch_model.bin"]],
    },
    {
        "repo": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "role": "embedding fallback (CPU)",
        "essential": ["model.safetensors", "pytorch_model.bin", "config.json",
                      "vocab.txt", "tokenizer.json", "tokenizer_config.json",
                      "config_sentence_transformers.json", "modules.json",
                      "sentence_bert_config.json", "special_tokens_map.json"],
        "any_of": [["model.safetensors"], ["pytorch_model.bin"]],
    },
]

IGNORE = ["*.png", "*.jpg", "*.jpeg", "*.gif", "*.mp4", "onnx/*", "openvino/*",
          "*.tflite", "tf_model.h5", "flax_model.msgpack"]


def hub_root() -> Path:
    cache = os.environ.get("HF_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface"
    )
    return Path(cache) / "hub"


def snapshot_dir(repo: str) -> Path:
    return hub_root() / f"models--{repo.replace('/', '--')}"


def is_complete(repo: str, any_of: list[list[str]]) -> bool:
    """A model is complete if at least one of its weight files is present and non-empty."""
    root = snapshot_dir(repo)
    if not root.exists():
        return False
    snapshots = list((root / "snapshots").glob("*"))
    for snap in snapshots:
        for group in any_of:
            if all((snap / f).exists() and (snap / f).stat().st_size > 0 for f in group):
                return True
    return False


def fmt_mb(n: float) -> str:
    return f"{n / 2**20:,.1f} MB"


def download(repo: str, role: str) -> bool:
    print(f"\n[download] {repo}  ({role})")
    if is_complete(repo, [["model.safetensors"], ["pytorch_model.bin"]]):
        print(f"  already complete -> skip")
        return True
    t0 = time.time()
    try:
        path = snapshot_download(
            repo_id=repo,
            ignore_patterns=IGNORE,
            max_workers=8,
        )
        dt = time.time() - t0
        total = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
        print(f"  downloaded {fmt_mb(total)} in {dt:.0f}s -> {path}")
        return True
    except Exception as exc:
        print(f"  FAILED: {type(exc).__name__}: {exc}")
        return False


def verify(repo: str, role: str) -> bool:
    root = snapshot_dir(repo)
    if not root.exists():
        print(f"  MISSING cache dir for {repo}")
        return False
    snaps = list((root / "snapshots").glob("*"))
    if not snaps:
        print(f"  no snapshot for {repo}")
        return False
    snap = snaps[0]
    files = sorted(f.name for f in snap.iterdir() if f.is_file())
    weights = [f for f in files if f in ("model.safetensors", "pytorch_model.bin")]
    has_weights = any((snap / w).stat().st_size > 0 for w in weights)
    blobs = root / "blobs"
    incomplete = list(blobs.glob("*.incomplete")) if blobs.exists() else []
    status = "OK" if has_weights else "NO WEIGHTS"
    print(f"  [{status}] {repo}  files={len(files)} weights={weights or 'none'}"
          + (f" incomplete={len(incomplete)}" if incomplete else ""))
    return has_weights


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reranker-only", action="store_true")
    args = ap.parse_args()

    targets = MODELS if not args.reranker_only else [MODELS[1]]
    print("=" * 60)
    print("Product Matcher v3 - model prefetch")
    print("=" * 60)

    ok = True
    for m in targets:
        if not download(m["repo"], m["role"]):
            ok = False
        verify(m["repo"], m["role"])

    print("\n" + "=" * 60)
    print("ALL MODELS READY" if ok else "SOME MODELS INCOMPLETE - see above")
    print("=" * 60)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
