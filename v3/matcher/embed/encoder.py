"""Sentence-transformer encoder with GPU auto-detect and content-hash vector cache."""

import json
import time
from pathlib import Path

import numpy as np

# How often the vector cache is checkpointed mid-encode. Each flush rewrites the
# whole matrix, so this trades a few seconds of IO against how much CPU work an
# interrupted run has to redo.
CACHE_FLUSH_SECONDS = 900.0

from ..normalize.attributes import flatten_specs
from ..util import sha256_text


def embedding_text(product, prefix=""):
    """Multi-view passage text: title | brand | attributes | specs digest.

    `prefix` is model-dependent ("passage: " for e5 models, empty for bge-m3).
    """
    attrs = product.get("attrs") or {}
    attr_parts = []
    for key in ("cpu", "gpu", "ram_gb", "storage_gb", "screen_in", "color", "network", "resolution"):
        value = attrs.get(key)
        if value:
            attr_parts.append(f"{key} {value}")
    if attrs.get("model_tokens"):
        attr_parts.append(" ".join(attrs["model_tokens"][:8]))
    views = [
        product.get("title") or "",
        product.get("normalized_brand") or "",
        " ".join(attr_parts),
        flatten_specs(product.get("specifications"))[:400],
    ]
    return prefix + " | ".join(v for v in views if v)


def model_prefix(model_name):
    """E5-family models require the 'passage: ' prefix; bge-m3 and most others do not."""
    return "passage: " if "e5" in model_name.lower() else ""


class Encoder:
    def __init__(self, model_name, fallback_model, device="auto", batch_size=128, cache_dir=".cache/vectors"):
        self.requested_model = model_name
        self.fallback_model = fallback_model
        self.device_setting = device
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self.model_name = model_name
        self.device = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import SentenceTransformer

        device = self.device_setting
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        # Only a genuine load failure downgrades the embedder. Running on CPU does
        # NOT: the fallback is a far weaker multilingual model, and embedding recall
        # decides which pairs the rest of the pipeline ever gets to see, so silently
        # swapping it would quietly cost matches. CPU is slower, not less correct —
        # and the vector cache makes it a one-time cost.
        try:
            self._model = SentenceTransformer(
                self.requested_model, device=device, model_kwargs=model_kwargs
            )
            self.model_name = self.requested_model
        except Exception:
            if not self.fallback_model:
                raise
            self._model = SentenceTransformer(
                self.fallback_model, device=device, model_kwargs=model_kwargs
            )
            self.model_name = self.fallback_model
        return self._model

    def encode_products(self, products, progress=None):
        """Return float32 matrix aligned with `products`; cache hits skip GPU work."""
        cache_meta_path = self.cache_dir / "meta.json"
        cache_vec_path = self.cache_dir / "vectors.npz"
        cached_meta, cached_vectors = self._load_cache(cache_meta_path, cache_vec_path)

        prefix = model_prefix(self.requested_model)
        texts = [embedding_text(p, prefix=prefix) for p in products]
        keys = [
            sha256_text(f"{self.requested_model}||{p['content_hash']}||{text}")
            for p, text in zip(products, texts)
        ]

        dim = cached_vectors.shape[1] if cached_vectors is not None and cached_vectors.size else None
        vectors = [None] * len(products)
        missing = []
        for index, key in enumerate(keys):
            row = cached_meta.get(key)
            if row is not None and cached_vectors is not None and row < len(cached_vectors):
                vectors[index] = cached_vectors[row]
            else:
                missing.append(index)

        reused = len(products) - len(missing)
        if missing:
            model = self._load_model()
            batch = self.batch_size
            # Encoding the full catalogue on CPU runs for hours, and the cache used
            # to be written only after the very last chunk — one interruption threw
            # all of it away. Flush periodically instead, recording only the keys
            # actually encoded so a partial flush is never mistaken for a full one.
            store_meta = dict(cached_meta)
            store_chunks = (
                [cached_vectors] if cached_vectors is not None and cached_vectors.size else []
            )
            next_row = sum(chunk.shape[0] for chunk in store_chunks)
            last_flush = time.monotonic()
            for start in range(0, len(missing), batch * 8):
                chunk_idx = missing[start : start + batch * 8]
                encoded = np.asarray(
                    model.encode(
                        [texts[i] for i in chunk_idx],
                        batch_size=batch,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ),
                    dtype=np.float32,
                )
                for pos, index in enumerate(chunk_idx):
                    vectors[index] = encoded[pos]
                    store_meta[keys[index]] = next_row + pos
                store_chunks.append(encoded)
                next_row += len(chunk_idx)
                dim = encoded.shape[1]
                # Cache keys are derived from requested_model, so never persist
                # vectors that actually came from the fallback — a later GPU run
                # would silently reuse them as if they were the real model's.
                if (
                    self.model_name == self.requested_model
                    and time.monotonic() - last_flush >= CACHE_FLUSH_SECONDS
                ):
                    store_chunks = [np.vstack(store_chunks)]
                    self._write_cache(cache_meta_path, cache_vec_path, store_meta, store_chunks[0])
                    last_flush = time.monotonic()
                if progress:
                    progress(min(start + batch * 8, len(missing)), len(missing))

            if self.model_name == self.requested_model:
                self._write_cache(cache_meta_path, cache_vec_path, store_meta, np.vstack(store_chunks))

        if dim is None:
            matrix = np.zeros((0, 0), dtype=np.float32)
        else:
            matrix = np.vstack(
                [v if v is not None else np.zeros(dim, dtype=np.float32) for v in vectors]
            ).astype(np.float32)

        return matrix, {
            "reused": reused,
            "encoded": len(missing),
            "model": self.model_name,
            "device": self.device or "cache",
        }

    def release(self):
        """Unload the sentence-transformer from GPU so the reranker can load."""
        self._model = None
        from ..gpu_util import release_gpu

        release_gpu()

    def _load_cache(self, meta_path, vec_path):
        if not meta_path.exists() or not vec_path.exists():
            return {}, None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("model") != self.requested_model:
                return {}, None
            data = np.load(vec_path)
            return {k: int(v) for k, v in meta.get("keys", {}).items()}, data["vectors"]
        except Exception:
            return {}, None

    def _write_cache(self, meta_path, vec_path, key_rows, matrix):
        """Write both halves of the cache atomically.

        Rows are append-only, so the row a key maps to never changes; that keeps an
        old meta consistent with a newer matrix if a crash lands between the two
        replaces. Uncompressed: zlib on a multi-GB float32 matrix costs minutes per
        flush and barely shrinks it.
        """
        vec_tmp = vec_path.with_name(vec_path.stem + ".tmp.npz")
        meta_tmp = meta_path.with_name(meta_path.stem + ".tmp.json")
        np.savez(vec_tmp, vectors=matrix)
        meta_tmp.write_text(
            json.dumps({"model": self.requested_model, "keys": key_rows}), encoding="utf-8"
        )
        vec_tmp.replace(vec_path)
        meta_tmp.replace(meta_path)
