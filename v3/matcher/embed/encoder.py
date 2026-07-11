"""Sentence-transformer encoder with GPU auto-detect and content-hash vector cache."""

import json
from pathlib import Path

import numpy as np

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
        model_name = self.requested_model
        if device == "cpu" and self.fallback_model:
            # Large multilingual models are too slow on CPU for 166K items.
            model_name = self.fallback_model
        self.model_name = model_name
        model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        self._model = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)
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
            encoded_chunks = []
            for start in range(0, len(missing), batch * 8):
                chunk_idx = missing[start : start + batch * 8]
                chunk = model.encode(
                    [texts[i] for i in chunk_idx],
                    batch_size=batch,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                encoded_chunks.append(np.asarray(chunk, dtype=np.float32))
                if progress:
                    progress(min(start + batch * 8, len(missing)), len(missing))
            encoded = np.vstack(encoded_chunks)
            for pos, index in enumerate(missing):
                vectors[index] = encoded[pos]
            dim = encoded.shape[1]

        if dim is None:
            matrix = np.zeros((0, 0), dtype=np.float32)
        else:
            matrix = np.vstack(
                [v if v is not None else np.zeros(dim, dtype=np.float32) for v in vectors]
            ).astype(np.float32)

        self._write_cache(cache_meta_path, cache_vec_path, keys, matrix)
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

    def _write_cache(self, meta_path, vec_path, keys, matrix):
        meta = {"model": self.requested_model, "keys": {key: i for i, key in enumerate(keys)}}
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        np.savez_compressed(vec_path, vectors=matrix)
