import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .normalization import extract_attributes, normalize_brand, normalize_text, product_text, title_tokens
from .state import product_key, sha256_text


DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_BACKEND = "sentence-transformers"


@dataclass
class EmbeddingBuildResult:
    vectors_by_id: dict
    rebuilt_count: int
    reused_count: int
    model_name: str
    backend: str = EMBEDDING_BACKEND
    skipped_blocks: int = 0
    vector_count: int = 0
    duration_ms: int = 0
    device: str = "auto"


class LocalSentenceTransformerEmbedder:
    def __init__(self, model_name=DEFAULT_EMBEDDING_MODEL, device="auto"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.backend = EMBEDDING_BACKEND

    def _model(self):
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Real embeddings require sentence-transformers, numpy, and scikit-learn. "
                    "Install them with: pip install -r requirements.txt"
                ) from exc
            if self.device and self.device != "auto":
                self.model = SentenceTransformer(self.model_name, device=self.device)
            else:
                self.model = SentenceTransformer(self.model_name)
        return self.model

    def encode(self, texts, batch_size=64):
        vectors = self._model().encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist() if hasattr(vectors, "tolist") else vectors

    def download(self):
        self._model()


class EmbeddingCache:
    def __init__(
        self,
        cache_dir=".matcher_cache/embeddings",
        model_name=DEFAULT_EMBEDDING_MODEL,
        embedder=None,
        device="auto",
        batch_size=64,
    ):
        self.cache_dir = Path(cache_dir)
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.embedder = embedder or LocalSentenceTransformerEmbedder(model_name, device=device)
        self.metadata_path = self.cache_dir / "metadata.json"
        self.vector_path = self.cache_dir / "vectors.npz"

    def download_model(self):
        if hasattr(self.embedder, "download"):
            self.embedder.download()
        else:
            self.embedder.encode(["passage: dependency check"], batch_size=1)

    def get_or_build(self, products_by_id, rebuild=False):
        start = time.perf_counter()
        np = require_numpy()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache = {"items": {}} if rebuild else self._load_cache(np)
        cached_vectors = cache.get("vectors_by_key", {})
        cached_items = cache.get("items", {})

        vectors_by_id = {}
        output_items = {}
        missing = []
        reused_count = 0

        for product_id, product in products_by_id.items():
            key = embedding_cache_key(product)
            legacy_key = product_key(product)
            text = embedding_text(product)
            text_hash = sha256_text(text)
            cached = cached_items.get(key)
            cached_vector_key = key
            if not cached and legacy_key != key:
                cached = cached_items.get(legacy_key)
                cached_vector_key = legacy_key
            if (
                cached
                and cached.get("hash") == text_hash
                and cached.get("model") == self.model_name
                and cached_vector_key in cached_vectors
            ):
                vector = cached_vectors[cached_vector_key]
                vectors_by_id[product_id] = vector
                output_items[key] = {
                    "hash": text_hash,
                    "model": self.model_name,
                    "backend": EMBEDDING_BACKEND,
                    "product_id": product_id,
                }
                reused_count += 1
            else:
                missing.append((product_id, key, text_hash, text))

        rebuilt_count = 0
        if missing:
            texts = [item[3] for item in missing]
            encoded = self._encode(texts)
            for (product_id, key, text_hash, _), vector in zip(missing, encoded):
                vector = normalize_vector([float(value) for value in vector])
                vectors_by_id[product_id] = vector
                output_items[key] = {
                    "hash": text_hash,
                    "model": self.model_name,
                    "backend": EMBEDDING_BACKEND,
                    "product_id": product_id,
                }
                rebuilt_count += 1

        self._write_cache(np, output_items, vectors_by_id, products_by_id)
        return EmbeddingBuildResult(
            vectors_by_id=vectors_by_id,
            rebuilt_count=rebuilt_count,
            reused_count=reused_count,
            model_name=self.model_name,
            backend=EMBEDDING_BACKEND,
            vector_count=len(vectors_by_id),
            duration_ms=int((time.perf_counter() - start) * 1000),
            device=self.device,
        )

    def candidate_pairs(self, products_by_id, top_k=3, min_similarity=0.78, rebuild=False, max_block_size=120):
        result = self.get_or_build(products_by_id, rebuild=rebuild)
        pair_scores = {}
        skipped_blocks = 0

        for ids in embedding_blocks(products_by_id).values():
            ids = sorted(set(ids))
            if len(ids) < 2:
                continue
            if len(ids) > max_block_size:
                skipped_blocks += 1
                continue
            for index, left_id in enumerate(ids):
                left_shop = left_id.split(":", 1)[0]
                left_vector = result.vectors_by_id[left_id]
                for right_id in ids[index + 1 :]:
                    if left_shop == right_id.split(":", 1)[0]:
                        continue
                    score = cosine(left_vector, result.vectors_by_id[right_id])
                    if score >= min_similarity:
                        key = tuple(sorted([left_id, right_id]))
                        pair_scores[key] = max(score, pair_scores.get(key, 0.0))

        neighbors = defaultdict(list)
        for (left_id, right_id), score in pair_scores.items():
            neighbors[left_id].append((score, right_id))
            neighbors[right_id].append((score, left_id))

        pairs = set()
        for left_id, scored in neighbors.items():
            for _, right_id in sorted(scored, reverse=True)[:top_k]:
                pairs.add(tuple(sorted([left_id, right_id])))
        result.skipped_blocks = skipped_blocks
        return pairs, result

    def _encode(self, texts):
        try:
            return self.embedder.encode(texts, batch_size=self.batch_size)
        except TypeError:
            return self.embedder.encode(texts)

    def _load_cache(self, np):
        if not self.metadata_path.exists() or not self.vector_path.exists():
            return {"items": {}, "vectors_by_key": {}}
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            vectors_file = np.load(self.vector_path, allow_pickle=True)
            product_keys = list(vectors_file["product_keys"])
            vectors = vectors_file["vectors"]
            return {
                "items": metadata.get("items", {}),
                "vectors_by_key": {
                    str(product_key_value): normalize_vector([float(value) for value in vector])
                    for product_key_value, vector in zip(product_keys, vectors)
                },
            }
        except Exception:
            return {"items": {}, "vectors_by_key": {}}

    def _write_cache(self, np, items, vectors_by_id, products_by_id):
        product_keys = []
        product_ids = []
        vectors = []
        for product_id in sorted(vectors_by_id):
            key = embedding_cache_key(products_by_id[product_id])
            product_keys.append(key)
            product_ids.append(product_id)
            vectors.append(vectors_by_id[product_id])
            items[key]["index"] = len(product_keys) - 1

        metadata = {
            "model_name": self.model_name,
            "backend": EMBEDDING_BACKEND,
            "device": self.device,
            "items": items,
        }
        self.metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(
            self.vector_path,
            product_keys=np.array(product_keys, dtype=object),
            product_ids=np.array(product_ids, dtype=object),
            vectors=np.array(vectors, dtype="float32"),
        )


def download_embedding_model(model_name=DEFAULT_EMBEDDING_MODEL, device="auto"):
    embedder = LocalSentenceTransformerEmbedder(model_name, device=device)
    embedder.download()


def require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Real embeddings require numpy. Install complete dependencies with: pip install -r requirements.txt"
        ) from exc
    return np


def embedding_text(product):
    return "passage: " + product_text(product)


def embedding_cache_key(product):
    shop = str(product.get("shop") or "").strip().lower()
    url = str(product.get("url") or "").strip()
    if url:
        return f"{shop}:url:{sha256_text(url)}"
    return f"{product_key(product)}:text:{sha256_text(embedding_text(product))}"


def embedding_blocks(products_by_id):
    blocks = defaultdict(list)
    for product_id, product in products_by_id.items():
        category = normalize_text(product.get("canonical_category") or product.get("top_category"))
        brand = normalize_brand(product.get("brand"))
        brand_key = brand or "unknown"
        blocks[("category", category)].append(product_id)
        if brand:
            blocks[("category_brand", category, brand_key)].append(product_id)

        attrs = extract_attributes(product.get("title"), product.get("specifications"))
        for model in attrs.get("model_tokens", [])[:5]:
            blocks[("model", category, model)].append(product_id)
            if brand:
                blocks[("brand_model", category, brand, model)].append(product_id)

        for token in title_tokens(product.get("title"))[:8]:
            if any(char.isdigit() for char in token) or len(token) >= 7:
                blocks[("token", category, brand_key, token)].append(product_id)
    return blocks


def normalize_vector(vector):
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return vector
    return [value / norm for value in vector]


def cosine(left, right):
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)
