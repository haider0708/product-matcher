"""GPU cross-encoder reranker: local precision layer that resolves the bulk of
ambiguous pairs before any LLM call.

Scores are sigmoid-normalized to [0, 1] and cached in SQLite keyed by the pair
content hash + model, so reruns and sweeps are nearly free.
"""

import numpy as np

from ..util import sha256_text
from .rules import HARD_CONFLICTS

CACHE_PREFIX = "rerank:"

# Conflicts that must always block a local auto-accept, regardless of model score:
# hard conflicts plus variant-defining soft conflicts (a RAM/storage/color/pack
# mismatch means a different sellable variant even when the model is confident).
BLOCKING_CONFLICTS = HARD_CONFLICTS | {
    "ram_conflict",
    "storage_conflict",
    "color_conflict",
    "capacity_conflict",
    "pack_size_conflict",
    "bundle_marker",
}


def pair_text(product):
    """Compact single-side text for the cross encoder."""
    attrs = product.get("attrs") or {}
    parts = [product.get("title") or ""]
    brand = product.get("normalized_brand")
    if brand:
        parts.append(f"marque {brand}")
    for key in ("cpu", "gpu", "ram_gb", "storage_gb", "screen_in", "color", "pack_size"):
        value = attrs.get(key)
        if value:
            parts.append(f"{key} {value}")
    return " | ".join(str(p) for p in parts)


class Reranker:
    def __init__(self, model_name, batch_size=48, device="auto", state_db=None):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device_setting = device
        self.db = state_db
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import CrossEncoder

        from ..gpu_util import release_gpu

        release_gpu()
        device = self.device_setting
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        self._model = CrossEncoder(
            self.model_name,
            device=device,
            max_length=256,
            model_kwargs=model_kwargs,
        )
        return self._model

    def _cache_key(self, left, right):
        content = "||".join(sorted([left["content_hash"], right["content_hash"]]))
        return CACHE_PREFIX + sha256_text(f"{self.model_name}||{content}")

    def score_pairs(self, pairs, products_by_id, progress=None):
        """pairs: list of ai-queue payloads (dicts with left_id/right_id/pair_id).

        Returns {pair_id: score in [0, 1]}.
        """
        if not pairs:
            return {}

        cache_keys = {}
        for pair in pairs:
            left = products_by_id[pair["left_id"]]
            right = products_by_id[pair["right_id"]]
            cache_keys[pair["pair_id"]] = self._cache_key(left, right)

        cached = self.db.ai_cache_get_many(cache_keys.values()) if self.db else {}
        scores = {}
        pending = []
        for pair in pairs:
            hit = cached.get(cache_keys[pair["pair_id"]])
            if hit is not None:
                scores[pair["pair_id"]] = float(hit["score"])
            else:
                pending.append(pair)

        if progress:
            progress(len(scores), len(pairs))
        if not pending:
            return scores

        model = self._load_model()
        texts = [
            (
                pair_text(products_by_id[pair["left_id"]]),
                pair_text(products_by_id[pair["right_id"]]),
            )
            for pair in pending
        ]

        cache_rows = []
        chunk = min(len(pending), max(self.batch_size * 4, 64))
        for start in range(0, len(pending), chunk):
            stop = min(start + chunk, len(pending))
            raw = model.predict(
                texts[start:stop],
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            normalized = _sigmoid(np.asarray(raw, dtype=np.float64))
            for offset, pair in enumerate(pending[start:stop]):
                score = float(normalized[offset])
                scores[pair["pair_id"]] = score
                cache_rows.append(
                    (
                        cache_keys[pair["pair_id"]],
                        pair["pair_id"],
                        self.model_name,
                        "rerank-v1",
                        {"score": round(score, 6)},
                    )
                )
            if self.db and cache_rows:
                self.db.ai_cache_set_many(cache_rows)
                cache_rows = []
            if progress:
                progress(len(scores), len(pairs))
        return scores


def _sigmoid(values):
    # bge-reranker outputs logits; some CrossEncoder configs already apply sigmoid.
    # Values outside [0, 1] are logits -> sigmoid; otherwise pass through.
    if values.size and (values.min() < 0.0 or values.max() > 1.0):
        return 1.0 / (1.0 + np.exp(-values))
    return values


def route_by_reranker(pairs, scores, accept_threshold, reject_threshold):
    """Split pairs into (accepted, rejected, remaining) based on reranker scores.

    Pairs with blocking conflicts are never auto-accepted here regardless of score.
    """
    accepted, rejected, remaining = [], [], []
    for pair in pairs:
        score = scores.get(pair["pair_id"])
        if score is None:
            remaining.append(pair)
            continue
        pair["reranker_score"] = round(score, 4)
        blocked = set(pair.get("rule_conflicts") or []) & BLOCKING_CONFLICTS
        if score >= accept_threshold and not blocked:
            accepted.append(pair)
        elif score <= reject_threshold:
            rejected.append(pair)
        else:
            remaining.append(pair)
    return accepted, rejected, remaining
