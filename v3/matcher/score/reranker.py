"""GPU cross-encoder reranker: local precision layer that resolves the bulk of
ambiguous pairs before any LLM call.

Scores are sigmoid-normalized to [0, 1] and cached in SQLite keyed by the pair
content hash + model, so reruns and sweeps are nearly free.
"""

from pathlib import Path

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
    def __init__(self, model_name, batch_size=48, device="auto", state_db=None, model_path=None):
        # `model_name` is the identity (cache key); `model_path` is only where the weights
        # are loaded from. Keeping them apart is what lets one machine use a hand-fetched
        # copy without its filesystem layout leaking into either the config or the cache.
        self.model_name = model_name
        self.model_path = str(model_path) if model_path else ""
        self.batch_size = batch_size
        self.device_setting = device
        self.db = state_db
        self._model = None
        # None = undecided. Set once (never per chunk) so identical pairs can
        # never be scored on two different scales depending on their chunk.
        self._raw_logits = None

    def _weights_source(self):
        """Local directory if one is configured AND present, else the hub id.

        A configured-but-missing path is ignored rather than fatal: it means a config or
        .env travelled to a machine that never downloaded the weights, and the hub id is
        the correct thing to fall back to. Silent only in the sense that it is not an
        error -- it is reported, because loading different weights than intended would
        change every score.
        """
        if self.model_path and Path(self.model_path).is_dir():
            return self.model_path
        if self.model_path:
            print(
                f"reranker: {self.model_path} not found, loading {self.model_name} from the hub"
            )
        return self.model_name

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
        kwargs = {"device": device, "max_length": 256, "model_kwargs": model_kwargs}
        source = self._weights_source()
        # Pin the activation to identity so predict() always returns raw logits and
        # we apply the sigmoid ourselves. The kwarg was renamed across
        # sentence-transformers majors, so try both before falling back to
        # detecting the scale once from the first chunk.
        for kwarg in ("activation_fn", "activation_fct"):
            try:
                self._model = CrossEncoder(source, **{kwarg: torch.nn.Identity()}, **kwargs)
                self._raw_logits = True
                return self._model
            except TypeError:
                continue
        self._model = CrossEncoder(source, **kwargs)
        return self._model

    def _normalize(self, raw):
        """Map model output to [0, 1], deciding the scale once for the whole run."""
        values = np.asarray(raw, dtype=np.float64)
        # A ranking cross-encoder emits one score per pair, but the exact shape varies
        # by sentence-transformers version: (n,) or (n, 1). Anything wider is a
        # multi-label classifier rather than a reranker, and picking one of its columns
        # would silently invent a relevance score, so say so instead.
        if values.ndim > 1:
            if values.shape[-1] != 1:
                raise ValueError(
                    f"{self.model_name} returns {values.shape[-1]} scores per pair; a reranker "
                    "must return exactly 1. Check reranker.model in the config."
                )
            values = values.reshape(values.shape[0])
        if self._raw_logits is None:
            self._raw_logits = bool(values.size and (values.min() < 0.0 or values.max() > 1.0))
        if not self._raw_logits:
            return values
        # Overflow-safe sigmoid: large negative logits would blow up exp(-x).
        out = np.empty_like(values)
        pos = values >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-values[pos]))
        exp_neg = np.exp(values[~pos])
        out[~pos] = exp_neg / (1.0 + exp_neg)
        return out

    def _cache_key(self, left, right):
        content = "||".join(sorted([left["content_hash"], right["content_hash"]]))
        return CACHE_PREFIX + sha256_text(f"{self.model_name}||{content}")

    def _legacy_cache_key(self, left, right):
        """Key these scores were written under before identity and location were split.

        `model` used to hold the local directory, so ~669k already-computed scores are
        filed under a path rather than the hub id. The weights are the same (the copy is
        sha256-checked against the upstream blob), so the scores are the same, and reading
        them is worth ~a day of CPU. Returns None once no local path is configured.
        """
        if not self.model_path:
            return None
        content = "||".join(sorted([left["content_hash"], right["content_hash"]]))
        return CACHE_PREFIX + sha256_text(f"{self.model_path}||{content}")

    def score_pairs(self, pairs, products_by_id, progress=None):
        """pairs: list of ai-queue payloads (dicts with left_id/right_id/pair_id).

        Returns {pair_id: score in [0, 1]}.
        """
        if not pairs:
            return {}

        cache_keys = {}
        legacy_keys = {}
        for pair in pairs:
            left = products_by_id[pair["left_id"]]
            right = products_by_id[pair["right_id"]]
            cache_keys[pair["pair_id"]] = self._cache_key(left, right)
            legacy = self._legacy_cache_key(left, right)
            if legacy:
                legacy_keys[pair["pair_id"]] = legacy

        # Both key generations in one lookup -- an alias should not cost a second round
        # trip per batch.
        wanted = list(cache_keys.values()) + list(legacy_keys.values())
        cached = self.db.ai_cache_get_many(wanted) if self.db else {}
        scores = {}
        pending = []
        for pair in pairs:
            hit = cached.get(cache_keys[pair["pair_id"]])
            if hit is None and pair["pair_id"] in legacy_keys:
                hit = cached.get(legacy_keys[pair["pair_id"]])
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
            normalized = self._normalize(raw)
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
