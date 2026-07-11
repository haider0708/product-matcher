"""Union of all retrieval channels into one candidate set with per-pair evidence."""

from collections import Counter


class CandidateSet:
    """pair (left_id, right_id) -> {"sources": set, "emb_sim": float|None, "bm25": float|None}"""

    def __init__(self):
        self.pairs: dict[tuple[str, str], dict] = {}
        self.stats: Counter[str] = Counter()

    def add_blocking(self, blocking, per_source_stats):
        for pair, sources in blocking.items():
            entry = self._entry(pair)
            entry["sources"].update(sources)
        for source, count in per_source_stats.items():
            self.stats[source] += count

    def add_embedding(self, knn):
        for pair, similarity in knn.items():
            entry = self._entry(pair)
            entry["sources"].add("embedding")
            if similarity > (entry["emb_sim"] or 0.0):
                entry["emb_sim"] = similarity
        self.stats["embedding"] += len(knn)

    def add_bm25(self, lexical):
        for pair, score in lexical.items():
            entry = self._entry(pair)
            entry["sources"].add("bm25")
            if score > (entry["bm25"] or 0.0):
                entry["bm25"] = score
        self.stats["bm25"] += len(lexical)

    def _entry(self, pair):
        entry = self.pairs.get(pair)
        if entry is None:
            entry = {"sources": set(), "emb_sim": None, "bm25": None}
            self.pairs[pair] = entry
        return entry

    def __len__(self):
        return len(self.pairs)

    def summary(self):
        multi_source = sum(1 for e in self.pairs.values() if len(e["sources"]) > 1)
        return {
            "total_pairs": len(self.pairs),
            "multi_source_pairs": multi_source,
            "per_retriever_hits": dict(self.stats),
        }
