"""BM25 lexical retrieval over normalized titles (complements dense retrieval)."""

import bm25s


def bm25_pairs(product_ids, shops, token_lists, top_k=10, progress=None):
    """Return {(left_id, right_id): normalized_score} using bm25s, cross-shop only."""
    corpus_tokens = [tokens if tokens else ["__empty__"] for tokens in token_lists]
    corpus_text = [" ".join(tokens) for tokens in corpus_tokens]
    tokenized = bm25s.tokenize(corpus_text, stopwords=None, show_progress=False)
    retriever = bm25s.BM25()
    retriever.index(tokenized, show_progress=False)

    pairs: dict[tuple[str, str], float] = {}
    batch = 4096
    total = len(product_ids)
    for start in range(0, total, batch):
        stop = min(start + batch, total)
        query_tokens = bm25s.tokenize(corpus_text[start:stop], stopwords=None, show_progress=False)
        results, scores = retriever.retrieve(query_tokens, k=min(top_k + 1, total), show_progress=False)
        for row in range(stop - start):
            i = start + row
            row_scores = scores[row]
            max_score = float(row_scores[0]) if len(row_scores) else 0.0
            if max_score <= 0:
                continue
            for j_pos in range(len(results[row])):
                j = int(results[row][j_pos])
                if j == i or shops[i] == shops[j]:
                    continue
                norm = float(row_scores[j_pos]) / max_score
                if norm < 0.35:
                    break
                left, right = sorted([product_ids[i], product_ids[j]])
                key = (left, right)
                if norm > pairs.get(key, 0.0):
                    pairs[key] = norm
        if progress:
            progress(stop, total)
    return pairs
