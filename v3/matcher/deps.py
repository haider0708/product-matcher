"""Mandatory dependency verification. The pipeline refuses to run degraded."""

from importlib import import_module

MANDATORY = [
    ("numpy", "core numerics"),
    ("ijson", "streaming JSON ingest"),
    ("rapidfuzz", "fuzzy brand reconciliation"),
    ("httpx", "LLM API client"),
    ("orjson", "fast JSON serialization"),
    ("torch", "GPU/CPU tensor backend (install per README: CUDA wheel)"),
    ("sentence_transformers", "embedding + reranker models"),
    ("faiss", "global ANN index"),
    ("bm25s", "lexical retrieval"),
    ("polars", "columnar stage artifacts"),
    ("duckdb", "report analytics"),
    ("pyarrow", "parquet IO"),
    ("lightgbm", "pair classifier"),
    ("sklearn", "classifier metrics/utilities"),
    ("fastapi", "review UI server"),
]


class MissingDependency(RuntimeError):
    pass


def verify_dependencies():
    """Import every mandatory dependency; raise with a clear message if any is missing."""
    missing = []
    for module, purpose in MANDATORY:
        try:
            import_module(module)
        except ImportError as exc:
            missing.append(f"  - {module} ({purpose}): {exc}")
    if missing:
        raise MissingDependency(
            "Mandatory dependencies are missing - this build has no optional fallbacks.\n"
            + "\n".join(missing)
            + '\n\nFix with: pip install -e "." (and the CUDA torch wheel per README).'
        )


def dependency_report():
    """Return [(module, purpose, ok, detail)] for doctor output."""
    rows = []
    for module, purpose in MANDATORY:
        try:
            mod = import_module(module)
            version = getattr(mod, "__version__", "?")
            rows.append((module, purpose, True, version))
        except ImportError as exc:
            rows.append((module, purpose, False, str(exc)))
    return rows
