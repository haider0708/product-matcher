import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

from .embeddings import DEFAULT_EMBEDDING_MODEL
from .ingest import discover_shop_files, load_json_rows

DEPENDENCIES = {
    "openai": "openai",
    "sentence_transformers": "sentence_transformers",
    "numpy": "numpy",
    "sklearn": "sklearn",
    "torch": "torch",
    "faiss": "faiss",
    "hnswlib": "hnswlib",
}


def run_preflight(
    input_root="ALL DATA/merged_data_new/retail",
    use_ai=False,
    use_embeddings=False,
    ann_backends=None,
    embedding_model=DEFAULT_EMBEDDING_MODEL,
    embedding_device="auto",
    ai_provider="azure",
):
    root = Path(input_root)
    shops = discover_shop_files(root)
    raw_rows = count_raw_rows(shops)
    dependencies = {
        name: module_available(module) for name, module in DEPENDENCIES.items()
    }
    requested_ann = normalize_list(ann_backends) or ["faiss", "hnsw", "sklearn"]
    ann = ann_backend_status(requested_ann, dependencies)
    azure = azure_status()
    ollama_status = _ollama_status()
    openai_status = _openai_status()
    errors = []
    warnings = []

    if not shops:
        errors.append(f"No retail shop product files found under {root}")

    if use_ai:
        if not dependencies["openai"]:
            errors.append("openai package is required for AI runs")
        if ai_provider == "azure":
            if not azure["api_key_present"]:
                errors.append("AZURE_OPENAI_API_KEY is required for Azure AI runs")
            if not azure["endpoint_present"]:
                errors.append(
                    "Set AIPILOT_OPENAI_BASE_URL, AZURE_OPENAI_ENDPOINT, or AZURE_RESOURCE_NAME for Azure AI runs"
                )
        elif ai_provider == "openai":
            if not openai_status["api_key_present"]:
                errors.append(
                    "OPENAI_API_KEY is required for OpenAI (ChatGPT) runs. "
                    "Set it via --openai-api-key or the OPENAI_API_KEY environment variable."
                )
        elif ai_provider == "ollama":
            if not ollama_status["reachable"]:
                warnings.append(
                    f"Ollama does not appear to be running at {ollama_status['base_url']}. "
                    "Start Ollama and pull your model before running."
                )

    if use_embeddings:
        for name in ["sentence_transformers", "numpy", "sklearn"]:
            if not dependencies[name]:
                errors.append(f"{name} package is required for embedding runs")
        for backend, item in ann.items():
            if backend != "nested" and not item["available"]:
                warnings.append(
                    f"Optional ANN backend '{backend}' is not installed; using available backends instead"
                )
    if use_embeddings and not any(item["available"] for item in ann.values()):
        warnings.append(
            "No requested ANN backend is available; embedding search will fall back to nested block search"
        )

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "python": {
            "version": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "input": {
            "root": str(root),
            "exists": root.exists(),
            "shop_count": len(shops),
            "raw_rows": raw_rows,
            "sample_shops": sorted(shops)[:12],
        },
        "ai_provider": ai_provider,
        "azure": azure,
        "ollama": ollama_status,
        "openai": openai_status,
        "dependencies": dependencies,
        "ann_backends": ann,
        "embeddings": {
            "requested": bool(use_embeddings),
            "model": embedding_model if use_embeddings else None,
            "device": embedding_device if use_embeddings else None,
        },
    }


def count_raw_rows(shops):
    total = 0
    for path in shops.values():
        try:
            total += len(load_json_rows(path))
        except Exception:
            continue
    return total


def module_available(module_name):
    return importlib.util.find_spec(module_name) is not None


def azure_status():
    env = os.environ
    endpoint_present = bool(
        env.get("AIPILOT_OPENAI_BASE_URL")
        or env.get("AZURE_OPENAI_ENDPOINT")
        or env.get("AZURE_RESOURCE_NAME")
    )
    deployments_raw = env.get("AZURE_OPENAI_DEPLOYMENTS_JSON")
    deployments_configured = False
    if deployments_raw:
        try:
            parsed = json.loads(deployments_raw)
            deployments_configured = bool(parsed)
        except json.JSONDecodeError:
            deployments_configured = False
    return {
        "api_key_present": bool(env.get("AZURE_OPENAI_API_KEY")),
        "endpoint_present": endpoint_present,
        "deployments_json_present": bool(deployments_raw),
        "deployments_json_valid": deployments_configured if deployments_raw else None,
        "api_version_present": bool(env.get("AZURE_OPENAI_API_VERSION")),
    }


def ann_backend_status(backends, dependencies):
    status = {}
    for backend in backends:
        if backend == "faiss":
            available = dependencies.get("faiss", False)
        elif backend == "hnsw":
            available = dependencies.get("hnswlib", False)
        elif backend == "sklearn":
            available = dependencies.get("sklearn", False)
        elif backend == "nested":
            available = True
        else:
            available = False
        status[backend] = {"available": available}
    if "nested" not in status:
        status["nested"] = {"available": True}
    return status


def normalize_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def _ollama_status():
    import os
    import urllib.request

    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip(
        "/"
    )
    model = os.environ.get("OLLAMA_MODEL", "llama3.1")
    reachable = False
    try:
        # Hit the Ollama OpenAI-compatible models endpoint
        req = urllib.request.Request(
            base_url.rstrip("/v1").rstrip("/") + "/api/tags",
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            reachable = resp.status == 200
    except Exception:
        pass
    return {
        "base_url": base_url,
        "model": model,
        "reachable": reachable,
    }


def _openai_status():
    import os

    return {
        "api_key_present": bool(os.environ.get("OPENAI_API_KEY")),
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o"),
    }
