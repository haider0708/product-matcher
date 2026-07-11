import argparse
import json

from .embeddings import DEFAULT_EMBEDDING_MODEL
from .preflight import run_preflight
from .review_app import serve_review_app
from .runner import run_matcher
from .state import MatcherState


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="product-matcher", description="Local product matching platform."
    )
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run retail product matching.")
    add_run_args(run_parser)

    review_parser = subparsers.add_parser(
        "review", help="Open the manual review web app."
    )
    review_parser.add_argument("--root", default=".")
    review_parser.add_argument("--host", default="127.0.0.1")
    review_parser.add_argument("--port", type=int, default=8765)
    review_parser.add_argument("--no-open", action="store_true")

    dashboard_parser = subparsers.add_parser(
        "dashboard", help="Print the dashboard file location."
    )
    dashboard_parser.add_argument("--root", default=".")

    benchmark_parser = subparsers.add_parser(
        "benchmark-ai", help="Run Azure model benchmark."
    )
    add_run_args(benchmark_parser)
    benchmark_parser.set_defaults(benchmark_ai=True)

    export_parser = subparsers.add_parser(
        "export-labels", help="Export labels from SQLite."
    )
    export_parser.add_argument("--root", default=".")
    export_parser.add_argument("--state-db", default="matcher_state.sqlite")

    doctor_parser = subparsers.add_parser(
        "doctor", help="Check inputs, dependencies, and Azure readiness."
    )
    doctor_parser.add_argument(
        "--input-root", default="ALL DATA/merged_data_new/retail"
    )
    doctor_parser.add_argument("--use-ai", action="store_true")
    doctor_parser.add_argument("--use-embeddings", action="store_true")
    doctor_parser.add_argument("--ann-backends", default="faiss,hnsw,sklearn")
    doctor_parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    doctor_parser.add_argument(
        "--embedding-device", default="auto", choices=["auto", "cpu", "cuda"]
    )
    doctor_parser.add_argument(
        "--ai-provider",
        default="azure",
        choices=["azure", "openai", "ollama"],
        help="AI provider to check environment readiness for.",
    )

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return None
    if args.command in {"run", "benchmark-ai"}:
        summary = run_matcher_from_args(args)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "review":
        serve_review_app(args.root, args.host, args.port, open_browser=not args.no_open)
    elif args.command == "dashboard":
        print(f"{args.root.rstrip('/')}/run_quality_dashboard.html")
    elif args.command == "export-labels":
        state = MatcherState(f"{args.root.rstrip('/')}/{args.state_db}")
        state.export_labels(args.root)
        print("Exported manual_labels.jsonl and manual_labels.csv")
    elif args.command == "doctor":
        report = run_preflight(
            input_root=args.input_root,
            use_ai=args.use_ai,
            use_embeddings=args.use_embeddings,
            ann_backends=args.ann_backends,
            embedding_model=args.embedding_model,
            embedding_device=args.embedding_device,
            ai_provider=getattr(args, "ai_provider", "azure"),
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["ok"]:
            raise SystemExit(1)


def add_run_args(parser):
    parser.add_argument("--input-root", default="ALL DATA/merged_data_new/retail")
    parser.add_argument("--output-root", "--root", default=".")
    parser.add_argument("--use-ai", action="store_true")
    parser.add_argument("--use-openai", action="store_true")
    parser.add_argument(
        "--ai-provider",
        default="azure",
        choices=["azure", "openai", "ollama"],
        help="AI provider: azure (Azure OpenAI), openai (ChatGPT API key), ollama (local Ollama).",
    )
    # Ollama-specific options
    parser.add_argument(
        "--ollama-model",
        default=None,
        metavar="MODEL",
        help="Ollama model name (e.g. llama3.1, mistral, gemma3). Overrides OLLAMA_MODEL env var.",
    )
    parser.add_argument(
        "--ollama-url",
        default=None,
        metavar="URL",
        help="Ollama base URL (default: http://localhost:11434/v1). Overrides OLLAMA_BASE_URL env var.",
    )
    # ChatGPT / direct OpenAI-specific options
    parser.add_argument(
        "--openai-model",
        default=None,
        metavar="MODEL",
        help="OpenAI model name (e.g. gpt-4o, gpt-4-turbo). Overrides OPENAI_MODEL env var.",
    )
    parser.add_argument(
        "--openai-api-key",
        default=None,
        metavar="KEY",
        help="OpenAI API key. Overrides OPENAI_API_KEY env var. Never log or expose this value.",
    )
    parser.add_argument(
        "--ai-mode",
        default="maximum",
        choices=["review-assist", "adjudicate", "maximum"],
    )
    parser.add_argument(
        "--ai-model-policy", default="fastest-passing", choices=["fastest-passing"]
    )
    parser.add_argument("--benchmark-ai", action="store_true")
    parser.add_argument("--refresh-ai-cache", action="store_true")
    parser.add_argument("--build-embeddings", action="store_true")
    parser.add_argument("--use-embeddings", action="store_true")
    parser.add_argument("--download-embedding-model", action="store_true")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-cache", default=".matcher_cache/embeddings")
    parser.add_argument(
        "--embedding-device", default="auto", choices=["auto", "cpu", "cuda"]
    )
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--embedding-top-k", type=int, default=3)
    parser.add_argument("--embedding-min-similarity", type=float, default=0.78)
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--full-refresh", action="store_true")
    parser.add_argument("--reset-cache", action="store_true")
    parser.add_argument("--max-ai-pairs", default="all")
    parser.add_argument("--auto-threshold", type=float, default=0.92)
    parser.add_argument("--review-threshold", type=float, default=0.75)
    parser.add_argument("--max-bucket-size", type=int, default=120)
    parser.add_argument("--max-candidate-pairs", type=int, default=750000)
    parser.add_argument(
        "--recall-mode", default="balanced", choices=["balanced", "exhaustive"]
    )
    parser.add_argument("--retrievers", default=None)
    parser.add_argument("--ann-backends", default=None)
    parser.add_argument("--ai-concurrency", type=int, default=None)
    parser.add_argument("--ai-batch-size", type=int, default=1)
    parser.add_argument("--resume-run", action="store_true")
    parser.add_argument("--audit-clusters", action="store_true")
    parser.add_argument("--export-candidates", action="store_true")


def run_matcher_from_args(args):
    import os

    # Apply provider-specific env overrides from CLI flags before building the service.
    if getattr(args, "ollama_model", None):
        os.environ["OLLAMA_MODEL"] = args.ollama_model
    if getattr(args, "ollama_url", None):
        os.environ["OLLAMA_BASE_URL"] = args.ollama_url
    if getattr(args, "openai_model", None):
        os.environ["OPENAI_MODEL"] = args.openai_model
    if getattr(args, "openai_api_key", None):
        os.environ["OPENAI_API_KEY"] = args.openai_api_key
    return run_matcher(
        input_root=args.input_root,
        output_root=args.output_root,
        use_openai=getattr(args, "use_openai", False),
        use_ai=getattr(args, "use_ai", False) or getattr(args, "use_openai", False),
        ai_provider=args.ai_provider,
        ai_mode=args.ai_mode,
        ai_model_policy=args.ai_model_policy,
        benchmark_ai=getattr(args, "benchmark_ai", False),
        max_ai_pairs=args.max_ai_pairs,
        auto_threshold=args.auto_threshold,
        review_threshold=args.review_threshold,
        max_bucket_size=args.max_bucket_size,
        max_candidate_pairs=args.max_candidate_pairs,
        incremental=args.incremental,
        full_refresh=args.full_refresh,
        reset_cache=args.reset_cache,
        build_embeddings=args.build_embeddings,
        use_embeddings=args.use_embeddings,
        download_embedding_model_flag=args.download_embedding_model,
        embedding_model=args.embedding_model,
        embedding_cache=args.embedding_cache,
        embedding_device=args.embedding_device,
        embedding_batch_size=args.embedding_batch_size,
        embedding_top_k=args.embedding_top_k,
        embedding_min_similarity=args.embedding_min_similarity,
        refresh_ai_cache=args.refresh_ai_cache,
        recall_mode=args.recall_mode,
        retrievers=args.retrievers,
        ann_backends=args.ann_backends,
        ai_concurrency=args.ai_concurrency,
        ai_batch_size=args.ai_batch_size,
        resume_run=args.resume_run,
        audit_clusters=args.audit_clusters,
        export_candidates=args.export_candidates,
    )


if __name__ == "__main__":
    main()
