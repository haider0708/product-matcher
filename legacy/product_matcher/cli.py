import argparse
import json

from .embeddings import DEFAULT_EMBEDDING_MODEL
from .review_app import serve_review_app
from .runner import run_matcher
from .state import MatcherState


def main(argv=None):
    parser = argparse.ArgumentParser(prog="product-matcher", description="Local product matching platform.")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run deterministic product matching.")
    add_run_args(run_parser)

    review_parser = subparsers.add_parser("review", help="Open the manual review web app.")
    review_parser.add_argument("--root", default=".")
    review_parser.add_argument("--host", default="127.0.0.1")
    review_parser.add_argument("--port", type=int, default=8765)
    review_parser.add_argument("--no-open", action="store_true")

    dashboard_parser = subparsers.add_parser("dashboard", help="Print the dashboard file location.")
    dashboard_parser.add_argument("--root", default=".")

    benchmark_parser = subparsers.add_parser("benchmark-ai", help="Run Azure model benchmark.")
    add_run_args(benchmark_parser)
    benchmark_parser.set_defaults(benchmark_ai=True)

    export_parser = subparsers.add_parser("export", help="Export labels from SQLite.")
    export_parser.add_argument("--root", default=".")
    export_parser.add_argument("--state-db", default="matcher_state.sqlite")

    args = parser.parse_args(argv)
    if args.command in {None, "run", "benchmark-ai"}:
        summary = run_matcher_from_args(args)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "review":
        serve_review_app(args.root, args.host, args.port, open_browser=not args.no_open)
    elif args.command == "dashboard":
        print(f"{args.root.rstrip('/')}/run_quality_dashboard.html")
    elif args.command == "export":
        state = MatcherState(f"{args.root.rstrip('/')}/{args.state_db}")
        state.export_labels(args.root)
        print("Exported manual_labels.jsonl and manual_labels.csv")


def add_run_args(parser):
    parser.add_argument("--root", default=".")
    parser.add_argument("--use-ai", action="store_true")
    parser.add_argument("--use-openai", action="store_true")
    parser.add_argument("--ai-provider", default="azure", choices=["azure"])
    parser.add_argument("--ai-mode", default="adjudicate", choices=["review-assist", "adjudicate"])
    parser.add_argument("--ai-model-policy", default="fastest-passing", choices=["fastest-passing"])
    parser.add_argument("--benchmark-ai", action="store_true")
    parser.add_argument("--refresh-ai-cache", action="store_true")
    parser.add_argument("--build-embeddings", action="store_true")
    parser.add_argument("--use-embeddings", action="store_true")
    parser.add_argument("--download-embedding-model", action="store_true")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-cache", default=".matcher_cache/embeddings")
    parser.add_argument("--embedding-device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--embedding-top-k", type=int, default=3)
    parser.add_argument("--embedding-min-similarity", type=float, default=0.78)
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--full-refresh", action="store_true")
    parser.add_argument("--reset-cache", action="store_true")
    parser.add_argument("--max-ai-pairs", default=250)
    parser.add_argument("--auto-threshold", type=float, default=0.92)
    parser.add_argument("--review-threshold", type=float, default=0.75)
    parser.add_argument("--max-bucket-size", type=int, default=120)
    parser.add_argument("--max-candidate-pairs", type=int, default=750000)


def run_matcher_from_args(args):
    return run_matcher(
        args.root,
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
    )


if __name__ == "__main__":
    main()
