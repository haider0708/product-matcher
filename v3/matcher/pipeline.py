"""Pipeline orchestrator: ingest -> normalize -> embed -> candidates -> rules -> AI ->
cluster -> recall sweeps -> export. Live Rich observability + JSONL logs + resume.

Every stage is wrapped in error handling so the pipeline NEVER crashes — if a
stage fails it logs the error, salvages whatever partial results it can, and
continues to the next stage. The output is always produced.
"""

import contextlib
import time
import traceback
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from . import artifacts
from .candidates.retrievers import blocking_pairs
from .candidates.union import CandidateSet
from .cluster.audit import recall_sweep, sanity_check_clusters
from .cluster.graph import build_clusters, cannot_link_from_trail
from .config import load_config
from .embed.ann import knn_pairs
from .embed.bm25 import bm25_pairs
from .embed.encoder import Encoder
from .ingest.cleaner import build_catalog
from .ingest.loader import discover_shops, stream_shop_rows
from .outputs.exporter import build_unmatched, export_run
from .prompt_views import review_pair_view
from .score.classifier import PairClassifier, pair_features, route_by_classifier
from .score.reranker import Reranker, route_by_reranker
from .score.router import route_pairs
from .state.db import StateDB
from .util import (
    dumps,
    format_duration,
    now_ms,
    sha256_text,
    write_json,
    write_jsonl,
)

PHASES = [
    "Ingest & clean",
    "Embeddings",
    "Candidates",
    "Rule scoring",
    "Adjudication",
    "Clustering & sweeps",
    "Export",
]


class PhaseTracker:
    """Tracks the 7 pipeline phases with live status for the terminal."""

    def __init__(self, console):
        self.console = console
        self.statuses: dict[int, str] = {}  # phase_index -> "pending"|"running"|"done"|"error"
        self.notes: dict[int, str] = {}
        self.errors: list[str] = []
        for i in range(len(PHASES)):
            self.statuses[i] = "pending"

    def start(self, phase_idx, note=""):
        self.statuses[phase_idx] = "running"
        self.notes[phase_idx] = note
        self._print()

    def done(self, phase_idx, note=""):
        self.statuses[phase_idx] = "done"
        if note:
            self.notes[phase_idx] = note
        self._print()

    def error(self, phase_idx, msg, note=""):
        self.statuses[phase_idx] = "error"
        self.errors.append(f"Phase {phase_idx + 1} ({PHASES[phase_idx]}): {msg}")
        if note:
            self.notes[phase_idx] = note
        self.console.print(f"  [red]ERROR[/red] {PHASES[phase_idx]}: {msg}")
        self.console.print("  [dim]continuing with partial results...[/dim]")

    def _print(self):
        table = Table(show_header=False, border_style="dim", pad_edge=False)
        table.add_column(style="bold", width=3)
        table.add_column(width=20)
        table.add_column()
        for i, name in enumerate(PHASES):
            status = self.statuses[i]
            icon = {
                "pending": "[dim]○[/dim]",
                "running": "[cyan]●[/cyan]",
                "done": "[green]✓[/green]",
                "error": "[red]✗[/red]",
            }[status]
            note = self.notes.get(i, "")
            table.add_row(icon, name, f"[dim]{note}[/dim]" if note else "")
        self.console.print(table)


class JsonlLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")

    def log(self, event, **fields):
        self._handle.write(dumps({"ts": now_ms(), "event": event, **fields}) + "\n")
        self._handle.flush()

    def close(self):
        self._handle.close()


def run_pipeline(
    config_path=None,
    shops=None,
    limit_per_shop=None,
    use_ai=True,
    fresh=False,
    budget_override=None,
    console=None,
):
    console = console or Console()
    started = time.time()
    cfg = load_config(config_path)
    budget = budget_override if budget_override is not None else cfg.budget_usd

    db = StateDB(cfg.state_db_path)
    run_id = db.create_run({"shops": shops, "limit": limit_per_shop, "use_ai": use_ai, "budget": budget})
    logger = JsonlLogger(cfg.logs_dir / f"{run_id}.jsonl")
    logger.log("run_start", run_id=run_id, shops=shops, limit=limit_per_shop, use_ai=use_ai)

    console.print(
        Panel.fit(
            f"[bold]Product Matcher v3[/bold]\nrun: [cyan]{run_id}[/cyan]  "
            f"budget: [green]${budget:.2f}[/green]  ai: {'on' if use_ai else 'off'}",
            border_style="cyan",
        )
    )

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=32),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )

    try:
        with progress:
            tracker = PhaseTracker(console)

            # ---------- Stage 1: ingest + clean + normalize ----------
            tracker.start(0)
            try:
                products, catalog_fp, quarantine_count, field_report, reliability = _stage_ingest(
                    cfg, shops, limit_per_shop, fresh, db, progress, logger
                )
                products_by_id = {p["id"]: p for p in products}
                product_ids = [p["id"] for p in products]
                shop_list = [p["shop"] for p in products]
                shop_names = sorted({p["shop"] for p in products})
                tracker.done(0, f"{len(products):,} products, {len(shop_names)} shops")
                console.print(
                    f"  [green]OK[/green] {len(products):,} products from {len(shop_names)} shops "
                    f"({quarantine_count:,} rows quarantined)"
                )
            except Exception as exc:
                tracker.error(0, str(exc))
                logger.log("stage_error", stage="ingest", error=str(exc), tb=traceback.format_exc())
                raise  # ingest failure is fatal — can't proceed without products

            # ---------- Stage 2: embeddings ----------
            tracker.start(1)
            matrix = None
            embed_stats = {"encoded": 0, "reused": 0, "model": "none", "device": "none"}
            try:
                matrix, embed_stats = _stage_embeddings(cfg, products, progress)
                tracker.done(1, f"{embed_stats['model']} on {embed_stats['device']}")
                console.print(
                    f"  [green]OK[/green] embeddings: {embed_stats['encoded']:,} encoded, "
                    f"{embed_stats['reused']:,} from cache "
                    f"([cyan]{embed_stats['model']}[/cyan] on [cyan]{embed_stats['device']}[/cyan])"
                )
            except Exception as exc:
                tracker.error(1, str(exc))
                logger.log("stage_error", stage="embeddings", error=str(exc), tb=traceback.format_exc())
                import numpy as np

                matrix = np.zeros((len(products), 1), dtype=np.float32)
                embed_stats = {"encoded": 0, "reused": 0, "model": "none", "device": "none"}
                console.print("  [yellow]embeddings unavailable — kNN candidates will be skipped[/yellow]")

            # ---------- Stage 3: hybrid candidates ----------
            tracker.start(2)
            try:
                candidates = _stage_candidates(
                    cfg,
                    products,
                    product_ids,
                    shop_list,
                    matrix,
                    progress,
                    catalog_fp,
                    db,
                    fresh,
                    embed_stats,
                )
                cand_summary = candidates.summary()
                logger.log("candidates", **cand_summary)
                tracker.done(2, f"{cand_summary['total_pairs']:,} pairs")
                console.print(
                    f"  [green]OK[/green] {cand_summary['total_pairs']:,} candidate pairs "
                    f"({cand_summary['multi_source_pairs']:,} multi-source, no cap applied)"
                )
            except Exception as exc:
                tracker.error(2, str(exc))
                logger.log("stage_error", stage="candidates", error=str(exc), tb=traceback.format_exc())
                candidates = CandidateSet()
                cand_summary = candidates.summary()
                console.print("  [yellow]candidate generation failed — no pairs to score[/yellow]")

            # ---------- Stage 4: rule scoring + routing ----------
            tracker.start(3)
            try:
                labels = db.load_labels()
                task = progress.add_task("[bold]Rules[/bold] scoring pairs", total=len(candidates))
                routing = route_pairs(
                    candidates.pairs,
                    products_by_id,
                    labels,
                    cfg.scoring,
                    progress=lambda done, total: progress.update(task, completed=done),
                )
                progress.update(task, completed=len(candidates))
                logger.log(
                    "routing",
                    accepted=len(routing["accepted"]),
                    rejected=routing["rejected_count"],
                    ai_queue=len(routing["ai_queue"]),
                    labels_applied=routing["labels_applied"],
                )
                tracker.done(3, f"{len(routing['accepted']):,} matched, {len(routing['ai_queue']):,} for AI")
                console.print(
                    f"  [green]OK[/green] rules: {len(routing['accepted']):,} auto-matched, "
                    f"{routing['rejected_count']:,} rejected, {len(routing['ai_queue']):,} for AI, "
                    f"{routing['labels_applied']:,} human labels applied"
                )
            except Exception as exc:
                tracker.error(3, str(exc))
                logger.log("stage_error", stage="rules", error=str(exc), tb=traceback.format_exc())
                routing = {
                    "accepted": [],
                    "family": [],
                    "related": [],
                    "ai_queue": [],
                    "scored_pairs": set(),
                    "rejected_count": 0,
                    "hard_rejects": [],
                    "labels_applied": 0,
                    "bootstrap_samples": [],
                }
                labels = {}

            accepted_edges = list(routing["accepted"])
            family_edges = list(routing["family"])
            related_edges = list(routing["related"])
            hard_rejects = list(routing.get("hard_rejects") or [])
            review_pairs: dict[str, dict] = {}
            judged_pairs = routing["scored_pairs"] | {
                (min(e["left_id"], e["right_id"]), max(e["left_id"], e["right_id"]))
                for e in accepted_edges + family_edges + related_edges
            }

            # ---------- Stage 5: adjudication cascade (reranker -> classifier -> LLM) ----------
            tracker.start(4)
            adjudicator = None
            try:
                ai_stats = {}
                if use_ai and cfg.ai.enabled and cfg.ai.api_key:
                    from .ai.adjudicator import Adjudicator

                    adjudicator = Adjudicator(cfg.ai, db, budget, run_id=run_id)
                    if adjudicator.discovered_models:
                        console.print(
                            f"  discovered {len(adjudicator.discovered_models)} models on the API key; "
                            f"router uses {len(adjudicator.router.models)} of them"
                        )
                    else:
                        # Not a failure for every provider: the Anthropic/Foundry
                        # endpoint has no model list at all, so [] is its normal answer.
                        console.print(
                            f"  no model list from the {cfg.ai.provider} endpoint; "
                            f"router uses the {len(adjudicator.router.models)} configured lanes"
                        )
                elif use_ai:
                    console.print(
                        f"  [yellow]no {cfg.ai.api_key_env} — LLM tier skipped; "
                        f"leftovers go to review[/yellow]"
                    )

                reranker = Reranker(
                    cfg.reranker.model,
                    batch_size=cfg.reranker.batch_size,
                    state_db=db,
                    model_path=cfg.reranker.resolved_model_path,
                )
                # Recorded unconditionally: the gold set and the `rules_accept` audit
                # stratum both read these rows, whether or not the classifier is enabled.
                _record_bootstrap_pairs(
                    cfg, db, routing["bootstrap_samples"], products_by_id, reranker, progress
                )
                classifier = _prepare_classifier(cfg, db, console, logger)
                cascade = AdjudicationCascade(
                    cfg,
                    db,
                    products_by_id,
                    adjudicator,
                    reranker,
                    classifier,
                    accepted_edges,
                    family_edges,
                    related_edges,
                    review_pairs,
                    progress,
                    console,
                    logger,
                )
                cascade.run(routing["ai_queue"], label="main queue")
                if adjudicator:
                    ai_stats = adjudicator.snapshot()
                tracker.done(4, f"{len(accepted_edges):,} total matched")
            except Exception as exc:
                tracker.error(4, str(exc))
                logger.log("stage_error", stage="adjudication", error=str(exc), tb=traceback.format_exc())
                ai_stats = {}
                if adjudicator:
                    with contextlib.suppress(Exception):
                        adjudicator.close()
                    adjudicator = None

            # ---------- Stage 6: clustering + recall sweeps ----------
            tracker.start(5)
            try:
                sweep_stats = {"sweeps": 0, "pairs_added": 0}
                # Accepting A-B and B-C merges A with C even when A-C was explicitly
                # rejected. Feed the rejections in so those merges are refused instead.
                cannot_link = _cannot_link_set(
                    cascade if "cascade" in dir() else None,
                    labels,
                    hard_rejects,
                    accepted_edges,
                )
                clusters, matched_ids = _cluster(
                    products_by_id, accepted_edges, cannot_link=cannot_link
                )
                refused_merges = build_clusters.last_refused
                audit_threshold = cfg.audit.neighbor_similarity_threshold
                max_sweeps = cfg.audit.max_sweeps
                for sweep_number in range(1, max_sweeps + 1):
                    new_pairs = recall_sweep(
                        product_ids,
                        shop_list,
                        matrix,
                        matched_ids,
                        judged_pairs,
                        top_k=cfg.audit.neighbor_top_k,
                        min_similarity=audit_threshold,
                    )
                    if not new_pairs:
                        break
                    sweep_stats["sweeps"] = sweep_number
                    sweep_stats["pairs_added"] += len(new_pairs)
                    console.print(
                        f"  recall sweep {sweep_number}: injecting {len(new_pairs):,} unjudged strong pairs"
                    )
                    logger.log("recall_sweep", sweep=sweep_number, pairs=len(new_pairs))

                    sweep_candidates = {
                        (left, right): {"sources": {"recall_sweep"}, "emb_sim": sim, "bm25": None}
                        for left, right, sim in new_pairs
                    }
                    sweep_routing = route_pairs(sweep_candidates, products_by_id, labels, cfg.scoring)
                    accepted_edges.extend(sweep_routing["accepted"])
                    hard_rejects.extend(sweep_routing.get("hard_rejects") or [])
                    family_edges.extend(sweep_routing["family"])
                    related_edges.extend(sweep_routing["related"])
                    judged_pairs |= set(sweep_candidates.keys())

                    try:
                        cascade.run(sweep_routing["ai_queue"], label=f"sweep {sweep_number}")
                        if adjudicator:
                            ai_stats = adjudicator.snapshot()
                    except Exception as sweep_exc:
                        logger.log("sweep_cascade_error", sweep=sweep_number, error=str(sweep_exc))
                    # Recomputed: the sweep just judged more pairs, so it produced new
                    # rejections that the next clustering pass has to honour too.
                    cannot_link = _cannot_link_set(
                        cascade if "cascade" in dir() else None,
                        labels,
                        hard_rejects,
                        accepted_edges,
                    )
                    clusters, matched_ids = _cluster(
                        products_by_id, accepted_edges, cannot_link=cannot_link
                    )
                    refused_merges = build_clusters.last_refused

                suspicious = sanity_check_clusters(clusters, products_by_id, cannot_link)
                # Family clusters deliberately get no constraints: "different product" is
                # exactly what a family groups together, so the same-product rejections
                # would dissolve every family they touch.
                family_clusters, _ = _cluster(products_by_id, family_edges, id_prefix="f")
                cluster_stats = {
                    "cannot_link_pairs": len(cannot_link),
                    "refused_merges": refused_merges,
                }
                tracker.done(5, f"{len(clusters):,} clusters, {sweep_stats['sweeps']} sweeps")
                console.print(
                    f"  [green]OK[/green] {len(clusters):,} clusters covering {len(matched_ids):,} products; "
                    f"{len(suspicious)} flagged suspicious; sweeps added {sweep_stats['pairs_added']:,} pairs"
                )
                if refused_merges:
                    console.print(
                        f"  [yellow]{refused_merges:,}[/yellow] merges refused: they would have put an "
                        f"explicitly rejected pair in one cluster ({len(cannot_link):,} cannot-link pairs)"
                    )
                logger.log(
                    "cluster_constraints",
                    cannot_link_pairs=len(cannot_link),
                    refused_merges=refused_merges,
                )
            except Exception as exc:
                tracker.error(5, str(exc))
                logger.log("stage_error", stage="clustering", error=str(exc), tb=traceback.format_exc())
                suspicious = []
                family_clusters = []
                clusters = []
                matched_ids = set()
                cluster_stats = {"cannot_link_pairs": 0, "refused_merges": 0}

            # ---------- Stage 7: review queue + unmatched + export ----------
            tracker.start(6)
            audit_threshold = cfg.audit.neighbor_similarity_threshold
            try:
                review_queue, review_dropped = _build_review_queue(
                    review_pairs, products_by_id, max_items=cfg.scoring.max_review_queue
                )
                logger.log(
                    "review_queue",
                    eligible=len(review_pairs),
                    exported=len(review_queue),
                    dropped=review_dropped,
                    cap=cfg.scoring.max_review_queue,
                )
                if review_dropped:
                    console.print(
                        f"  [yellow]![/yellow] review queue capped at {cfg.scoring.max_review_queue:,}: "
                        f"{review_dropped:,} of {len(review_pairs):,} eligible pairs not exported"
                    )
                _, displaced = db.replace_review_queue(run_id, review_queue)
                if displaced:
                    logger.log("review_queue_displaced", displaced=displaced)
                    console.print(
                        f"  [yellow]![/yellow] replaced {displaced:,} review rows from a previous run "
                        "(human labels are kept separately and survive)"
                    )
                neighbor_evidence = _neighbor_evidence(
                    products,
                    product_ids,
                    shop_list,
                    matrix,
                    matched_ids,
                    judged_pairs,
                    review_ids={p["pair_id"] for p in review_queue},
                    review_product_ids={
                        pid for p in review_queue for pid in (p["left"]["id"], p["right"]["id"])
                    },
                    threshold=audit_threshold,
                    accepted_pairs={
                        tuple(sorted([edge["left_id"], edge["right_id"]]))
                        for edge in accepted_edges
                    },
                )
                unmatched = build_unmatched(products, matched_ids, neighbor_evidence)

                from .evaluation import evaluate

                product_cluster = {
                    member["id"]: cluster["cluster_id"]
                    for cluster in clusters
                    for members in cluster["members"].values()
                    for member in members
                }
                eval_metrics = evaluate(cfg, db, product_cluster=product_cluster)
                if eval_metrics:
                    logger.log("eval_metrics", metrics=eval_metrics)

                consumption = db.consumption_by_model(run_id)
                duration = format_duration(time.time() - started)
                summary = {
                    "run_id": run_id,
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "duration": duration,
                    "shops": len(shop_names),
                    "shop_names": shop_names,
                    "products": len(products),
                    "quarantined_rows": quarantine_count,
                    "candidate_pairs": cand_summary["total_pairs"],
                    "per_retriever_hits": cand_summary["per_retriever_hits"],
                    "clusters": len(clusters),
                    "matched_products": len(matched_ids)
                    if isinstance(matched_ids, set)
                    else len(matched_ids),
                    "families": len(family_clusters),
                    "related_links": len(related_edges),
                    "review_queue": len(review_queue),
                    "unmatched": len(unmatched),
                    "labels_applied": routing["labels_applied"],
                    "embedding_model": embed_stats["model"],
                    "embedding_device": embed_stats["device"],
                    "recall_sweeps": sweep_stats["sweeps"],
                    "sweep_pairs_added": sweep_stats["pairs_added"],
                    # Merges refused because they would have united an explicitly rejected
                    # pair. A large number here is the constraint working, not a failure --
                    # before it existed those merges all went through silently.
                    "cannot_link_pairs": cluster_stats["cannot_link_pairs"],
                    "refused_merges": cluster_stats["refused_merges"],
                    "reranker_model": cfg.reranker.model,
                    "reranker_accepted": cascade.stats["reranker_accepted"] if "cascade" in dir() else 0,
                    "reranker_rejected": cascade.stats["reranker_rejected"] if "cascade" in dir() else 0,
                    "classifier_trained": bool(classifier and classifier.is_trained)
                    if "classifier" in dir()
                    else False,
                    "classifier_meta": classifier.meta() if "classifier" in dir() and classifier else {},
                    "classifier_accepted": cascade.stats["classifier_accepted"] if "cascade" in dir() else 0,
                    "classifier_rejected": cascade.stats["classifier_rejected"] if "cascade" in dir() else 0,
                    "llm_queue_final": cascade.stats["llm_pairs"] if "cascade" in dir() else 0,
                    "eval_metrics": eval_metrics,
                    "ai_judged": ai_stats.get("judged", 0),
                    "ai_cache_hits": ai_stats.get("cache_hits", 0),
                    "ai_failed_pairs": ai_stats.get("failed_pairs", 0),
                    "ai_requests": ai_stats.get("requests", 0),
                    "ai_input_tokens": ai_stats.get("input_tokens", 0),
                    "ai_output_tokens": ai_stats.get("output_tokens", 0),
                    # This run's spend. It used to be the lifetime ledger total, which made
                    # every run look like it had spent everything its predecessors did
                    # ($3,204.79 reported for a run that cost $704.01) and drove the budget
                    # guard toward firing for no reason. See ModelRouter.__init__.
                    "spend_usd": round(ai_stats.get("router", {}).get("spent_usd", 0.0), 4),
                    "lifetime_spend_usd": round(ai_stats.get("router", {}).get("lifetime_usd", 0.0), 4),
                    "budget_usd": budget,
                    # The thresholds that decided this run's output. Without them an
                    # artifact cannot be interpreted later: the config file moves on, and
                    # nothing in the run directory recorded which gate produced these
                    # clusters. Every number above is meaningless without these.
                    "config_snapshot": {
                        "reranker_accept_threshold": cfg.reranker.accept_threshold,
                        "reranker_reject_threshold": cfg.reranker.reject_threshold,
                        "classifier_enabled": cfg.classifier.enabled,
                        "auto_match_threshold": cfg.scoring.auto_match_threshold,
                        "auto_reject_threshold": cfg.scoring.auto_reject_threshold,
                        "max_review_queue": cfg.scoring.max_review_queue,
                        "exact_promotion_confidence": cfg.ai.exact_promotion_confidence,
                        "family_confidence": cfg.ai.family_confidence,
                        "knn_top_k": cfg.embedding.knn_top_k,
                        "knn_min_similarity": cfg.embedding.knn_min_similarity,
                        "audit_neighbor_top_k": cfg.audit.neighbor_top_k,
                        "audit_neighbor_similarity_threshold": cfg.audit.neighbor_similarity_threshold,
                    },
                    "budget_exhausted": ai_stats.get("budget_exhausted", False),
                    "stage_errors": tracker.errors,
                    "sku_reliability": reliability,
                    "field_report": field_report,
                }

                run_dir = export_run(
                    cfg.output_root,
                    run_id,
                    summary,
                    clusters,
                    family_clusters,
                    _related_views(related_edges, products_by_id),
                    unmatched,
                    review_queue,
                    consumption,
                    quarantine_count,
                    suspicious,
                    products=products,
                    pair_score_rows=cascade.trail_rows() if "cascade" in dir() else [],
                )
                tracker.done(6, f"output: {run_dir.name}")
            except Exception as exc:
                tracker.error(6, str(exc))
                logger.log("stage_error", stage="export", error=str(exc), tb=traceback.format_exc())
                summary = {"run_id": run_id, "error": str(exc), "stage_errors": tracker.errors}
                consumption = []
                run_dir = cfg.output_root / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                write_json(run_dir / "run_summary.json", summary)

        db.finish_run(run_id, "completed", summary)
        logger.log("run_complete", **{k: v for k, v in summary.items() if not isinstance(v, dict)})
        _print_final(console, summary, consumption, run_dir)
        if adjudicator:
            adjudicator.close()
        return summary

    except Exception as exc:
        db.finish_run(run_id, "failed", {"error": str(exc)})
        logger.log("run_failed", error=str(exc))
        raise
    finally:
        logger.close()
        db.close()


# ---------------------------------------------------------------- stages


def _stage_ingest(cfg, shops, limit_per_shop, fresh, db, progress, logger):
    shop_paths = discover_shops(cfg.input_root)
    if shops:
        wanted = {s.lower() for s in shops}
        shop_paths = {name: path for name, path in shop_paths.items() if name.lower() in wanted}
    if not shop_paths:
        raise SystemExit(f"No shop files found under {cfg.input_root}")

    # INGEST_VERSION stands in for the extraction/filtering CODE, which file sizes and
    # mtimes cannot describe. Without it, fixing a bug in the cleaner is a silent no-op on
    # any machine that has already ingested these files: the run reloads the cached
    # catalog, the fix appears to do nothing, and the products it was meant to recover
    # stay missing. Bump it whenever canonicalization or the non-product filter changes.
    # v2: the non-product filter no longer substring-matches "404"/"forbidden"/"erreur",
    # which had been deleting 1,397 real products before any other stage could see them.
    fingerprint = sha256_text(
        "|".join(
            f"{name}:{path.stat().st_size}:{int(path.stat().st_mtime)}"
            for name, path in sorted(shop_paths.items())
        )
        + f"|limit={limit_per_shop}|ingest=v2"
    )
    cache_file = cfg.cache_dir / f"catalog_{fingerprint[:16]}.parquet"
    checkpoint = db.get_checkpoint(fingerprint, "ingest")

    if (
        not fresh
        and checkpoint
        and Path(checkpoint["artifact"] or "").exists()
        and str(checkpoint["artifact"]).endswith(".parquet")
    ):
        task = progress.add_task("[bold]Ingest[/bold] loading cached catalog", total=1)
        products = artifacts.read_products(checkpoint["artifact"])
        extra = _load_ingest_meta(cfg, fingerprint)
        progress.update(task, completed=1)
        return (
            products,
            fingerprint,
            extra.get("quarantined", 0),
            extra.get("field_report", {}),
            extra.get("reliability", {}),
        )

    task = progress.add_task("[bold]Ingest[/bold] reading shops", total=len(shop_paths))

    def rows_iter():
        for name, path in sorted(shop_paths.items()):
            rows = stream_shop_rows(path)
            if limit_per_shop:
                rows = _limited(rows, limit_per_shop)
            yield name, rows

    quarantine_total = 0

    def on_shop(shop, product_count, quarantine_count):
        nonlocal quarantine_total
        quarantine_total += quarantine_count
        progress.update(task, advance=1, description=f"[bold]Ingest[/bold] {shop}")
        logger.log("shop_ingested", shop=shop, products=product_count, quarantined=quarantine_count)

    products, quarantine, field_report, reliability = build_catalog(
        rows_iter(), min_title_chars=cfg.ingest.min_title_chars, progress=on_shop
    )
    progress.update(task, completed=len(shop_paths), description="[bold]Ingest[/bold] done")

    artifacts.write_products(cache_file, products)
    quarantine_file = cfg.cache_dir / f"quarantine_{fingerprint[:16]}.jsonl.gz"
    write_jsonl(quarantine_file, quarantine)
    _save_ingest_meta(
        cfg,
        fingerprint,
        {
            "quarantined": len(quarantine),
            "field_report": field_report,
            "reliability": reliability,
        },
    )
    db.set_checkpoint(fingerprint, "ingest", fingerprint, str(cache_file))
    return products, fingerprint, len(quarantine), field_report, reliability


def _load_ingest_meta(cfg, fingerprint):
    from .util import read_json

    path = cfg.cache_dir / f"ingest_meta_{fingerprint[:16]}.json"
    if path.exists():
        return read_json(path)
    return {}


def _save_ingest_meta(cfg, fingerprint, meta):
    write_json(cfg.cache_dir / f"ingest_meta_{fingerprint[:16]}.json", meta)


def _limited(iterator, limit):
    for index, row in enumerate(iterator):
        if index >= limit:
            break
        yield row


def _stage_embeddings(cfg, products, progress):
    encoder = Encoder(
        cfg.embedding.model,
        cfg.embedding.fallback_model,
        device=cfg.embedding.device,
        batch_size=cfg.embedding.batch_size,
        cache_dir=cfg.cache_dir / "vectors",
    )
    task = progress.add_task("[bold]Embed[/bold] encoding products", total=len(products))
    matrix, stats = encoder.encode_products(
        products, progress=lambda done, total: progress.update(task, completed=min(done, total), total=total)
    )
    progress.update(task, completed=len(products), total=len(products))
    encoder.release()
    return matrix, stats


def _stage_candidates(
    cfg,
    products,
    product_ids,
    shop_list,
    matrix,
    progress,
    catalog_fingerprint,
    db,
    fresh,
    embed_stats=None,
):
    # Candidate generation is the most expensive stage (~25 min at 166K products);
    # cache it keyed by catalog fingerprint + retrieval configuration.
    # The trailing version tag stands in for the retrieval CODE, which the config values
    # cannot describe. Bump it whenever retriever behaviour changes or a resumed run will
    # silently load candidates built by the old algorithm and the change will look like it
    # did nothing. v3: exact kNN instead of approximate HNSW, and search DEPTH_MULTIPLIER
    # deep so same-shop near-duplicates stop crowding out cross-shop neighbors.
    #
    # Keyed on the model that ACTUALLY produced the vectors, not the one configured. The
    # encoder silently falls back to a weaker multilingual model when the primary will not
    # load, and the embeddings stage falls back again to an all-zero matrix when it raises
    # outright. Both produce a legitimate-looking pair set with the kNN arm empty or
    # meaningless -- and the old key, built from `cfg.embedding.model`, could not tell that
    # apart from a healthy run. The checkpoint written afterwards was then reused by every
    # later run, including ones where the model loaded perfectly, so a single transient GPU
    # or download failure permanently capped recall with no visible symptom.
    embed_stats = embed_stats or {}
    embedding_model = embed_stats.get("model") or cfg.embedding.model
    retrieval_key = sha256_text(
        f"{catalog_fingerprint}|{embedding_model}|{cfg.embedding.knn_top_k}|"
        f"{cfg.embedding.knn_min_similarity}|{cfg.bm25.top_k}|v3"
    )
    cache_file = cfg.cache_dir / f"candidates_{retrieval_key[:16]}.parquet"
    checkpoint = db.get_checkpoint(retrieval_key, "candidates")
    if not fresh and checkpoint and Path(checkpoint["artifact"] or "").exists():
        task = progress.add_task("[bold]Candidates[/bold] loading cached pairs", total=1)
        pairs, stats = artifacts.read_candidates(checkpoint["artifact"])
        candidates = CandidateSet()
        candidates.pairs = pairs
        candidates.stats.update(stats)
        progress.update(task, completed=1)
        return candidates

    candidates = CandidateSet()

    task = progress.add_task("[bold]Candidates[/bold] blocking retrievers", total=1)
    blocking, stats = blocking_pairs(
        products, progress=lambda done, total: progress.update(task, completed=done / max(total, 1))
    )
    candidates.add_blocking(blocking, stats)
    progress.update(task, completed=1)

    task = progress.add_task("[bold]Candidates[/bold] global embedding kNN", total=1)
    knn = knn_pairs(
        product_ids,
        shop_list,
        matrix,
        top_k=cfg.embedding.knn_top_k,
        min_similarity=cfg.embedding.knn_min_similarity,
        progress=lambda done, total: progress.update(task, completed=done / max(total, 1)),
    )
    candidates.add_embedding(knn)
    # Recall of the whole pipeline is bounded here: nothing downstream can match a pair
    # that was never retrieved. If many products hit the depth limit, top_k is too small
    # for how much same-shop duplication the catalogs carry, and matches are being lost
    # before any scoring happens.
    candidates.stats["knn_search_depth"] = getattr(knn_pairs, "last_search_k", None)
    candidates.stats["knn_depth_starved_products"] = getattr(knn_pairs, "last_starved", 0)
    progress.update(task, completed=1)

    task = progress.add_task("[bold]Candidates[/bold] BM25 lexical", total=len(products))
    token_lists = [p.get("title_tokens") or [] for p in products]
    lexical = bm25_pairs(
        product_ids,
        shop_list,
        token_lists,
        top_k=cfg.bm25.top_k,
        progress=lambda done, total: progress.update(task, completed=done),
    )
    candidates.add_bm25(lexical)
    progress.update(task, completed=len(products))

    # A pair set built without a working embedding arm is not a cheaper version of the real
    # one, it is a different and much worse one -- kNN contributes most of the cross-shop
    # recall. Write the artifact (the run still needs it) but never the checkpoint, so the
    # next run rebuilds instead of inheriting a silently crippled candidate set.
    artifacts.write_candidates(cache_file, candidates.pairs, dict(candidates.stats))
    if embedding_model == "none":
        candidates.stats["embeddings_degraded"] = True
    else:
        db.set_checkpoint(retrieval_key, "candidates", retrieval_key, str(cache_file))
    return candidates


BOOTSTRAP_RERANK_CAP = 0  # bootstrap features train without reranker; cascade scores the AI queue


def _record_bootstrap_pairs(cfg, db, bootstrap_samples, products_by_id, reranker, progress):
    """Persist barcode / trusted-SKU / hard-conflict pairs into `training_pairs`.

    Deliberately OUTSIDE the classifier gate. These rows are not just classifier fuel --
    they are the ONLY record that a rules fast path ever fired, because barcode and SKU
    accepts short-circuit in `score_pair` before the cascade runs and so never reach
    `pair_scores`. Two things read them:

      * `evaluation.build_golden_set` treats barcode/sku/hard_conflict as gold labels;
      * `groundtruth.build_sample` draws its whole `rules_accept` stratum from them.

    While this lived under `if not cfg.classifier.enabled: return None` -- and the
    classifier is disabled by default, since it cannot train from bootstrap labels alone --
    a fresh run wrote none of them. The gold set then held nothing but human labels (zero
    of those exist yet), so every layer scored against an empty tier, and the rules fast
    paths, which produce the highest-trust edges in the graph, could not be audited at all.
    The current DB only has these rows as a leftover from a run made while the classifier
    was still switched on.
    """
    if not bootstrap_samples:
        return
    positives = [s for s in bootstrap_samples if s["label"] == 1][:8000]
    negatives = [s for s in bootstrap_samples if s["label"] == 0][:8000]
    subset = positives + negatives
    pairs = [s["pair"] for s in subset]
    # Score only a stratified sample through the GPU reranker; the rest keep
    # reranker_score=None (LightGBM handles missing values).
    rerank_targets = pairs[:BOOTSTRAP_RERANK_CAP]
    scores = {}
    if rerank_targets:
        task = progress.add_task("[bold]Bootstrap[/bold] scoring sample", total=len(rerank_targets))
        scores = reranker.score_pairs(
            rerank_targets,
            products_by_id,
            progress=lambda done, total: progress.update(task, completed=done, total=total),
        )
        progress.update(task, completed=len(rerank_targets))
    rows = []
    for sample in subset:
        pair = sample["pair"]
        pair["reranker_score"] = scores.get(pair["pair_id"])
        features = pair_features(pair, products_by_id[pair["left_id"]], products_by_id[pair["right_id"]])
        rows.append(
            (
                pair["pair_id"],
                pair["left_id"],
                pair["right_id"],
                features,
                sample["label"],
                sample["source"],
            )
        )
    db.add_training_pairs(rows)


def _prepare_classifier(cfg, db, console, logger):
    """(Re)train the LightGBM middle tier if warranted. Bootstrap rows are recorded separately."""
    if not cfg.classifier.enabled:
        return None
    classifier = PairClassifier(Path(cfg.state_db_path).parent / "models", cfg.classifier)

    total = db.count_training_pairs()
    new_since_train = total - int(classifier.meta().get("trained_on", 0))
    if classifier.should_retrain(total, new_since_train):
        features, labels, _ = db.load_training_pairs()
        metrics = classifier.train(features, labels)
        if metrics.get("trained"):
            console.print(
                f"  [green]OK[/green] classifier trained on {metrics['trained_on']:,} pairs "
                f"(val AUC [cyan]{metrics['val_auc']}[/cyan])"
            )
            logger.log("classifier_trained", **metrics)
        else:
            console.print(f"  [yellow]classifier not trained: {metrics.get('reason')}[/yellow]")
    elif classifier.is_trained:
        meta = classifier.meta()
        console.print(
            f"  classifier loaded ({meta.get('trained_on', 0):,} training pairs, "
            f"val AUC {meta.get('val_auc', '?')})"
        )
    else:
        console.print(
            f"  [yellow]classifier untrained ({total:,}/{cfg.classifier.min_training_pairs} training pairs)[/yellow]"
        )
    return classifier


class AdjudicationCascade:
    """Reranker -> classifier -> LLM -> review, with a full per-pair audit trail."""

    def __init__(
        self,
        cfg,
        db,
        products_by_id,
        adjudicator,
        reranker,
        classifier,
        accepted_edges,
        family_edges,
        related_edges,
        review_pairs,
        progress,
        console,
        logger,
    ):
        self.cfg = cfg
        self.db = db
        self.products_by_id = products_by_id
        self.adjudicator = adjudicator
        self.reranker = reranker
        self.classifier = classifier
        self.accepted_edges = accepted_edges
        self.family_edges = family_edges
        self.related_edges = related_edges
        self.review_pairs = review_pairs
        self.progress = progress
        self.console = console
        self.logger = logger
        self.trail = {}
        self.stats = {
            "reranker_accepted": 0,
            "reranker_rejected": 0,
            "classifier_accepted": 0,
            "classifier_rejected": 0,
            "llm_pairs": 0,
        }

    def run(self, queue, label="queue"):
        if not queue:
            return
        for pair in queue:
            self._trail_init(pair)

        # --- layer 1: GPU cross-encoder reranker ---
        self.console.print(f"  reranking {len(queue):,} pairs ({label})...")
        task = self.progress.add_task(f"[bold]Rerank[/bold] {label}", total=len(queue))
        scores = self.reranker.score_pairs(
            queue,
            self.products_by_id,
            progress=lambda done, total: self.progress.update(task, completed=done, total=total),
        )
        self.progress.update(task, completed=len(queue))
        accepted, rejected, remaining = route_by_reranker(
            queue, scores, self.cfg.reranker.accept_threshold, self.cfg.reranker.reject_threshold
        )
        for pair in accepted:
            self.accepted_edges.append(_pair_edge(pair, pair["reranker_score"], "reranker"))
            self._trail_set(pair, final_route="reranker_accept")
        for pair in rejected:
            self._trail_set(pair, final_route="reranker_reject")
        self.stats["reranker_accepted"] += len(accepted)
        self.stats["reranker_rejected"] += len(rejected)
        self.logger.log(
            "reranker",
            label=label,
            queue=len(queue),
            accepted=len(accepted),
            rejected=len(rejected),
            remaining=len(remaining),
        )
        self.console.print(
            f"  [green]OK[/green] reranker ({label}): {len(accepted):,} matched, "
            f"{len(rejected):,} rejected, {len(remaining):,} still ambiguous"
        )

        # --- layer 2: LightGBM classifier ---
        if self.classifier and self.classifier.is_trained and remaining:
            probabilities = self.classifier.predict(remaining, self.products_by_id)
            accepted, rejected, remaining = route_by_classifier(
                remaining,
                probabilities,
                self.cfg.classifier.accept_threshold,
                self.cfg.classifier.reject_threshold,
            )
            for pair in accepted:
                self.accepted_edges.append(_pair_edge(pair, pair["classifier_prob"], "classifier"))
                self._trail_set(pair, final_route="classifier_accept")
            for pair in rejected:
                self._trail_set(pair, final_route="classifier_reject")
            self.stats["classifier_accepted"] += len(accepted)
            self.stats["classifier_rejected"] += len(rejected)
            self.logger.log(
                "classifier",
                label=label,
                accepted=len(accepted),
                rejected=len(rejected),
                remaining=len(remaining),
            )
            self.console.print(
                f"  [green]OK[/green] classifier ({label}): {len(accepted):,} matched, "
                f"{len(rejected):,} rejected, {len(remaining):,} for LLM"
            )

        # --- layer 3: LLM tier (or review fallback) ---
        self.stats["llm_pairs"] += len(remaining)
        if self.adjudicator and remaining:
            self._run_llm(remaining, label)
        elif remaining:
            reason = "ai_unavailable" if self.cfg.ai.enabled else "ai_disabled"
            _queue_all_for_review(remaining, self.review_pairs, reason)
            for pair in remaining:
                self._trail_set(pair, final_route="review")

    def trail_rows(self):
        return list(self.trail.values())

    def _run_llm(self, queue, label):
        _run_ai_stage(
            self.adjudicator,
            queue,
            self.products_by_id,
            self.cfg,
            self.accepted_edges,
            self.family_edges,
            self.related_edges,
            self.review_pairs,
            self.progress,
            self.console,
            self.logger,
            label=f"LLM {label}",
            trail_hook=self._trail_llm,
        )
        self._collect_llm_training(queue)

    def _collect_llm_training(self, queue):
        """High-confidence LLM verdicts become classifier training data for future runs."""
        rows = []
        for pair in queue:
            judgement = pair.get("ai_judgement")
            if not judgement or judgement.get("confidence", 0) < 0.9:
                continue
            relationship = judgement.get("relationship")
            if relationship == "exact_match":
                label, source = 1, "llm_exact"
            elif relationship == "reject":
                label, source = 0, "llm_reject"
            else:
                continue
            features = pair_features(
                pair, self.products_by_id[pair["left_id"]], self.products_by_id[pair["right_id"]]
            )
            rows.append((pair["pair_id"], pair["left_id"], pair["right_id"], features, label, source))
        if rows:
            self.db.add_training_pairs(rows)
            self.logger.log("llm_training_pairs", added=len(rows))

    def _trail_init(self, pair):
        self.trail[pair["pair_id"]] = {
            "left_id": pair["left_id"],
            "right_id": pair["right_id"],
            "rule_confidence": pair.get("rule_confidence"),
            "rule_conflicts": list(pair.get("rule_conflicts") or []),
            "reranker_score": None,
            "classifier_prob": None,
            "ai_relationship": None,
            "ai_confidence": None,
            "ai_model": None,
            "final_route": "review",
        }

    def _trail_set(self, pair, final_route=None):
        row = self.trail[pair["pair_id"]]
        row["reranker_score"] = pair.get("reranker_score")
        row["classifier_prob"] = pair.get("classifier_prob")
        if final_route:
            row["final_route"] = final_route

    def _trail_llm(self, pair, judgement, route):
        row = self.trail[pair["pair_id"]]
        row["reranker_score"] = pair.get("reranker_score")
        row["classifier_prob"] = pair.get("classifier_prob")
        if judgement:
            row["ai_relationship"] = judgement.get("relationship")
            row["ai_confidence"] = judgement.get("confidence")
            row["ai_model"] = judgement.get("model")
        row["final_route"] = f"llm_{route}" if route != "review" else "review"


def _pair_edge(pair, confidence, method):
    return {
        "left_id": pair["left_id"],
        "right_id": pair["right_id"],
        "confidence": round(float(confidence), 4),
        "method": method,
        "conflicts": list(pair.get("rule_conflicts") or []),
        "sources": pair.get("sources", []),
    }


def _run_ai_stage(
    adjudicator,
    ai_queue,
    products_by_id,
    cfg,
    accepted_edges,
    family_edges,
    related_edges,
    review_pairs,
    progress,
    console,
    logger,
    label="AI adjudication",
    trail_hook=None,
):
    if not ai_queue:
        return
    task = progress.add_task(f"[bold]{label}[/bold]", total=len(ai_queue))

    def on_progress(done, total, snapshot):
        router = snapshot.get("router", {})
        cooldowns = sum(1 for m in router.get("models", []) if m["status"].startswith("cooldown"))
        progress.update(
            task,
            completed=done,
            description=(
                f"[bold]{label}[/bold] "
                f"[dim]req {snapshot.get('requests', 0):,} | cache {snapshot.get('cache_hits', 0):,} | "
                f"tok {snapshot.get('input_tokens', 0):,}/{snapshot.get('output_tokens', 0):,} | "
                f"${router.get('spent_usd', 0):.3f}/${router.get('budget_usd', 0):.0f}"
                + (f" | {cooldowns} cooling" if cooldowns else "")
                + "[/dim]"
            ),
        )

    results = adjudicator.judge_queue(ai_queue, products_by_id, progress=on_progress)
    progress.update(task, completed=len(ai_queue))
    logger.log(
        "ai_stage",
        label=label,
        queue=len(ai_queue),
        judged=len(results),
        **{k: v for k, v in adjudicator.snapshot().items() if k not in ("router", "judged")},
    )

    promoted = rejected = to_review = 0
    for pair in ai_queue:
        judgement = results.get(pair["pair_id"])
        if judgement:
            pair["ai_judgement"] = judgement
        route = _apply_judgement(
            pair, judgement, cfg, accepted_edges, family_edges, related_edges, review_pairs
        )
        if trail_hook:
            trail_hook(pair, judgement, route)
        if route == "accepted":
            promoted += 1
        elif route == "rejected":
            rejected += 1
        elif route == "review":
            to_review += 1
    console.print(
        f"  [green]OK[/green] {label}: {promoted:,} matches confirmed, {rejected:,} rejected, "
        f"{to_review:,} to human review"
    )
    snapshot = adjudicator.snapshot()
    if snapshot.get("budget_exhausted"):
        console.print("  [red]Budget exhausted — remaining pairs routed to review.[/red]")
    if snapshot.get("halted_reason"):
        console.print(
            f"  [red]LLM tier halted: {snapshot['halted_reason']} — "
            "remaining pairs routed to review.[/red]"
        )


def _apply_judgement(pair, judgement, cfg, accepted_edges, family_edges, related_edges, review_pairs):
    from .score.rules import HARD_CONFLICTS

    if judgement is None:
        review_pairs[pair["pair_id"]] = {**pair, "review_reason": "ai_failed"}
        return "review"

    relationship = judgement["relationship"]
    confidence = judgement["confidence"]
    edge = {
        "left_id": pair["left_id"],
        "right_id": pair["right_id"],
        "confidence": round(confidence, 4),
        "method": f"ai:{judgement.get('model', '?')}",
        "conflicts": judgement.get("conflicts", []),
        "sources": pair.get("sources", []),
        "reason": judgement.get("reason", ""),
    }
    rule_conflicts = set(pair.get("rule_conflicts") or [])

    if (
        relationship == "exact_match"
        and confidence >= cfg.ai.exact_promotion_confidence
        and not (rule_conflicts & HARD_CONFLICTS)
    ):
        accepted_edges.append(edge)
        return "accepted"
    if relationship == "same_family" and confidence >= cfg.ai.family_confidence:
        family_edges.append(edge)
        return "family"
    if relationship == "related" and confidence >= cfg.ai.family_confidence:
        related_edges.append(edge)
        return "related"
    if relationship == "reject" and confidence >= 0.75:
        return "rejected"

    review_pairs[pair["pair_id"]] = {
        **pair,
        "review_reason": "ai_uncertain" if relationship != "needs_human" else "ai_needs_human",
        "ai_judgement": judgement,
    }
    return "review"


def _queue_all_for_review(ai_queue, review_pairs, reason):
    for pair in ai_queue:
        review_pairs[pair["pair_id"]] = {**pair, "review_reason": reason}


def _cluster(products_by_id, accepted_edges, id_prefix="c", cannot_link=None):
    clusters = build_clusters(
        products_by_id, accepted_edges, id_prefix=id_prefix, cannot_link=cannot_link
    )
    matched_ids = {
        member["id"] for cluster in clusters for members in cluster["members"].values() for member in members
    }
    return clusters, matched_ids


def _cannot_link_set(cascade, labels, hard_rejects=(), edges=()):
    """Pairs that must never end up in one cluster.

    Three sources, all of which the pipeline already computed and then threw away at
    clustering time: the scoring trail's rejection routes (including LLM verdicts already
    paid for), hard rule conflicts from the router, and human `reject` labels. Human
    labels are included even when this run never re-scored the pair, because a reviewer's
    rejection outlives the run that prompted it.

    Deliberately excluded: pairs rejected only for falling under the confidence floor.
    That is an abstention, not a finding, and it covers most of the corpus.
    """
    trail = cascade.trail_rows() if cascade is not None else []
    pairs = cannot_link_from_trail(trail)
    # `same_family` and `related` sit alongside `reject` because all three are a reviewer
    # saying "not the same product". Pressing F on a pair and then finding it merged
    # anyway, transitively, is the same defect as pressing R and finding it merged.
    pairs |= {
        tuple(sorted([label["left_id"], label["right_id"]]))
        for label in (labels or {}).values()
        if label.get("decision") in ("reject", "same_family", "related")
        and label.get("left_id")
        and label.get("right_id")
    }

    # Rule hard conflicts are the cheapest tier and by far the most numerous (~2.2M on the
    # 58-shop catalog, against ~134k from the cascade), so they get two guards the other
    # sources do not need.
    #
    # First: a constraint is only meaningful between two products that clustering can
    # actually see. Restricting to endpoints of accepted edges drops the overwhelming
    # majority -- most rejected pairs involve a product nothing matched -- which keeps the
    # constraint index proportional to the graph rather than to the candidate set.
    clustered = {pid for edge in edges for pid in (edge["left_id"], edge["right_id"])}
    # Second: a hard conflict is a heuristic, and the cascade is not. Where a reranker or
    # an LLM looked at the same pair and accepted it, the expensive verdict wins -- letting
    # a stray brand_conflict veto a paid-for match would trade one silent error for another.
    accepted_by_cascade = {
        tuple(sorted([row["left_id"], row["right_id"]]))
        for row in trail
        if str(row.get("final_route", "")).endswith(("_accept", "_accepted"))
    }
    for left, right in hard_rejects:
        if left in clustered and right in clustered:
            pair = (left, right) if left <= right else (right, left)
            if pair not in accepted_by_cascade:
                pairs.add(pair)
    return pairs


def _build_review_queue(review_pairs, products_by_id, max_items=50000):
    """Build the human review queue. Returns (queue, dropped) -- see the cap below."""
    queue = []
    for pair_key, pair in review_pairs.items():
        left = products_by_id.get(pair["left_id"])
        right = products_by_id.get(pair["right_id"])
        if left is None or right is None:
            continue
        queue.append(review_pair_view(pair_key, pair, left, right))
    queue.sort(key=lambda p: -(p.get("rule_confidence") or 0))
    # The cap is a UI limit, not a judgement about the pairs past it. Sorting by
    # rule_confidence descending means the truncated tail is the LEAST rule-supported end
    # of the queue, which is where the genuinely ambiguous pairs live -- so a silent cut
    # here reads downstream as "50,000 pairs need review" when the real number is larger.
    # The 2026-08-30 run dropped 41,992 of 91,992 this way without a word in any artifact.
    dropped = max(0, len(queue) - max_items)
    return queue[:max_items], dropped


def _neighbor_evidence(
    products,
    product_ids,
    shop_list,
    matrix,
    matched_ids,
    judged_pairs,
    review_ids,
    review_product_ids,
    threshold,
    accepted_pairs=frozenset(),
):
    """Best cross-shop neighbor for each unmatched product, with a human-readable reason.

    `accepted_pairs` exists because "unmatched" gained a second meaning when clustering
    started refusing merges. A product can now be unmatched *despite* an accepted edge, if
    joining its neighbour's component would have put a rejected pair inside one cluster.
    Without this the reason chain reported those as `best_neighbor_judged_not_a_match`,
    naming the very product the cascade had judged an exact match.
    """
    from .embed.ann import topk_for_queries

    evidence: dict[tuple[str, str], dict] = {}
    if matrix.size == 0:
        return evidence
    id_to_index = {pid: i for i, pid in enumerate(product_ids)}
    unmatched = [p for p in products if p["id"] not in matched_ids]
    if not unmatched:
        return evidence

    indices = [id_to_index[p["id"]] for p in unmatched]
    k = min(8, len(product_ids))
    scores, top_indices = topk_for_queries(matrix, indices, k)
    for row, product in enumerate(unmatched):
        best = None
        for score, j in zip(scores[row], top_indices[row]):
            j = int(j)
            if product_ids[j] == product["id"] or shop_list[j] == product["shop"]:
                continue
            best = (product_ids[j], float(score))
            break
        if best is not None:
            neighbor_id, similarity = best
            pair_key = tuple(sorted([product["id"], neighbor_id]))
            # Checked before the review and threshold branches: an accepted-but-refused
            # edge is the most specific thing known about this product, and saying so is
            # the only way the refusal shows up per-product anywhere.
            if pair_key in accepted_pairs:
                reason = "match_refused_to_avoid_merging_a_rejected_pair"
            elif product["id"] in review_product_ids:
                reason = "awaiting_human_review"
            elif similarity < threshold:
                reason = "no_cross_shop_neighbor_above_threshold"
            elif pair_key in judged_pairs:
                reason = "best_neighbor_judged_not_a_match"
            else:
                reason = "below_audit_threshold"
            evidence[product["id"]] = {
                "reason": reason,
                "neighbor": {
                    "id": neighbor_id,
                    "similarity": round(similarity, 4),
                },
            }
    return evidence


def _related_views(related_edges, products_by_id):
    views = []
    for edge in related_edges:
        left = products_by_id.get(edge["left_id"])
        right = products_by_id.get(edge["right_id"])
        if left is None or right is None:
            continue
        views.append(
            {
                **edge,
                "left": {"shop": left["shop"], "title": left["title"], "url": left.get("url")},
                "right": {"shop": right["shop"], "title": right["title"], "url": right.get("url")},
            }
        )
    return views


def _print_final(console, summary, consumption, run_dir):
    table = Table(title="Run Summary", show_header=False, border_style="dim")
    table.add_column(style="bold")
    table.add_column(justify="right")
    for key, label in [
        ("products", "Products"),
        ("candidate_pairs", "Candidate pairs"),
        ("clusters", "Exact clusters"),
        ("matched_products", "Matched products"),
        ("families", "Family clusters"),
        ("related_links", "Related links"),
        ("review_queue", "Review queue"),
        ("unmatched", "Unmatched"),
        ("recall_sweeps", "Recall sweeps"),
        ("ai_requests", "AI requests"),
        ("ai_cache_hits", "AI cache hits"),
        ("duration", "Duration"),
    ]:
        table.add_row(
            label, f"{summary.get(key, 0):,}" if isinstance(summary.get(key), int) else str(summary.get(key))
        )
    table.add_row("Paid spend", f"${summary.get('spend_usd', 0):.4f} / ${summary.get('budget_usd', 0):.2f}")
    console.print(table)

    if consumption:
        model_table = Table(title="Model Consumption", border_style="dim")
        for column in ("Model", "Tier", "Requests", "Tokens in", "Tokens out", "Cost"):
            model_table.add_column(column, justify="right" if column != "Model" else "left")
        for row in consumption:
            model_table.add_row(
                row["model"],
                row["tier"],
                f"{row['requests']:,}",
                f"{row['input_tokens']:,}",
                f"{row['output_tokens']:,}",
                f"${row['cost_usd']:.4f}",
            )
        console.print(model_table)

    console.print(f"\nOutputs: [cyan]{run_dir}[/cyan]")
    console.print(f"Report:  [cyan]{run_dir / 'run_report.html'}[/cyan]")
    if summary.get("review_queue"):
        console.print(
            f"Review:  [yellow]{summary['review_queue']:,} pairs waiting[/yellow] — run [bold]matcher review[/bold]"
        )
