"""Human review web app v2: paginated SQLite-backed queue, cluster browser
with split action, and a stats panel. No more monolithic JSON payloads."""

from contextlib import asynccontextmanager
from itertools import combinations
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..state.db import LABEL_DECISIONS, StateDB
from ..util import pair_id, read_json

STATIC_DIR = Path(__file__).parent / "static"
MAX_SPLIT_EDGES = 300


class LabelRequest(BaseModel):
    pair_id: str
    left_id: str
    right_id: str
    decision: str
    reason: str = ""
    reviewer: str = "human"


def create_app(cfg):
    db = StateDB(cfg.state_db_path)

    @asynccontextmanager
    async def lifespan(_app):
        # `@app.on_event("shutdown")` is deprecated and slated for removal; the sqlite
        # handle has to be closed on the way out either way or WAL files linger.
        yield
        db.close()

    app = FastAPI(title="Matcher v3 Review", docs_url=None, redoc_url=None, lifespan=lifespan)
    clusters_cache = {"mtime": None, "clusters": None}

    def load_clusters():
        path = cfg.output_root / "latest" / "matched_products.json"
        if not path.exists():
            return []
        mtime = path.stat().st_mtime
        if clusters_cache["mtime"] != mtime:
            clusters_cache["clusters"] = read_json(path)
            clusters_cache["mtime"] = mtime
        return clusters_cache["clusters"]

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    # ------------------------------------------------ queue (paginated)

    @app.get("/api/queue")
    def queue(
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=500),
        shop: str = Query(None),
        reason: str = Query(None),
        band: str = Query(None, pattern="^(high|mid|low)$"),
        labeled: str = Query(None, pattern="^(yes|no)$"),
    ):
        labeled_flag = None if labeled is None else (labeled == "yes")
        items, total = db.query_review_queue(
            offset=offset,
            limit=limit,
            shop=shop or None,
            reason=reason or None,
            band=band,
            labeled=labeled_flag,
        )
        return {"items": items, "total": total, "offset": offset, "limit": limit}

    @app.get("/api/queue/facets")
    def queue_facets():
        stats = db.review_queue_stats()
        return {
            "reasons": stats["reasons"],
            "shops": stats["shops"],
            "total": stats["total"],
            "labeled": stats["labeled"],
        }

    @app.post("/api/label")
    def label(request: LabelRequest):
        if request.decision not in LABEL_DECISIONS:
            raise HTTPException(400, f"decision must be one of {sorted(LABEL_DECISIONS)}")
        db.save_label(
            request.pair_id,
            request.left_id,
            request.right_id,
            request.decision,
            request.reason,
            request.reviewer,
        )
        return {"ok": True}

    @app.delete("/api/label/{pair_id:path}")
    def unlabel(pair_id: str):
        """Undo. Labels override the pipeline on the next run, so a keyboard misfire
        is a durable data error unless it can be taken back."""
        return {"ok": True, "removed": db.delete_label(pair_id)}

    # ------------------------------------------------ ground truth

    @app.get("/api/groundtruth")
    def ground_truth(
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=500),
        stratum: str = Query(None),
        labeled: str = Query(None, pattern="^(yes|no)$"),
    ):
        items, total = db.query_ground_truth(
            offset=offset,
            limit=limit,
            stratum=stratum or None,
            labeled=None if labeled is None else (labeled == "yes"),
        )
        return {"items": items, "total": total, "offset": offset, "limit": limit}

    @app.get("/api/groundtruth/stats")
    def ground_truth_stats():
        return db.ground_truth_stats()

    # ------------------------------------------------ cluster browser

    @app.get("/api/clusters")
    def clusters(
        offset: int = Query(0, ge=0),
        limit: int = Query(30, ge=1, le=200),
        query: str = Query(None),
        min_size: int = Query(2, ge=2),
    ):
        all_clusters = load_clusters()
        needle = (query or "").strip().lower()
        filtered = []
        for cluster in all_clusters:
            if cluster.get("size", 0) < min_size:
                continue
            if needle:
                haystack = (
                    (cluster.get("canonical_title") or "")
                    + " "
                    + (cluster.get("canonical_brand") or "")
                    + " "
                    + cluster.get("cluster_id", "")
                ).lower()
                if needle not in haystack:
                    continue
            filtered.append(cluster)
        page = [
            {
                "cluster_id": c["cluster_id"],
                "canonical_title": c.get("canonical_title"),
                "canonical_brand": c.get("canonical_brand"),
                "size": c.get("size"),
                "shops": sorted(c.get("members", {}).keys()),
                "min_confidence": c.get("min_confidence"),
            }
            for c in filtered[offset : offset + limit]
        ]
        return {"items": page, "total": len(filtered), "offset": offset, "limit": limit}

    @app.get("/api/clusters/{cluster_id}")
    def cluster_detail(cluster_id: str):
        for cluster in load_clusters():
            if cluster.get("cluster_id") == cluster_id:
                return cluster
        raise HTTPException(404, "cluster not found")

    @app.post("/api/clusters/{cluster_id}/split")
    def split_cluster(cluster_id: str):
        """Mark a bad cluster: reject labels for every cross-shop member pair.

        The next pipeline run applies these labels in routing, dissolving the cluster.
        """
        target = None
        for cluster in load_clusters():
            if cluster.get("cluster_id") == cluster_id:
                target = cluster
                break
        if target is None:
            raise HTTPException(404, "cluster not found")

        members = [
            (shop, member["id"])
            for shop, shop_members in target.get("members", {}).items()
            for member in shop_members
        ]
        cross_shop = [
            (id_a, id_b)
            for (shop_a, id_a), (shop_b, id_b) in combinations(members, 2)
            if shop_a != shop_b
        ]
        created = 0
        for id_a, id_b in cross_shop[:MAX_SPLIT_EDGES]:
            left, right = sorted([id_a, id_b])
            db.save_label(
                pair_id(left, right),
                left,
                right,
                "reject",
                f"cluster split: {cluster_id}",
                "human:split",
            )
            created += 1
        # Truncation has to be reported, not just applied. Rejecting a SUBSET of a clique
        # does not dissolve it: the pairs left unlabelled are still accepted edges, and
        # union-find will merge the whole thing back together through them. The reviewer
        # was told "the next run dissolves this cluster" while the opposite happened, and
        # the cap bites precisely on the biggest clusters -- the ones most worth splitting.
        # 12 of the 18,261 clusters in the last run exceed it, the largest at 1,123 edges.
        truncated = len(cross_shop) > created
        return {
            "ok": True,
            "reject_labels_created": created,
            "cross_shop_pairs": len(cross_shop),
            "truncated": truncated,
            "dissolves": not truncated,
            "note": (
                f"only {created} of {len(cross_shop):,} cross-shop pairs were labelled "
                f"(cap {MAX_SPLIT_EDGES}); the cluster will NOT fully dissolve, because the "
                "unlabelled pairs remain accepted edges and will re-merge it"
            )
            if truncated
            else None,
        }

    # ------------------------------------------------ stats

    @app.get("/api/stats")
    def stats():
        queue_stats = db.review_queue_stats()
        summary_path = cfg.output_root / "latest" / "run_summary.json"
        run_summary = read_json(summary_path) if summary_path.exists() else {}
        return {"queue": queue_stats, "run": run_summary}

    @app.get("/api/summary")
    def summary():
        summary_path = cfg.output_root / "latest" / "run_summary.json"
        return read_json(summary_path) if summary_path.exists() else {}

    return app


def serve(cfg, host="127.0.0.1", port=8090):
    app = create_app(cfg)
    print(f"Review UI: http://{host}:{port}  (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=port, log_level="warning")
