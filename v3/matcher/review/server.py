"""Human review web app v2: paginated SQLite-backed queue, cluster browser
with split action, and a stats panel. No more monolithic JSON payloads."""

from contextlib import asynccontextmanager
from itertools import combinations
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..state.db import LABEL_DECISIONS, StateDB
from ..util import pair_id, read_json
from .identity import NAME_COOKIE, Identity, normalise_name

STATIC_DIR = Path(__file__).parent / "static"
MAX_SPLIT_EDGES = 300

# 428 Precondition Required: "set a name first, then retry". Distinct from 401/403 so
# the frontend can tell "you have not introduced yourself" apart from "that is not
# yours", and so a name cookie that expires mid-session reopens the dialog instead of
# looking like a random failure.
NAME_REQUIRED = 428
NAME_REQUIRED_DETAIL = "Enter your name before reviewing — it is recorded on every decision."


class LabelRequest(BaseModel):
    pair_id: str
    left_id: str
    right_id: str
    decision: str
    reason: str = ""


class NameRequest(BaseModel):
    reviewer: str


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

    @app.middleware("http")
    async def attach_identity(request: Request, call_next):
        """Give every browser a stable id on its first request.

        There is no sign-in, but the queue is handed out in reserved batches and a
        batch has to belong to somebody. Without this, every visitor is the same
        anonymous reviewer, is handed the same pairs, and the whole team labels the
        same rows -- which is the failure this is here to prevent.
        """
        identity = Identity.of(request)
        request.state.identity = identity
        return identity.attach(await call_next(request))

    def require_name(request):
        """Every endpoint that creates or attributes work goes through here.

        Gating this in the browser alone would not hold: the dialog is dismissable from
        devtools, the endpoints answer curl, and a name cookie that expires quietly
        turns a named reviewer back into `reviewer-4f2a1c` mid-session. The point of the
        name is that a decision can be traced to a person, which only works if there is
        no path to a label without one.
        """
        identity = request.state.identity
        if not identity.named:
            raise HTTPException(NAME_REQUIRED, NAME_REQUIRED_DETAIL)
        return identity

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    # ------------------------------------------------ identity

    @app.get("/api/me")
    def me(request: Request):
        identity = request.state.identity
        return {
            "reviewer": identity.name,
            "reviewer_id": identity.session_id,
            "named": normalise_name(request.cookies.get(NAME_COOKIE)) is not None,
        }

    @app.post("/api/me")
    def set_name(body: NameRequest, request: Request, response: Response):
        """Record a display name, and claim anything this browser already decided.

        Open on purpose -- this is the one endpoint an unnamed browser must reach, or
        there is no way through the gate.
        """
        name = normalise_name(body.reviewer)
        if not name:
            raise HTTPException(400, "2-32 characters: letters, digits, spaces, . _ - or '")
        response.set_cookie(NAME_COOKIE, name, max_age=180 * 24 * 3600, samesite="lax")
        # Work done before the name was given is not orphaned: the session id has been
        # the identity all along, so the decisions are simply relabelled with it.
        claimed = db.rename_reviewer(request.state.identity.session_id, name)
        return {"ok": True, "reviewer": name, "claimed": claimed}

    # ------------------------------------------------ queue (paginated)

    @app.get("/api/queue")
    def queue(
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=500),
        shop: str = Query(None),
        reason: str = Query(None),
        band: str = Query(None, pattern="^(high|mid|low)$"),
        labeled: str = Query(None, pattern="^(yes|no)$"),
        request: Request = None,
    ):
        labeled_flag = None if labeled is None else (labeled == "yes")
        items, total = db.query_review_queue(
            offset=offset,
            limit=limit,
            shop=shop or None,
            reason=reason or None,
            band=band,
            labeled=labeled_flag,
            viewer_id=request.state.identity.session_id if request else None,
        )
        return {"items": items, "total": total, "offset": offset, "limit": limit}

    @app.get("/api/queue/next")
    def queue_next(request: Request):
        """A slice of the queue reserved for this reviewer alone.

        Focus mode reads from here rather than `/api/queue?offset=0`, which serves
        every reviewer the identical head of the same list: two browsers open side by
        side get the same card, and whoever clicks second overwrites the first.
        """
        identity = require_name(request)
        items = db.lease_review_batch(
            identity.session_id,
            identity.name,
            limit=cfg.review.lease_size,
            ttl_minutes=cfg.review.lease_minutes,
        )
        counts = db.review_queue_counts()
        return {
            "items": items,
            "reviewer": identity.name,
            "remaining": counts["total"] - counts["labeled"],
            "total": counts["total"],
            "labeled": counts["labeled"],
        }

    @app.post("/api/queue/release/{pair_id:path}")
    def queue_release(pair_id: str, request: Request):
        """Hand a pair back unlabelled so somebody else can take it."""
        db.release_lease(pair_id, request.state.identity.session_id)
        return {"ok": True}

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
    def label(body: LabelRequest, request: Request):
        identity = require_name(request)
        if body.decision not in LABEL_DECISIONS:
            raise HTTPException(400, f"decision must be one of {sorted(LABEL_DECISIONS)}")
        if body.decision == "skip":
            # Skip means "not me", not "nobody, ever". Recording it as a label made it
            # a verdict: the pair left everyone's queue permanently, counted towards
            # the reviewed total, and carried a `skip` decision into the next run.
            db.skip_pair(body.pair_id, identity.session_id)
            return {"ok": True, "reviewer": identity.name, "skipped": True}
        # One atomic write. Reading the existing owner and then inserting would be a
        # check-then-act race: two reviewers landing on the same pair both see it
        # unlabelled, both write, and the slower click silently replaces the faster
        # one -- the disagreement vanishes and the loser is told "ok".
        saved, owner = db.record_decision(
            body.pair_id,
            body.left_id,
            body.right_id,
            body.decision,
            body.reason,
            identity.name,
            identity.session_id,
        )
        if not saved:
            raise HTTPException(409, f"Already decided by {owner} — your label was not saved")
        return {"ok": True, "reviewer": identity.name}

    @app.delete("/api/label/{pair_id:path}")
    def unlabel(pair_id: str, request: Request):
        """Undo. Labels override the pipeline on the next run, so a keyboard misfire
        is a durable data error unless it can be taken back.

        Scoped to your own decisions: an undo that reached across reviewers would be a
        way to quietly delete someone else's afternoon.
        """
        identity = require_name(request)
        owner, owner_id = db.label_owner(pair_id)
        if owner is None:
            # A skip is not a label, so undoing one has to clear its own record --
            # otherwise the pair stays gone from this reviewer's queue after a refresh.
            return {"ok": True, "removed": db.unskip_pair(pair_id, identity.session_id)}
        if owner_id and owner_id != identity.session_id:
            raise HTTPException(403, f"That decision belongs to {owner}")
        return {"ok": True, "removed": db.delete_label(pair_id, identity.session_id)}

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
    def split_cluster(cluster_id: str, request: Request):
        """Mark a bad cluster: reject labels for every cross-shop member pair.

        The next pipeline run applies these labels in routing, dissolving the cluster.
        """
        identity = require_name(request)
        reviewer, reviewer_id = identity.name, identity.session_id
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
        rows = []
        for id_a, id_b in cross_shop[:MAX_SPLIT_EDGES]:
            left, right = sorted([id_a, id_b])
            rows.append(
                (pair_id(left, right), left, right, "reject", f"cluster split: {cluster_id}")
            )
        # One click writes up to MAX_SPLIT_EDGES labels for pairs the splitter never
        # looked at. An unconditional write there would overwrite other reviewers'
        # considered verdicts and re-credit them to the splitter.
        created, blocked = db.save_labels_unless_owned(rows, f"{reviewer}:split", reviewer_id)
        # Truncation has to be reported, not just applied. Rejecting a SUBSET of a clique
        # does not dissolve it: the pairs left unlabelled are still accepted edges, and
        # union-find will merge the whole thing back together through them. The reviewer
        # was told "the next run dissolves this cluster" while the opposite happened, and
        # the cap bites precisely on the biggest clusters -- the ones most worth splitting.
        # 12 of the 18,261 clusters in the last run exceed it, the largest at 1,123 edges.
        truncated = len(cross_shop) > len(rows)
        # A pair held by another reviewer is left as they decided it, which means it is
        # still an accepted edge -- exactly like a truncated one, it will re-merge the
        # cluster. Both have to count against `dissolves` or the reviewer is told the
        # split worked when it did not.
        dissolves = not truncated and not blocked
        return {
            "ok": True,
            "reject_labels_created": created,
            "cross_shop_pairs": len(cross_shop),
            "blocked_by_other_reviewers": blocked,
            "truncated": truncated,
            "dissolves": dissolves,
            "note": (
                f"only {created} of {len(cross_shop):,} cross-shop pairs were labelled "
                f"(cap {MAX_SPLIT_EDGES}); the cluster will NOT fully dissolve, because the "
                "unlabelled pairs remain accepted edges and will re-merge it"
            )
            if truncated
            else (
                f"{len(blocked)} of these pairs were already decided by another reviewer "
                "and were left alone; the cluster will NOT fully dissolve, because those "
                "pairs remain accepted edges and will re-merge it"
            )
            if blocked
            else None,
        }

    # ------------------------------------------------ stats

    @app.get("/api/stats")
    def stats():
        queue_stats = db.review_queue_stats()
        summary_path = cfg.output_root / "latest" / "run_summary.json"
        run_summary = read_json(summary_path) if summary_path.exists() else {}
        return {
            "queue": queue_stats,
            "run": run_summary,
            "reviewers": db.reviewer_leaderboard(),
            "active": db.lease_stats(),
        }

    @app.get("/api/summary")
    def summary():
        summary_path = cfg.output_root / "latest" / "run_summary.json"
        return read_json(summary_path) if summary_path.exists() else {}

    return app


def serve(cfg, host="127.0.0.1", port=8090):
    app = create_app(cfg)
    print(f"Review UI: http://{host}:{port}  (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=port, log_level="warning")

