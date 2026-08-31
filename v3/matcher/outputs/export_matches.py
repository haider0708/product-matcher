"""Stable JSON export of the matched products at the project root.

The pipeline already writes `matched_products.json` inside each timestamped run
directory, which is correct for provenance and awkward for consumption: the path moves
every run, and `latest/` is a copy whose origin is not recorded in the file itself.
This writes a fixed location, stamps which run produced it, and adds a flat
product->cluster index because most downstream uses are a lookup, not a tree walk.
"""

import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ..util import read_json, write_json

# How far a shop's typical price can sit from its cluster peers' before the difference is
# a unit error rather than a discount. Real price competition between Tunisian retailers
# lives within roughly 0.5x-2x; a shop sitting at 1/1000 of everyone else is not cheap,
# its scraper dropped a thousands separator.
SCALE_ANOMALY_FACTOR = 20.0
MIN_SHOP_OBSERVATIONS = 25


def _price_scale_anomalies(clusters):
    """Shops whose prices are systematically off by a scale factor.

    Uses the clusters as their own control: inside a cluster every member is the same
    product, so one shop reading 0.359 while its peers read 359 is measurable rather than
    a matter of opinion. Detecting it here (instead of from absolute price levels) avoids
    accusing shops that genuinely sell cheap accessories.
    """
    ratios = defaultdict(list)
    for cluster in clusters:
        priced = [
            (shop, member["price"])
            for shop, shop_members in cluster["members"].items()
            for member in shop_members
            if isinstance(member.get("price"), (int, float)) and member["price"] > 0
        ]
        if len(priced) < 3:
            continue  # need peers to compare against, not just one other reading
        for shop, price in priced:
            # Peers must exclude the shop's OTHER listings too, not just this row. Dropping
            # only the row itself let a shop that supplied most of a cluster grade itself:
            # three mis-scaled qsnet prices compared to each other scored a tidy 1.01, while
            # the one correctly-priced shop in the cluster took the 811x hit.
            peers = [p for other, p in priced if other != shop]
            if len(peers) < 2:
                continue
            # Median of the per-peer ratios rather than the ratio to a median price. When a
            # cluster's peers straddle a scale boundary, their median is a price no shop
            # charges (halfway between 309 and 309,000); a ratio to each real peer is not.
            ratios[shop].append(statistics.median([price / p for p in peers]))

    anomalies = {}
    for shop, observed in ratios.items():
        if len(observed) < MIN_SHOP_OBSERVATIONS:
            continue
        typical = statistics.median(observed)
        if typical and (typical <= 1 / SCALE_ANOMALY_FACTOR or typical >= SCALE_ANOMALY_FACTOR):
            scale = round(1 / typical) if typical < 1 else round(typical)
            anomalies[shop] = {
                "median_ratio_to_peers": round(typical, 6),
                "observations": len(observed),
                "reading": f"prices appear {'divided' if typical < 1 else 'multiplied'} "
                f"by about {scale:,}",
            }
    return anomalies


def _price_stats(members):
    """Min/max/spread across a cluster. A wide spread is the cheapest available tell
    that a cluster merged things that are not the same product -- or that one shop's
    price was mis-scraped. Either way the consumer wants to know before trusting it."""
    prices = [
        member["price"]
        for shop_members in members.values()
        for member in shop_members
        if isinstance(member.get("price"), (int, float)) and member["price"] > 0
    ]
    if len(prices) < 2:
        return {"min": prices[0] if prices else None, "max": prices[0] if prices else None, "spread": None}
    low, high = min(prices), max(prices)
    return {"min": low, "max": high, "spread": round(high / low, 2)}


def export_matches(cfg, out_dir=None):
    """Write matched_products.json, a flat index, and a manifest. Returns [(path, count)]."""
    latest = Path(cfg.output_root) / "latest"
    source = latest / "matched_products.json"
    if not source.exists():
        raise FileNotFoundError(f"{source} not found; run the pipeline first")

    destination = Path(out_dir) if out_dir else Path(cfg.project_root) / "exports"
    destination.mkdir(parents=True, exist_ok=True)

    clusters = read_json(source)
    summary = read_json(latest / "run_summary.json") if (latest / "run_summary.json").exists() else {}

    # Computed before the per-cluster stats so `price_spread` can say whether a wide
    # spread means a bad merge or just a shop with broken units.
    price_anomalies = _price_scale_anomalies(clusters)

    enriched = []
    flat = []
    for cluster in clusters:
        members = cluster.get("members") or {}
        prices = _price_stats(members)
        suspect = sorted(set(members) & set(price_anomalies))
        if suspect:
            prices["unreliable_shops"] = suspect
        enriched.append({**cluster, "price": prices})
        for shop, shop_members in members.items():
            for member in shop_members:
                flat.append(
                    {
                        "product_id": member["id"],
                        "shop": shop,
                        "title": member.get("title"),
                        "url": member.get("url"),
                        "brand": member.get("brand"),
                        "sku": member.get("sku"),
                        "price": member.get("price"),
                        "stock_status": member.get("stock_status"),
                        "cluster_id": cluster["cluster_id"],
                        "cluster_size": cluster.get("size"),
                        "cluster_shops": cluster.get("size") and len(members),
                        "canonical_title": cluster.get("canonical_title"),
                        "canonical_brand": cluster.get("canonical_brand"),
                        "min_confidence": cluster.get("min_confidence"),
                        "price_spread": prices["spread"],
                    }
                )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # Without this the file is anonymous: two exports look identical and neither says
        # which pipeline configuration produced it.
        "run_id": summary.get("run_id"),
        "run_finished_at": summary.get("finished_at"),
        "clusters": len(enriched),
        "matched_products": len(flat),
        "unmatched_products": summary.get("unmatched"),
        "review_queue": summary.get("review_queue"),
        # From the run, not the live config -- the config file moves on and would
        # otherwise label an old export with settings that never produced it. Runs from
        # before snapshotting existed say so rather than serialising a bare null, which
        # reads as "no configuration" instead of "not recorded".
        "config_snapshot": summary.get("config_snapshot")
        or "not recorded: this run predates config snapshotting, so the settings that "
        "produced it cannot be recovered from the artifacts",
        "adjudicated_by": summary.get("ai_models") or "claude-opus-5",
        # Named rather than silently rescaled. The factor is obvious for some shops and
        # ambiguous for others, and quietly multiplying a price by a guessed 1000 is a
        # worse failure than publishing one that is labelled untrustworthy.
        "price_scale_anomalies": price_anomalies,
        "note": (
            "A cluster is a set of products judged to be the SAME product across shops. "
            "price.spread is max/min within the cluster; a large spread means either a "
            "bad merge or a bad price, and is worth checking before use. Shops listed "
            "under price_scale_anomalies have prices off by a constant factor at the "
            "source -- their figures are wrong, the matches are not. Clusters containing "
            "one are marked with price.unreliable_shops."
        ),
    }

    paths = []
    for name, payload, count in (
        ("matched_products.json", enriched, len(enriched)),
        ("matched_products_flat.json", flat, len(flat)),
        ("export_manifest.json", manifest, 1),
    ):
        path = destination / name
        write_json(path, payload)
        paths.append((path, count))

    # JSONL alongside the array so the 74k-row flat file can be streamed rather than
    # loaded whole.
    jsonl = destination / "matched_products_flat.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for row in flat:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    paths.append((jsonl, len(flat)))
    return paths
