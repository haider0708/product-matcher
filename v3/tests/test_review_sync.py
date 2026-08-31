"""The queue goes out to a review host, the decisions come back.

What these guard is the return trip. Reviewer decisions are the only data in this
project a machine cannot regenerate, so the merge must never overwrite one, never
drop one, and never silently pick a winner when two people disagree.
"""

import sqlite3

import pytest

from matcher.review.sync import (
    PIPELINE_ONLY_TABLES,
    export_review_db,
    import_labels,
)
from matcher.state.db import StateDB


def seed(path, *, labels=(), queue=2, cache=5):
    db = StateDB(path)
    db.replace_review_queue(
        "run_x",
        [
            {
                "pair_id": f"p{i}||q{i}",
                "left": {"id": f"p{i}", "shop": "a", "title": f"item {i}"},
                "right": {"id": f"q{i}", "shop": "b", "title": f"item {i}"},
                "rule_confidence": 0.5,
                "review_reason": "uncertain",
            }
            for i in range(queue)
        ],
    )
    if cache:
        db.ai_cache_set_many(
            [(f"key{i}", f"p{i}||q{i}", "opus", "v1", {"verdict": "match"}) for i in range(cache)]
        )
    for pair, decision, reviewer in labels:
        left, _, right = pair.partition("||")
        db.save_label(pair, left, right, decision, "", reviewer, f"sess-{reviewer}")
    db.close()


def label_rows(path):
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    rows = {r["pair_id"]: dict(r) for r in conn.execute("SELECT * FROM labels")}
    conn.close()
    return rows


class TestExport:
    def test_the_queue_survives_and_the_ai_cache_does_not(self, tmp_path):
        source = tmp_path / "state.sqlite"
        seed(source, queue=3, cache=7)

        report = export_review_db(source, tmp_path / "out" / "review.sqlite")

        assert report["kept"]["review_queue"] == 3
        assert dict(report["dropped"])["ai_cache"] == 7
        conn = sqlite3.connect(str(report["path"]))
        present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        assert "review_queue" in present
        assert present.isdisjoint(PIPELINE_ONLY_TABLES)

    def test_the_export_is_smaller_than_the_source(self, tmp_path):
        source = tmp_path / "state.sqlite"
        seed(source, queue=5, cache=400)

        report = export_review_db(source, tmp_path / "review.sqlite")

        assert report["bytes"] < report["source_bytes"]

    def test_the_source_database_is_left_untouched(self, tmp_path):
        source = tmp_path / "state.sqlite"
        seed(source, queue=2, cache=9)
        before = source.read_bytes()

        export_review_db(source, tmp_path / "review.sqlite")

        assert source.read_bytes() == before

    def test_the_exported_db_is_a_working_review_database(self, tmp_path):
        """It has to open as a StateDB on the review host, leases and all."""
        source = tmp_path / "state.sqlite"
        seed(source, queue=4)

        report = export_review_db(source, tmp_path / "review.sqlite")

        db = StateDB(report["path"])
        batch = db.lease_review_batch("sess-a", "Amine", limit=10)
        db.close()
        assert len(batch) == 4

    def test_leases_from_the_old_host_do_not_travel(self, tmp_path):
        """A carried-over reservation hides that pair on the new host until it expires."""
        source = tmp_path / "state.sqlite"
        seed(source, queue=3)
        db = StateDB(source)
        db.lease_review_batch("sess-old", "Old Host", limit=3)
        db.close()

        report = export_review_db(source, tmp_path / "review.sqlite")

        fresh = StateDB(report["path"])
        assert len(fresh.lease_review_batch("sess-new", "New", limit=10)) == 3
        fresh.close()


class TestImport:
    def test_decisions_made_on_the_review_host_arrive(self, tmp_path):
        local = tmp_path / "state.sqlite"
        seed(local, queue=2)
        remote = tmp_path / "review.sqlite"
        seed(remote, queue=2, cache=0, labels=[("p0||q0", "exact_match", "Amine")])

        report = import_labels(local, remote)

        assert report["imported"] == 1
        assert label_rows(local)["p0||q0"]["decision"] == "exact_match"

    def test_the_reviewer_is_carried_across_not_flattened(self, tmp_path):
        local = tmp_path / "state.sqlite"
        seed(local, queue=1)
        remote = tmp_path / "review.sqlite"
        seed(remote, queue=1, cache=0, labels=[("p0||q0", "reject", "Sarra")])

        import_labels(local, remote)

        row = label_rows(local)["p0||q0"]
        assert row["reviewer"] == "Sarra"
        assert row["reviewer_id"] == "sess-Sarra"

    def test_an_existing_local_decision_is_never_overwritten(self, tmp_path):
        local = tmp_path / "state.sqlite"
        seed(local, queue=1, labels=[("p0||q0", "exact_match", "Local")])
        remote = tmp_path / "review.sqlite"
        seed(remote, queue=1, cache=0, labels=[("p0||q0", "reject", "Remote")])

        report = import_labels(local, remote)

        assert report["imported"] == 0
        assert len(report["conflicts"]) == 1
        assert label_rows(local)["p0||q0"]["decision"] == "exact_match"

    def test_a_conflict_names_both_sides_so_it_can_be_settled(self, tmp_path):
        local = tmp_path / "state.sqlite"
        seed(local, queue=1, labels=[("p0||q0", "exact_match", "Local")])
        remote = tmp_path / "review.sqlite"
        seed(remote, queue=1, cache=0, labels=[("p0||q0", "reject", "Remote")])

        conflict = import_labels(local, remote)["conflicts"][0]

        assert conflict["local"] == {"decision": "exact_match", "reviewer": "Local"}
        assert conflict["incoming"] == {"decision": "reject", "reviewer": "Remote"}

    def test_agreement_is_not_reported_as_a_conflict(self, tmp_path):
        local = tmp_path / "state.sqlite"
        seed(local, queue=1, labels=[("p0||q0", "reject", "Local")])
        remote = tmp_path / "review.sqlite"
        seed(remote, queue=1, cache=0, labels=[("p0||q0", "reject", "Remote")])

        report = import_labels(local, remote)

        assert report["already_present"] == 1
        assert report["conflicts"] == []

    def test_dry_run_writes_nothing(self, tmp_path):
        local = tmp_path / "state.sqlite"
        seed(local, queue=1)
        remote = tmp_path / "review.sqlite"
        seed(remote, queue=1, cache=0, labels=[("p0||q0", "exact_match", "Amine")])

        report = import_labels(local, remote, apply=False)

        assert report["would_import"] == 1 and report["imported"] == 0
        assert label_rows(local) == {}

    def test_importing_the_same_labels_twice_changes_nothing(self, tmp_path):
        local = tmp_path / "state.sqlite"
        seed(local, queue=1)
        remote = tmp_path / "review.sqlite"
        seed(remote, queue=1, cache=0, labels=[("p0||q0", "exact_match", "Amine")])

        import_labels(local, remote)
        second = import_labels(local, remote)

        assert second["imported"] == 0
        assert second["already_present"] == 1
        assert len(label_rows(local)) == 1

    def test_labels_from_two_review_hosts_both_land(self, tmp_path):
        local = tmp_path / "state.sqlite"
        seed(local, queue=2)
        host_a = tmp_path / "a.sqlite"
        seed(host_a, queue=2, cache=0, labels=[("p0||q0", "exact_match", "Amine")])
        host_b = tmp_path / "b.sqlite"
        seed(host_b, queue=2, cache=0, labels=[("p1||q1", "reject", "Sarra")])

        import_labels(local, host_a)
        import_labels(local, host_b)

        assert set(label_rows(local)) == {"p0||q0", "p1||q1"}


class TestRoundTrip:
    def test_a_reviewers_decision_reaches_the_next_pipeline_run(self, tmp_path):
        """Export, label on the host, import: load_labels is what routing consumes."""
        local = tmp_path / "state.sqlite"
        seed(local, queue=3, cache=50)
        shipped = export_review_db(local, tmp_path / "host" / "review.sqlite")["path"]

        host = StateDB(shipped)
        batch = host.lease_review_batch("sess-1", "Amine", limit=3)
        for item in batch:
            host.record_decision(
                item["pair_id"],
                item["left"]["id"],
                item["right"]["id"],
                "exact_match",
                "",
                "Amine",
                "sess-1",
            )
        host.close()

        report = import_labels(local, shipped)

        assert report["imported"] == 3
        db = StateDB(local)
        labels = db.load_labels()
        db.close()
        assert len(labels) == 3
        assert {row["decision"] for row in labels.values()} == {"exact_match"}

    @pytest.mark.parametrize("decision", ["exact_match", "same_family", "related", "reject"])
    def test_every_decision_type_survives_the_round_trip(self, tmp_path, decision):
        local = tmp_path / "state.sqlite"
        seed(local, queue=1)
        shipped = export_review_db(local, tmp_path / f"{decision}.sqlite")["path"]

        host = StateDB(shipped)
        host.save_label("p0||q0", "p0", "q0", decision, "", "Amine", "sess-1")
        host.close()
        import_labels(local, shipped)

        assert label_rows(local)["p0||q0"]["decision"] == decision


class TestQueueFacetCache:
    """The facet breakdowns are memoised. A cache that outlives its data would show
    reviewers the previous run's shop list, so the invalidation is the thing to pin."""

    def test_facets_refresh_when_the_queue_is_replaced(self, tmp_path):
        path = tmp_path / "state.sqlite"
        seed(path, queue=2, cache=0)
        db = StateDB(path)
        assert {row["shop"] for row in db.review_queue_stats()["shops"]} == {"a", "b"}

        db.replace_review_queue(
            "run_y",
            [
                {
                    "pair_id": "z0||y0",
                    "left": {"id": "z0", "shop": "c", "title": "t"},
                    "right": {"id": "y0", "shop": "d", "title": "t"},
                    "rule_confidence": 0.9,
                    "review_reason": "other",
                }
            ],
        )

        stats = db.review_queue_stats()
        db.close()
        assert {row["shop"] for row in stats["shops"]} == {"c", "d"}
        assert [row["reason"] for row in stats["reasons"]] == ["other"]

    def test_counts_stay_live_while_facets_are_cached(self, tmp_path):
        """Labelling must move the progress bar immediately -- it is not facet data."""
        path = tmp_path / "state.sqlite"
        seed(path, queue=3, cache=0)
        db = StateDB(path)
        assert db.review_queue_stats()["labeled"] == 0

        db.save_label("p0||q0", "p0", "q0", "exact_match", "", "Amine", "sess-1")

        assert db.review_queue_stats()["labeled"] == 1
        assert db.review_queue_counts() == {"total": 3, "labeled": 1}
        db.close()

    def test_counts_agree_with_the_full_stats(self, tmp_path):
        path = tmp_path / "state.sqlite"
        seed(path, queue=4, cache=0, labels=[("p0||q0", "reject", "Amine")])
        db = StateDB(path)

        stats, counts = db.review_queue_stats(), db.review_queue_counts()
        db.close()

        assert (stats["total"], stats["labeled"]) == (counts["total"], counts["labeled"])
