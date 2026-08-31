"""The team's work has to survive the round trip and each other.

Reviewers work on a hosted copy of the queue and their labels come back through
`review-import`. Three ways that failed, all found by audit and all reproduced here:
the import crashed against the real production schema and brought back nothing, a
cluster split overwrote other reviewers' verdicts 300 at a time, and a correction or
an undo made on the host never reached the pipeline.
"""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from matcher.review.sync import export_review_db, import_labels
from matcher.state.db import StateDB

# The shape the 1 GB production state DB actually has: written before `reviewer_id`
# was added, and never reopened by the current code since.
PRE_REVIEWER_ID_SCHEMA = """
CREATE TABLE labels (
    pair_id    TEXT PRIMARY KEY,
    left_id    TEXT,
    right_id   TEXT,
    decision   TEXT NOT NULL,
    reason     TEXT,
    reviewer   TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def host_db(path, labels=()):
    """A review host's database: the copy people actually label against."""
    db = StateDB(path)
    for args in labels:
        db.save_label(*args)
    return db


class TestImportAgainstTheProductionSchema:
    def test_labels_arrive_instead_of_crashing(self, tmp_path):
        """`INSERT INTO labels(... reviewer_id ...)` against a table without that
        column is an OperationalError, so every label the team made bounced off."""
        state = tmp_path / "state.sqlite"
        old = sqlite3.connect(state)
        old.executescript(PRE_REVIEWER_ID_SCHEMA)
        old.commit()
        old.close()

        incoming = tmp_path / "incoming.sqlite"
        host_db(incoming, [("p0||q0", "p0", "q0", "exact_match", "", "Wala", "sess-w")]).close()

        report = import_labels(state, incoming)

        assert report["imported"] == 1
        db = StateDB(state)
        try:
            assert db.load_labels()["p0||q0"]["decision"] == "exact_match"
        finally:
            db.close()

    def test_the_reviewer_survives_the_trip(self, tmp_path):
        state = tmp_path / "state.sqlite"
        old = sqlite3.connect(state)
        old.executescript(PRE_REVIEWER_ID_SCHEMA)
        old.commit()
        old.close()
        incoming = tmp_path / "incoming.sqlite"
        host_db(incoming, [("p0||q0", "p0", "q0", "reject", "", "Wala", "sess-w")]).close()

        import_labels(state, incoming)

        db = StateDB(state)
        try:
            assert db.load_labels()["p0||q0"]["reviewer"] == "Wala"
        finally:
            db.close()


class TestCorrectionsAndUndoTravel:
    def test_changing_your_own_mind_is_applied_not_filed_as_a_conflict(self, tmp_path):
        """Second import after the reviewer corrected themselves on the host. Two
        different people disagreeing needs a human; one person updating their own
        answer does not."""
        state = tmp_path / "state.sqlite"
        StateDB(state).close()
        incoming = tmp_path / "incoming.sqlite"
        db = host_db(incoming, [("p0||q0", "p0", "q0", "exact_match", "", "Wala", "sess-w")])
        db.close()
        import_labels(state, incoming)

        db = StateDB(incoming)
        db.save_label("p0||q0", "p0", "q0", "reject", "wrong screen size", "Wala", "sess-w")
        db.close()
        report = import_labels(state, incoming)

        assert report["updated"] == 1 and report["conflicts"] == []
        db = StateDB(state)
        try:
            assert db.load_labels()["p0||q0"]["decision"] == "reject"
        finally:
            db.close()

    def test_two_people_disagreeing_is_still_a_conflict_for_a_human(self, tmp_path):
        state = tmp_path / "state.sqlite"
        db = StateDB(state)
        db.save_label("p0||q0", "p0", "q0", "exact_match", "", "Wala", "sess-w")
        db.close()
        incoming = tmp_path / "incoming.sqlite"
        host_db(incoming, [("p0||q0", "p0", "q0", "reject", "", "Amine", "sess-a")]).close()

        report = import_labels(state, incoming)

        assert report["updated"] == 0
        assert [c["pair_id"] for c in report["conflicts"]] == ["p0||q0"]
        db = StateDB(state)
        try:
            assert db.load_labels()["p0||q0"]["decision"] == "exact_match"
        finally:
            db.close()

    def test_an_undo_on_the_host_withdraws_the_label_here(self, tmp_path):
        """Import only ever added rows, so a decision the reviewer explicitly took
        back was still applied on the next pipeline run."""
        state = tmp_path / "state.sqlite"
        StateDB(state).close()
        incoming = tmp_path / "incoming.sqlite"
        db = host_db(incoming, [("p0||q0", "p0", "q0", "exact_match", "", "Wala", "sess-w")])
        db.close()
        import_labels(state, incoming)

        db = StateDB(incoming)
        assert db.delete_label("p0||q0", "sess-w") is True
        db.close()
        report = import_labels(state, incoming)

        assert report["retracted"] == 1
        db = StateDB(state)
        try:
            assert db.load_labels() == {}
        finally:
            db.close()

    def test_relabelling_after_an_undo_keeps_the_new_decision(self, tmp_path):
        """The retraction must not outlive the pair being decided again."""
        state = tmp_path / "state.sqlite"
        StateDB(state).close()
        incoming = tmp_path / "incoming.sqlite"
        db = host_db(incoming, [("p0||q0", "p0", "q0", "exact_match", "", "Wala", "sess-w")])
        db.delete_label("p0||q0", "sess-w")
        db.save_label("p0||q0", "p0", "q0", "same_family", "", "Wala", "sess-w")
        db.close()

        report = import_labels(state, incoming)

        assert report["retracted"] == 0 and report["imported"] == 1
        db = StateDB(state)
        try:
            assert db.load_labels()["p0||q0"]["decision"] == "same_family"
        finally:
            db.close()

    def test_you_cannot_retract_somebody_elses_decision(self, tmp_path):
        state = tmp_path / "state.sqlite"
        db = StateDB(state)
        db.save_label("p0||q0", "p0", "q0", "exact_match", "", "Wala", "sess-w")
        db.close()
        incoming = tmp_path / "incoming.sqlite"
        db = StateDB(incoming)
        db.save_label("p0||q0", "p0", "q0", "exact_match", "", "Amine", "sess-a")
        db.delete_label("p0||q0", "sess-a")
        db.close()

        assert import_labels(state, incoming)["retracted"] == 0
        db = StateDB(state)
        try:
            assert db.load_labels()["p0||q0"]["reviewer"] == "Wala"
        finally:
            db.close()

    def test_a_dry_run_writes_nothing(self, tmp_path):
        state = tmp_path / "state.sqlite"
        StateDB(state).close()
        incoming = tmp_path / "incoming.sqlite"
        host_db(incoming, [("p0||q0", "p0", "q0", "exact_match", "", "Wala", "sess-w")]).close()

        report = import_labels(state, incoming, apply=False)

        assert report["would_import"] == 1 and report["imported"] == 0
        db = StateDB(state)
        try:
            assert db.load_labels() == {}
        finally:
            db.close()


@pytest.fixture
def split_app(tmp_path, monkeypatch):
    from matcher.config import Config
    from matcher.review.server import create_app
    from matcher.util import write_json

    cfg = Config()
    cfg.data.state_db = str(tmp_path / "state.sqlite")
    cfg.data.output_root = str(tmp_path / "output")
    latest = tmp_path / "output" / "latest"
    latest.mkdir(parents=True)
    write_json(
        latest / "matched_products.json",
        [
            {
                "cluster_id": "c1",
                "canonical_title": "HP Victus 15",
                "canonical_brand": "hp",
                "size": 2,
                "min_confidence": 0.9,
                "members": {
                    "shop_a": [{"id": "a1", "title": "HP Victus", "price": 1, "url": "", "stock_status": ""}],
                    "shop_b": [{"id": "b1", "title": "HP Victus 15", "price": 2, "url": "", "stock_status": ""}],
                },
            }
        ],
    )
    return create_app(cfg)


def as_reviewer(app, name):
    client = TestClient(app)
    client.get("/api/me")
    client.post("/api/me", json={"reviewer": name})
    return client


class TestSplitLeavesOtherPeoplesWorkAlone:
    def test_it_does_not_overwrite_a_considered_decision(self, split_app, tmp_path):
        """One click writes a reject for every cross-shop edge in the cluster, pairs
        the splitter never looked at. It was an unconditional upsert."""
        wala = as_reviewer(split_app, "Wala")
        wala.get("/api/queue/next")
        wala.post("/api/label", json={"pair_id": "a1||b1", "left_id": "a1",
                                      "right_id": "b1", "decision": "exact_match"})

        as_reviewer(split_app, "Amine").post("/api/clusters/c1/split")

        db = StateDB(tmp_path / "state.sqlite")
        try:
            label = db.load_labels()["a1||b1"]
        finally:
            db.close()
        assert label["decision"] == "exact_match"
        assert label["reviewer"] == "Wala"

    def test_the_splitter_is_told_it_did_not_apply(self, split_app):
        """Silently skipping would be its own bug: they are owed the truth about
        whether the cluster actually comes apart."""
        wala = as_reviewer(split_app, "Wala")
        wala.get("/api/queue/next")
        wala.post("/api/label", json={"pair_id": "a1||b1", "left_id": "a1",
                                      "right_id": "b1", "decision": "exact_match"})

        result = as_reviewer(split_app, "Amine").post("/api/clusters/c1/split").json()

        assert result["reject_labels_created"] == 0
        assert [b["owner"] for b in result["blocked_by_other_reviewers"]] == ["Wala"]
        assert result["dissolves"] is False
        assert "already decided by another reviewer" in result["note"]

    def test_an_undecided_cluster_still_splits(self, split_app, tmp_path):
        result = as_reviewer(split_app, "Amine").post("/api/clusters/c1/split").json()

        assert result["reject_labels_created"] == 1
        assert result["blocked_by_other_reviewers"] == []
        assert result["dissolves"] is True
        db = StateDB(tmp_path / "state.sqlite")
        try:
            assert db.load_labels()["a1||b1"]["decision"] == "reject"
        finally:
            db.close()

    def test_you_can_still_split_over_your_own_earlier_decision(self, split_app, tmp_path):
        """Changing your own mind is allowed; it is other people's work that is
        protected."""
        wala = as_reviewer(split_app, "Wala")
        wala.get("/api/queue/next")
        wala.post("/api/label", json={"pair_id": "a1||b1", "left_id": "a1",
                                      "right_id": "b1", "decision": "exact_match"})

        assert wala.post("/api/clusters/c1/split").json()["reject_labels_created"] == 1

        db = StateDB(tmp_path / "state.sqlite")
        try:
            assert db.load_labels()["a1||b1"]["decision"] == "reject"
        finally:
            db.close()


class TestTheBundleStaysClean:
    def test_local_reservations_and_skips_do_not_travel(self, tmp_path):
        source = tmp_path / "state.sqlite"
        db = StateDB(source)
        db.replace_review_queue(
            "run1",
            [{"pair_id": "p0||q0", "left": {"id": "p0", "shop": "a"},
              "right": {"id": "q0", "shop": "b"}, "rule_confidence": 0.5,
              "review_reason": "uncertain"}],
        )
        db.lease_review_batch("sess-local")
        db.skip_pair("p0||q0", "sess-local")
        db.close()

        export_review_db(source, tmp_path / "bundle.sqlite")

        out = sqlite3.connect(tmp_path / "bundle.sqlite")
        try:
            assert out.execute("SELECT COUNT(*) FROM review_leases").fetchone()[0] == 0
            assert out.execute("SELECT COUNT(*) FROM review_skips").fetchone()[0] == 0
            assert out.execute("SELECT COUNT(*) FROM review_queue").fetchone()[0] == 1
        finally:
            out.close()


class TestALeaseSurvivesTheReviewerWorking:
    def test_topping_up_renews_the_pairs_still_held(self, tmp_path):
        """The renewal only ran when the batch was already full, so a reviewer working
        steadily -- decide a few, top up, repeat -- never refreshed the pairs they had
        not reached yet. Those expired underneath them and went to somebody else."""
        db = StateDB(tmp_path / "state.sqlite")
        try:
            db.replace_review_queue(
                "run1",
                [{"pair_id": f"p{i}||q{i}", "left": {"id": f"p{i}", "shop": "a"},
                  "right": {"id": f"q{i}", "shop": "b"}, "rule_confidence": 0.5,
                  "review_reason": "uncertain"} for i in range(30)],
            )
            db.lease_review_batch("sess-a", limit=25, ttl_minutes=45)
            db.record_decision("p0||q0", "p0", "q0", "exact_match", "", "A", "sess-a")
            before = _expiries(db, "sess-a")

            db.lease_review_batch("sess-a", limit=25, ttl_minutes=90)

            after = _expiries(db, "sess-a")
            assert len(after) == 25
            assert min(after.values()) > max(before.values())
        finally:
            db.close()

    def test_it_does_not_renew_anybody_elses(self, tmp_path):
        db = StateDB(tmp_path / "state.sqlite")
        try:
            db.replace_review_queue(
                "run1",
                [{"pair_id": f"p{i}||q{i}", "left": {"id": f"p{i}", "shop": "a"},
                  "right": {"id": f"q{i}", "shop": "b"}, "rule_confidence": 0.5,
                  "review_reason": "uncertain"} for i in range(60)],
            )
            db.lease_review_batch("sess-b", limit=25, ttl_minutes=45)
            before = _expiries(db, "sess-b")

            db.lease_review_batch("sess-a", limit=25, ttl_minutes=90)

            assert _expiries(db, "sess-b") == before
        finally:
            db.close()


def _expiries(db, reviewer_id):
    return {
        row["pair_id"]: row["expires_at"]
        for row in db._query(
            "SELECT pair_id, expires_at FROM review_leases WHERE reviewer_id = ?", (reviewer_id,)
        )
    }


def _queue(prefix, count):
    return [
        {"pair_id": f"{prefix}{i}||{prefix}q{i}", "left": {"id": f"{prefix}{i}", "shop": "a"},
         "right": {"id": f"{prefix}q{i}", "shop": "b"}, "rule_confidence": 0.5,
         "review_reason": "uncertain"}
        for i in range(count)
    ]


class TestANewRunDoesNotLockReviewersOut:
    def test_a_reviewer_holding_a_batch_still_gets_work(self, tmp_path):
        """A pipeline run replaces the queue wholesale. The leases stayed, still pointing
        at pairs that no longer exist: they counted as held, so the shortfall was zero and
        no top-up ran, and the batch read back from review_queue came out empty. The
        reviewer sat on an empty screen and no expiry was ever going to save them."""
        db = StateDB(tmp_path / "state.sqlite")
        try:
            db.replace_review_queue("run1", _queue("old", 10))
            assert len(db.lease_review_batch("sess-a", limit=10)) == 10

            db.replace_review_queue("run2", _queue("new", 10))

            assert len(db.lease_review_batch("sess-a", limit=10)) == 10
        finally:
            db.close()

    def test_a_reservation_on_a_surviving_pair_is_kept(self, tmp_path):
        """Most pairs come back run to run. Dropping every lease would hand the pair
        somebody is mid-decision on to the next person who asks."""
        db = StateDB(tmp_path / "state.sqlite")
        try:
            db.replace_review_queue("run1", _queue("p", 4))
            db.lease_review_batch("sess-a", limit=4)

            db.replace_review_queue("run2", _queue("p", 4))

            assert set(_expiries(db, "sess-a")) == {f"p{i}||pq{i}" for i in range(4)}
        finally:
            db.close()

    def test_a_skip_on_a_vanished_pair_is_forgotten(self, tmp_path):
        db = StateDB(tmp_path / "state.sqlite")
        try:
            db.replace_review_queue("run1", _queue("old", 2))
            db.skip_pair("old0||oldq0", "sess-a")

            db.replace_review_queue("run2", _queue("new", 2))

            assert db._query("SELECT COUNT(*) AS n FROM review_skips")[0]["n"] == 0
        finally:
            db.close()

    def test_a_skip_on_a_surviving_pair_is_kept(self, tmp_path):
        """The reviewer still cannot judge it; re-serving it to them is the bug the
        skip table exists to prevent."""
        db = StateDB(tmp_path / "state.sqlite")
        try:
            db.replace_review_queue("run1", _queue("p", 2))
            db.skip_pair("p0||pq0", "sess-a")

            db.replace_review_queue("run2", _queue("p", 2))

            batch = db.lease_review_batch("sess-a", limit=10)
            assert [item["pair_id"] for item in batch] == ["p1||pq1"]
        finally:
            db.close()


class TestTheBrowseTabSaysWhoIsOnAPair:
    @pytest.fixture
    def app(self, tmp_path, monkeypatch):
        from matcher.config import load_config
        from matcher.review.server import create_app

        cfg = load_config(None)
        db_path = tmp_path / "state.sqlite"
        db = StateDB(db_path)
        db.replace_review_queue(
            "run1",
            [{"pair_id": f"p{i}||q{i}", "left": {"id": f"p{i}", "shop": "a", "title": "x"},
              "right": {"id": f"q{i}", "shop": "b", "title": "x"}, "rule_confidence": 0.5,
              "review_reason": "uncertain"} for i in range(4)],
        )
        db.close()
        monkeypatch.setattr(type(cfg), "state_db_path", property(lambda self: db_path))
        monkeypatch.setattr(type(cfg), "output_root", property(lambda self: tmp_path / "out"))
        return create_app(cfg)

    def test_a_pair_somebody_else_holds_is_marked(self, app):
        """Browse is a shared view by design, but its cards carry live decision
        buttons: without this, two people work the same pair and the second is
        refused on save."""
        as_reviewer(app, "Wala").get("/api/queue/next")

        items = as_reviewer(app, "Amine").get("/api/queue").json()["items"]

        assert {i["reserved_by"] for i in items} == {"Wala"}

    def test_your_own_reservations_are_not_marked(self, app):
        """They are yours to decide; flagging them would be noise."""
        wala = as_reviewer(app, "Wala")
        wala.get("/api/queue/next")

        items = wala.get("/api/queue").json()["items"]

        assert all(i["reserved_by"] is None for i in items)

    def test_an_unreserved_queue_marks_nothing(self, app):
        items = as_reviewer(app, "Amine").get("/api/queue").json()["items"]

        assert all(i["reserved_by"] is None for i in items)

    def test_a_released_pair_stops_being_marked(self, app):
        wala = as_reviewer(app, "Wala")
        wala.get("/api/queue/next")
        wala.post("/api/queue/release/p0||q0")

        items = as_reviewer(app, "Amine").get("/api/queue").json()["items"]

        assert next(i for i in items if i["pair_id"] == "p0||q0")["reserved_by"] is None
