"""Many reviewers, one open queue, no sign-in.

Every test here is a way an open multi-reviewer deployment loses or corrupts work
silently: the same pairs handed out twice, one person's verdict overwriting another's,
a decision attributed to nobody, or a label that does not survive to the next run.
"""

import threading

import pytest
from fastapi.testclient import TestClient

from matcher.config import Config
from matcher.state.db import StateDB


def queue_item(i):
    return {
        "pair_id": f"l{i}||r{i}",
        "left": {"id": f"l{i}", "shop": "shop_a", "title": f"Product {i}", "attrs": {}},
        "right": {"id": f"r{i}", "shop": "shop_b", "title": f"Product {i}", "attrs": {}},
        "rule_confidence": 1.0 - i / 1000,
        "rule_conflicts": [],
        "matched_attributes": [],
        "sources": ["emb"],
        "emb_sim": 0.8,
        "review_reason": "ai_uncertain",
        "ai_judgement": None,
    }


@pytest.fixture
def cfg(tmp_path):
    config = Config()
    config.data.state_db = str(tmp_path / "state.sqlite")
    config.data.output_root = str(tmp_path / "output")
    (tmp_path / "output" / "latest").mkdir(parents=True)
    db = StateDB(tmp_path / "state.sqlite")
    db.replace_review_queue("run1", [queue_item(i) for i in range(200)])
    db.close()
    return config


@pytest.fixture
def app(cfg):
    from matcher.review.server import create_app

    return create_app(cfg)


def reviewer_client(app, name=None):
    """A fresh browser: its own cookie jar, hence its own reserved lane."""
    client = TestClient(app)
    client.get("/api/me")  # first request mints the session cookie
    if name:
        client.post("/api/me", json={"reviewer": name})
    return client


class TestNoSignIn:
    def test_the_app_is_open_with_no_login_step(self, app):
        """No password, no account, no login page -- the link is the whole entry.

        Giving a name is required before being handed work (see
        test_review_name_required.py), but that is a text box on the page, not a
        credential: nothing is checked against anything.
        """
        client = TestClient(app)
        assert client.get("/").status_code == 200
        assert client.get("/api/queue").status_code == 200
        assert client.post("/api/me", json={"reviewer": "Amine"}).status_code == 200
        assert client.get("/api/queue/next").status_code == 200

    def test_a_first_visit_is_given_a_stable_identity_automatically(self, app):
        client = TestClient(app)
        first = client.get("/api/me").json()["reviewer_id"]
        second = client.get("/api/me").json()["reviewer_id"]
        assert first and first == second, "identity must survive across requests"

    def test_two_browsers_are_different_reviewers(self, app):
        a = reviewer_client(app)
        b = reviewer_client(app)
        assert a.get("/api/me").json()["reviewer_id"] != b.get("/api/me").json()["reviewer_id"]

    def test_an_unnamed_visitor_is_flagged_so_the_page_can_ask(self, app):
        """The fallback name is for rendering the header before they answer. It is not
        a working identity: every write endpoint refuses it."""
        client = reviewer_client(app)
        me = client.get("/api/me").json()
        assert me["named"] is False
        assert me["reviewer"].startswith("reviewer-")
        assert client.get("/api/queue/next").status_code == 428

    def test_a_name_is_normalised_so_one_person_is_one_row(self, app):
        client = reviewer_client(app)
        assert client.post("/api/me", json={"reviewer": "  Amine\n B.  "}).json()[
            "reviewer"
        ] == "Amine B."
        assert client.post("/api/me", json={"reviewer": "?!"}).status_code == 400


class TestNoMixing:
    """The failure the audit measured live: two clients got byte-identical pair lists."""

    def test_two_reviewers_are_never_handed_the_same_pair(self, app):
        a = reviewer_client(app, "Amine")
        b = reviewer_client(app, "Sarra")
        first = {i["pair_id"] for i in a.get("/api/queue/next").json()["items"]}
        second = {i["pair_id"] for i in b.get("/api/queue/next").json()["items"]}
        assert len(first) == 25 and len(second) == 25
        assert first.isdisjoint(second), "both reviewers were handed the same work"

    def test_eight_reviewers_arriving_at_once_get_eight_disjoint_batches(self, cfg):
        """The real deployment is a link sent to a group who all open it at once. The
        lease has to hold when the requests genuinely overlap, not just in sequence."""
        db = StateDB(cfg.state_db_path)
        batches, errors = {}, []

        def take(n):
            try:
                batches[n] = {
                    i["pair_id"] for i in db.lease_review_batch(f"sess{n:02x}", limit=20)
                }
            except Exception as exc:  # pragma: no cover - surfaced via the assert below
                errors.append(exc)

        threads = [threading.Thread(target=take, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        db.close()
        assert not errors, errors
        handed_out = [p for batch in batches.values() for p in batch]
        assert len(handed_out) == 160, "every reviewer should get a full batch"
        assert len(set(handed_out)) == 160, "a pair was handed to two reviewers at once"

    def test_a_refresh_resumes_the_same_batch_rather_than_abandoning_it(self, app):
        a = reviewer_client(app, "Amine")
        first = [i["pair_id"] for i in a.get("/api/queue/next").json()["items"]]
        second = [i["pair_id"] for i in a.get("/api/queue/next").json()["items"]]
        assert first == second

    def test_an_abandoned_batch_returns_to_the_pool(self, cfg):
        """Reviewers close tabs. Their reserved pairs must not be stranded for the run."""
        db = StateDB(cfg.state_db_path)
        try:
            abandoned = {
                i["pair_id"] for i in db.lease_review_batch("ghost", limit=10, ttl_minutes=-1)
            }
            taken = {i["pair_id"] for i in db.lease_review_batch("sarra", limit=10)}
            assert abandoned == taken
        finally:
            db.close()

    def test_a_skip_reaches_a_different_reviewer(self, app, cfg):
        """"Skip" means "not me", not "nobody, ever"."""
        a = reviewer_client(app, "Amine")
        mine = a.get("/api/queue/next").json()["items"][0]["pair_id"]
        a.post(
            "/api/label",
            json={"pair_id": mine, "left_id": "l", "right_id": "r", "decision": "skip"},
        )
        db = StateDB(cfg.state_db_path)
        try:
            assert db._query("SELECT 1 FROM review_leases WHERE pair_id = ?", (mine,)) == []
        finally:
            db.close()


class TestNoSilentOverwrite:
    def test_a_second_verdict_on_the_same_pair_is_refused_not_swallowed(self, app, cfg):
        """The audit reproduced this live: alice labelled exact_match, bob labelled
        reject, one row survived and alice was told {"ok": true}."""
        alice = reviewer_client(app, "Alice")
        bob = reviewer_client(app, "Bob")
        body = {"pair_id": "l0||r0", "left_id": "l0", "right_id": "r0",
                "decision": "exact_match"}
        assert alice.post("/api/label", json=body).status_code == 200
        clash = bob.post("/api/label", json={**body, "decision": "reject"})
        assert clash.status_code == 409
        assert "Alice" in clash.json()["detail"]
        db = StateDB(cfg.state_db_path)
        try:
            row = db.load_labels()["l0||r0"]
            assert row["decision"] == "exact_match" and row["reviewer"] == "Alice"
        finally:
            db.close()

    def test_concurrent_writes_to_one_pair_leave_exactly_one_winner(self, cfg):
        """Read-then-write lets several threads see "unlabelled" and all commit.

        Measured with the check and the write as separate lock acquisitions and a 5ms
        gap between them -- roughly one request's worth of handling -- 12 of 12 writers
        were told they had won and 11 decisions were silently overwritten. Without an
        induced delay the window is narrow enough that this test passes either way, so
        treat it as an invariant guard rather than a reproduction of the race.
        """
        db = StateDB(cfg.state_db_path)
        results = []

        def decide(n):
            results.append(
                db.record_decision(
                    "l1||r1", "l1", "r1", "exact_match" if n % 2 else "reject", "",
                    f"person{n}", f"sess{n}",
                )
            )

        threads = [threading.Thread(target=decide, args=(n,)) for n in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        saved = [r for r in results if r[0]]
        stored = db.load_labels()["l1||r1"]
        db.close()
        assert len(saved) == 1, f"{len(saved)} writers all believed they won"
        assert stored["reviewer"] == saved[0][1]

    def test_a_reviewer_may_still_change_their_own_mind(self, app):
        alice = reviewer_client(app, "Alice")
        body = {"pair_id": "l2||r2", "left_id": "l2", "right_id": "r2",
                "decision": "exact_match"}
        assert alice.post("/api/label", json=body).status_code == 200
        assert alice.post("/api/label", json={**body, "decision": "reject"}).status_code == 200

    def test_undo_cannot_reach_another_reviewers_decision(self, app):
        alice = reviewer_client(app, "Alice")
        bob = reviewer_client(app, "Bob")
        alice.post(
            "/api/label",
            json={"pair_id": "l3||r3", "left_id": "l3", "right_id": "r3",
                  "decision": "exact_match"},
        )
        blocked = bob.delete("/api/label/l3||r3")
        assert blocked.status_code == 403 and "Alice" in blocked.json()["detail"]
        assert alice.delete("/api/label/l3||r3").json()["removed"] is True


class TestDecisionsAreAttributedAndSaved:
    def test_a_label_records_who_made_it(self, app, cfg):
        """Previously every row was written as the literal string "human"."""
        client = reviewer_client(app, "Amine B.")
        assert client.post(
            "/api/label",
            json={"pair_id": "l4||r4", "left_id": "l4", "right_id": "r4",
                  "decision": "exact_match"},
        ).json()["reviewer"] == "Amine B."
        db = StateDB(cfg.state_db_path)
        try:
            row = db.load_labels()["l4||r4"]
            assert row["reviewer"] == "Amine B." and row["reviewer_id"]
        finally:
            db.close()

    def test_labels_survive_a_restart_and_reach_the_next_run(self, app, cfg):
        """A decision that does not outlive the process is not a decision. `labels` is
        what the next pipeline run reads to override its own routing."""
        client = reviewer_client(app, "Amine")
        for i in (5, 6, 7):
            client.post(
                "/api/label",
                json={"pair_id": f"l{i}||r{i}", "left_id": f"l{i}", "right_id": f"r{i}",
                      "decision": "exact_match"},
            )
        reopened = StateDB(cfg.state_db_path)
        try:
            labels = reopened.load_labels()
            assert {"l5||r5", "l6||r6", "l7||r7"} <= set(labels)
            assert all(v["decision"] == "exact_match" for v in labels.values())
        finally:
            reopened.close()

    def test_every_reviewers_work_is_visible_in_one_place(self, app):
        a = reviewer_client(app, "Amine")
        b = reviewer_client(app, "Sarra")
        a.post("/api/label", json={"pair_id": "l8||r8", "left_id": "l8", "right_id": "r8",
                                   "decision": "exact_match"})
        b.post("/api/label", json={"pair_id": "l9||r9", "left_id": "l9", "right_id": "r9",
                                   "decision": "reject"})
        stats = a.get("/api/stats").json()
        by_name = {r["reviewer"]: r["n"] for r in stats["reviewers"]}
        assert by_name["Amine"] == 1 and by_name["Sarra"] == 1
        assert stats["queue"]["labeled"] == 2

    def test_progress_is_shared_not_per_session(self, app):
        """Two people labelling must both see the queue-wide count go down, otherwise
        neither can tell whether the effort is converging."""
        a = reviewer_client(app, "Amine")
        b = reviewer_client(app, "Sarra")
        before = b.get("/api/queue/next").json()["remaining"]
        a.post("/api/label", json={"pair_id": "l10||r10", "left_id": "l10", "right_id": "r10",
                                   "decision": "exact_match"})
        assert b.get("/api/queue/next").json()["remaining"] == before - 1


class TestMigration:
    def test_an_existing_state_db_gains_the_new_column_instead_of_breaking(self, tmp_path):
        """The live DB predates reviewer_id. CREATE TABLE IF NOT EXISTS would skip it
        and every label write would fail at runtime against the real database."""
        import sqlite3

        path = tmp_path / "old.sqlite"
        old = sqlite3.connect(str(path))
        old.execute(
            "CREATE TABLE labels (pair_id TEXT PRIMARY KEY, left_id TEXT, right_id TEXT,"
            " decision TEXT NOT NULL, reason TEXT, reviewer TEXT,"
            " created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        old.execute(
            "INSERT INTO labels VALUES('p||q','p','q','exact_match','','human','t0','t0')"
        )
        old.commit()
        old.close()

        db = StateDB(path)
        try:
            assert db.record_decision("x||y", "x", "y", "reject", "", "Amine", "s1")[0] is True
            assert db.load_labels()["p||q"]["decision"] == "exact_match"  # preserved
            # A pre-migration row has no owner, so undo must not be blocked forever.
            assert db.delete_label("p||q", "somebody-else") is True
        finally:
            db.close()

    def test_a_stale_leases_table_is_rebuilt_rather_than_left_broken(self, tmp_path):
        """The production DB picked up an earlier shape of this table. CREATE TABLE IF
        NOT EXISTS skips it, so every lease query would fail with "no such column".
        Leases are transient, so rebuilding costs nothing and patching risks drift."""
        import sqlite3

        path = tmp_path / "stale.sqlite"
        old = sqlite3.connect(str(path))
        old.execute(
            "CREATE TABLE review_leases (pair_id TEXT PRIMARY KEY, reviewer TEXT NOT NULL,"
            " expires_at TEXT NOT NULL)"
        )
        old.commit()
        old.close()

        db = StateDB(path)
        try:
            columns = {r["name"] for r in db._conn.execute("PRAGMA table_info(review_leases)")}
            assert "reviewer_id" in columns
            db.replace_review_queue("run1", [queue_item(0)])
            assert len(db.lease_review_batch("sess-a", "Amine", limit=5)) == 1
        finally:
            db.close()
