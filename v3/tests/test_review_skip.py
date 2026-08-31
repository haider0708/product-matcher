"""Skipping a pair passes it on; it does not bury it.

Skip was recorded as a label. Since the lease query excludes any pair that has a label,
one reviewer pressing "S" removed that pair from *everybody's* queue permanently, counted
it towards the reviewed total, and left a `skip` decision to be carried into the next
pipeline run. On a 159,373-pair queue worked by a team, that quietly loses exactly the
pairs people found hardest to call.
"""

import pytest
from fastapi.testclient import TestClient

from matcher.state.db import StateDB


@pytest.fixture
def app(tmp_path, monkeypatch):
    from matcher.config import load_config
    from matcher.review.server import create_app

    cfg = load_config(None)
    db_path = tmp_path / "state.sqlite"
    db = StateDB(db_path)
    db.replace_review_queue(
        "run_x",
        [
            {
                "pair_id": f"p{i}||q{i}",
                "left": {"id": f"p{i}", "shop": "a", "title": f"item {i}"},
                "right": {"id": f"q{i}", "shop": "b", "title": f"item {i}"},
                "rule_confidence": 1.0 - i / 100,
                "review_reason": "uncertain",
            }
            for i in range(4)
        ],
    )
    db.close()
    monkeypatch.setattr(type(cfg), "state_db_path", property(lambda self: db_path))
    monkeypatch.setattr(type(cfg), "output_root", property(lambda self: tmp_path / "out"))
    return create_app(cfg)


def reviewer(app, name):
    client = TestClient(app)
    client.get("/api/me")
    client.post("/api/me", json={"reviewer": name})
    return client


def batch(client):
    return [i["pair_id"] for i in client.get("/api/queue/next").json()["items"]]


def skip(client, pair_id):
    return client.post(
        "/api/label",
        json={"pair_id": pair_id, "left_id": pair_id.split("||")[0],
              "right_id": pair_id.split("||")[1], "decision": "skip"},
    )


def decide(client, pair_id, decision="exact_match"):
    return client.post(
        "/api/label",
        json={"pair_id": pair_id, "left_id": pair_id.split("||")[0],
              "right_id": pair_id.split("||")[1], "decision": decision},
    )


class TestASkippedPairReachesSomebodyElse:
    def test_the_next_reviewer_is_shown_it(self, app):
        amine = reviewer(app, "Amine")
        assert batch(amine)  # take the whole queue on lease
        skip(amine, "p0||q0")

        assert "p0||q0" in batch(reviewer(app, "Sarra"))

    def test_and_they_can_decide_it(self, app):
        amine = reviewer(app, "Amine")
        batch(amine)
        skip(amine, "p0||q0")

        sarra = reviewer(app, "Sarra")
        batch(sarra)
        assert decide(sarra, "p0||q0").status_code == 200

        leaderboard = sarra.get("/api/stats").json()["reviewers"]
        assert [(r["reviewer"], r["n"]) for r in leaderboard] == [("Sarra", 1)]

    def test_the_skipper_does_not_see_it_again(self, app):
        """Otherwise "S" is a no-op that hands the same pair straight back."""
        amine = reviewer(app, "Amine")
        batch(amine)
        skip(amine, "p0||q0")

        assert "p0||q0" not in batch(amine)

    def test_two_reviewers_skipping_does_not_lose_it_either(self, app):
        for name in ("Amine", "Sarra"):
            client = reviewer(app, name)
            batch(client)
            skip(client, "p0||q0")

        assert "p0||q0" in batch(reviewer(app, "Karim"))


class TestSkipIsNotProgress:
    def test_it_does_not_count_as_reviewed(self, app):
        """The count drives the "x of 159,373" progress figure. Counting skips there
        reports work as done that nobody has done."""
        amine = reviewer(app, "Amine")
        batch(amine)
        skip(amine, "p0||q0")

        assert amine.get("/api/stats").json()["queue"]["labeled"] == 0

    def test_it_writes_no_label(self, app, tmp_path):
        """`labels` overrides the pipeline on the next run; a `skip` there means
        nothing to any consumer downstream."""
        amine = reviewer(app, "Amine")
        batch(amine)
        skip(amine, "p0||q0")

        db = StateDB(tmp_path / "state.sqlite")
        labels = db.load_labels()
        db.close()
        assert labels == {}

    def test_it_does_not_appear_on_the_leaderboard(self, app):
        amine = reviewer(app, "Amine")
        batch(amine)
        skip(amine, "p0||q0")

        assert amine.get("/api/stats").json()["reviewers"] == []


class TestSkipDoesNotBlockRealDecisions:
    def test_a_skipped_pair_is_not_owned_by_the_skipper(self, app):
        """Ownership refuses a second reviewer with 409. A skip must not confer it."""
        amine = reviewer(app, "Amine")
        batch(amine)
        skip(amine, "p0||q0")

        sarra = reviewer(app, "Sarra")
        batch(sarra)
        assert decide(sarra, "p0||q0").status_code == 200

    def test_the_skipper_can_still_decide_it_themselves_later(self, app):
        amine = reviewer(app, "Amine")
        batch(amine)
        skip(amine, "p0||q0")

        assert decide(amine, "p0||q0").status_code == 200

    def test_a_real_decision_still_locks_the_pair(self, app):
        """The regression guard for the fix: loosening skip must not loosen labels."""
        amine = reviewer(app, "Amine")
        batch(amine)
        decide(amine, "p0||q0")

        sarra = reviewer(app, "Sarra")
        assert "p0||q0" not in batch(sarra)
        assert decide(sarra, "p0||q0").status_code == 409


class TestUndoingASkip:
    def test_undo_brings_it_back_to_your_own_queue(self, app):
        amine = reviewer(app, "Amine")
        batch(amine)
        skip(amine, "p0||q0")

        assert amine.delete("/api/label/p0||q0").json()["removed"] is True
        assert "p0||q0" in batch(amine)

    def test_undoing_nothing_is_still_harmless(self, app):
        amine = reviewer(app, "Amine")
        assert amine.delete("/api/label/p3||q3").json()["removed"] is False

    def test_you_cannot_undo_somebody_elses_skip(self, app):
        """It is their queue, not yours; unskipping is scoped to the session that
        skipped."""
        amine = reviewer(app, "Amine")
        batch(amine)
        skip(amine, "p0||q0")

        reviewer(app, "Sarra").delete("/api/label/p0||q0")

        assert "p0||q0" not in batch(amine)


class TestSkipsAlreadyStrandedInLabels:
    def test_they_are_rehomed_on_open(self, tmp_path):
        """The deployed host has been taking skips as labels. Those pairs are held out
        of everyone's queue right now and only reopening the DB can release them."""
        path = tmp_path / "state.sqlite"
        db = StateDB(path)
        db.replace_review_queue(
            "run1",
            [{"pair_id": "p0||q0", "left": {"id": "p0", "shop": "a"},
              "right": {"id": "q0", "shop": "b"}, "rule_confidence": 0.5,
              "review_reason": "uncertain"}],
        )
        db.save_label("p0||q0", "p0", "q0", "skip", "", "Amine", "sess-amine")
        db.close()

        db = StateDB(path)
        try:
            assert db.load_labels() == {}
            assert db.review_queue_counts()["labeled"] == 0
            assert [i["pair_id"] for i in db.lease_review_batch("sess-sarra")] == ["p0||q0"]
            assert db.lease_review_batch("sess-amine") == []
        finally:
            db.close()

    def test_real_decisions_are_left_alone(self, tmp_path):
        path = tmp_path / "state.sqlite"
        db = StateDB(path)
        db.save_label("p1||q1", "p1", "q1", "exact_match", "", "Amine", "sess-amine")
        db.close()

        db = StateDB(path)
        try:
            assert db.load_labels()["p1||q1"]["decision"] == "exact_match"
        finally:
            db.close()
