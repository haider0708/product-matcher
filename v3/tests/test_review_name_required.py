"""No name, no reviewing.

A reviewer dismissed the old name prompt and kept labelling; every decision they made
was filed under "reviewer-4f2a1c", which is useless when you need to go back and ask
why. The browser dialog is now unskippable, but a dialog is not the guarantee -- these
pin the server half, which is what actually holds when someone opens devtools, uses
curl, or simply has a name cookie that expired mid-session.
"""

import pytest
from fastapi.testclient import TestClient

from matcher.review.identity import NAME_COOKIE, Identity, normalise_name
from matcher.review.server import NAME_REQUIRED, create_app
from matcher.state.db import StateDB


@pytest.fixture
def app(tmp_path, monkeypatch):
    from matcher.config import load_config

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
                "rule_confidence": 0.5,
                "review_reason": "uncertain",
            }
            for i in range(6)
        ],
    )
    db.close()
    monkeypatch.setattr(type(cfg), "state_db_path", property(lambda self: db_path))
    monkeypatch.setattr(type(cfg), "output_root", property(lambda self: tmp_path / "out"))
    return create_app(cfg)


def anonymous(app):
    """A browser that has loaded the page but never given a name."""
    client = TestClient(app)
    client.get("/api/me")
    return client


def named(app, name):
    client = TestClient(app)
    client.get("/api/me")
    assert client.post("/api/me", json={"reviewer": name}).status_code == 200
    return client


LABEL = {"pair_id": "p0||q0", "left_id": "p0", "right_id": "q0", "decision": "exact_match"}


class TestTheGateHolds:
    def test_an_unnamed_browser_is_handed_no_work(self, app):
        assert anonymous(app).get("/api/queue/next").status_code == NAME_REQUIRED

    def test_an_unnamed_browser_cannot_label(self, app):
        response = anonymous(app).post("/api/label", json=LABEL)
        assert response.status_code == NAME_REQUIRED
        assert "name" in response.json()["detail"].lower()

    def test_an_unnamed_browser_cannot_split_a_cluster(self, app):
        assert anonymous(app).post("/api/clusters/c1/split").status_code == NAME_REQUIRED

    def test_an_unnamed_browser_cannot_delete_a_label(self, app):
        assert anonymous(app).delete("/api/label/p0||q0").status_code == NAME_REQUIRED

    def test_the_refusal_is_428_not_a_generic_error(self, app):
        """The frontend keys the name dialog off this code; 400 or 403 would look like
        a real failure and surface as an error toast instead."""
        assert anonymous(app).post("/api/label", json=LABEL).status_code == 428

    def test_a_bad_decision_from_an_unnamed_browser_still_reports_the_name(self, app):
        """Order matters: validating the body first would tell them what is wrong with
        their payload while hiding that they are not allowed to post at all."""
        response = anonymous(app).post("/api/label", json={**LABEL, "decision": "nonsense"})
        assert response.status_code == NAME_REQUIRED


class TestNamedReviewersAreUnaffected:
    def test_a_named_browser_gets_its_batch(self, app):
        response = named(app, "Amine").get("/api/queue/next")
        assert response.status_code == 200
        assert len(response.json()["items"]) == 6

    def test_a_named_browser_labels_and_it_is_attributed(self, app):
        client = named(app, "Sarra")
        client.get("/api/queue/next")
        assert client.post("/api/label", json=LABEL).status_code == 200
        assert client.get("/api/stats").json()["reviewers"][0]["reviewer"] == "Sarra"

    def test_nothing_is_ever_written_under_the_fallback_name(self, app, tmp_path):
        """The `reviewer-4f2a1c` fallback still exists for read-only views. No path may
        put it on a label."""
        client = anonymous(app)
        assert client.get("/api/me").json()["reviewer"].startswith("reviewer-")
        client.post("/api/label", json=LABEL)
        client.post("/api/clusters/c1/split")

        db = StateDB(tmp_path / "state.sqlite")
        labels = db.load_labels()
        db.close()
        assert labels == {}


class TestLosingTheName:
    def test_clearing_only_the_name_cookie_locks_reviewing_again(self, app):
        """The exact mid-session case: session cookie survives, name cookie expires."""
        client = named(app, "Youssef")
        assert client.get("/api/queue/next").status_code == 200

        client.cookies.delete(NAME_COOKIE)

        assert client.get("/api/queue/next").status_code == NAME_REQUIRED

    def test_re_entering_the_name_restores_the_same_batch(self, app):
        """The lease is keyed on the session id, so a name round-trip must not lose it."""
        client = named(app, "Mariem")
        first = [i["pair_id"] for i in client.get("/api/queue/next").json()["items"]]

        client.cookies.delete(NAME_COOKIE)
        client.post("/api/me", json={"reviewer": "Mariem"})

        assert [i["pair_id"] for i in client.get("/api/queue/next").json()["items"]] == first

    def test_work_already_saved_survives_losing_the_name(self, app):
        client = named(app, "Karim")
        client.get("/api/queue/next")
        client.post("/api/label", json=LABEL)

        client.cookies.delete(NAME_COOKIE)

        assert client.get("/api/stats").json()["reviewers"][0]["reviewer"] == "Karim"


class TestNameValidation:
    @pytest.mark.parametrize("bad", ["", "   ", "a", "!!", "\n\t", "x" * 33])
    def test_junk_is_refused_so_the_gate_cannot_be_passed_with_nothing(self, app, bad):
        client = anonymous(app)
        assert client.post("/api/me", json={"reviewer": bad}).status_code == 400
        assert client.get("/api/queue/next").status_code == NAME_REQUIRED

    @pytest.mark.parametrize("good", ["Amine", "Amine B.", "o'connor", "jean-luc", "A1"])
    def test_real_names_are_accepted(self, app, good):
        client = anonymous(app)
        assert client.post("/api/me", json={"reviewer": good}).status_code == 200
        assert client.get("/api/queue/next").status_code == 200

    def test_whitespace_is_collapsed_not_rejected(self):
        assert normalise_name("  Amine   B.  ") == "Amine B."

    def test_a_name_that_normalises_to_nothing_does_not_count_as_named(self):
        class Req:
            cookies = {"matcher_session": "a" * 16, NAME_COOKIE: "   "}

        identity = Identity.of(Req())
        assert identity.named is False
        assert identity.name.startswith("reviewer-")


class TestTwoPeopleSameName:
    def test_they_still_get_disjoint_work(self, app):
        """The name is a label, not a lane. Reservations key on the session id."""
        one = named(app, "Ahmed")
        two = named(app, "Ahmed")

        a = {i["pair_id"] for i in one.get("/api/queue/next").json()["items"]}
        b = {i["pair_id"] for i in two.get("/api/queue/next").json()["items"]}

        assert a and not (a & b)

    def test_one_cannot_undo_the_others_decision(self, app):
        one = named(app, "Ahmed")
        two = named(app, "Ahmed")
        one.get("/api/queue/next")
        one.post("/api/label", json=LABEL)

        assert two.delete("/api/label/p0||q0").status_code == 403


class TestClaimingEarlierWork:
    """Two people already labelled before the gate existed and are on record as
    "reviewer-4d20cd". Their session ids are unchanged, so naming themselves should
    recover the attribution rather than leaving it stranded."""

    def test_naming_yourself_claims_what_you_already_decided(self, app, tmp_path):
        client = anonymous(app)
        # Simulate a pre-gate decision: same browser, no name at the time.
        db = StateDB(tmp_path / "state.sqlite")
        session_id = client.get("/api/me").json()["reviewer_id"]
        db.save_label("p0||q0", "p0", "q0", "exact_match", "", f"reviewer-{session_id[:6]}", session_id)
        db.close()

        response = client.post("/api/me", json={"reviewer": "Wala"})

        assert response.json()["claimed"] == 1
        assert client.get("/api/stats").json()["reviewers"][0]["reviewer"] == "Wala"

    def test_correcting_your_name_does_not_split_you_in_two(self, app):
        client = named(app, "amine")
        client.get("/api/queue/next")
        client.post("/api/label", json=LABEL)

        client.post("/api/me", json={"reviewer": "Amine B."})

        leaderboard = client.get("/api/stats").json()["reviewers"]
        assert [(r["reviewer"], r["n"]) for r in leaderboard] == [("Amine B.", 1)]

    def test_somebody_elses_work_is_not_claimed(self, app):
        one = named(app, "Amine")
        one.get("/api/queue/next")
        one.post("/api/label", json=LABEL)
        two = anonymous(app)

        assert two.post("/api/me", json={"reviewer": "Sarra"}).json()["claimed"] == 0
        leaderboard = one.get("/api/stats").json()["reviewers"]
        assert [(r["reviewer"], r["n"]) for r in leaderboard] == [("Amine", 1)]

    def test_a_cluster_split_keeps_its_marker(self, app, tmp_path):
        """Splits are recorded as "<name>:split" so bulk actions stay distinguishable
        from considered ones; a rename must not flatten that away."""
        client = anonymous(app)
        session_id = client.get("/api/me").json()["reviewer_id"]
        db = StateDB(tmp_path / "state.sqlite")
        db.save_label("p1||q1", "p1", "q1", "reject", "cluster split: c1",
                      f"reviewer-{session_id[:6]}:split", session_id)
        db.close()

        client.post("/api/me", json={"reviewer": "Karim"})

        assert client.get("/api/stats").json()["reviewers"][0]["reviewer"] == "Karim:split"

    def test_the_decision_itself_is_untouched(self, app, tmp_path):
        client = anonymous(app)
        session_id = client.get("/api/me").json()["reviewer_id"]
        db = StateDB(tmp_path / "state.sqlite")
        db.save_label("p2||q2", "p2", "q2", "same_family", "close", "reviewer-x", session_id)
        db.close()

        client.post("/api/me", json={"reviewer": "Ines"})

        db = StateDB(tmp_path / "state.sqlite")
        row = db.load_labels()["p2||q2"]
        db.close()
        assert row["decision"] == "same_family" and row["reason"] == "close"
