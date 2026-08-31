"""Tier router: order, 429 cooldowns, circuit breaker, Go quotas, budget stop."""

import time

import pytest

from matcher.ai.tiers import BudgetExceeded, ModelRouter, NoModelAvailable
from matcher.config import AIConfig


def make_config(**overrides):
    base = {
        "tiers": {
            "go": ["go-model"],
            "free": ["free-model-1", "free-model-2"],
            "go_paid": ["go-model"],
            "paid": ["paid-cheap", "paid-mid"],
        },
        "go_quotas": {"go-model": {"requests": 2, "window_hours": 5}},
        "prices": {
            "paid-cheap": {"input": 0.05, "output": 0.40},
            "paid-mid": {"input": 0.20, "output": 1.20},
        },
        "cooldown_seconds": 0.2,
        "circuit_breaker_failures": 2,
    }
    base.update(overrides)
    return AIConfig(**base)


class FakeDB:
    def __init__(self):
        self.windows = {}
        self.ledger = []

    def total_spend(self):
        return sum(entry[-2] for entry in self.ledger) if self.ledger else 0.0

    def take_window_slot(self, model, max_requests, window_seconds):
        start, count = self.windows.get(model, (time.time(), 0))
        if time.time() - start >= window_seconds:
            self.windows[model] = (time.time(), 1)
            return True
        if count >= max_requests:
            return False
        self.windows[model] = (start, count + 1)
        return True

    def add_ledger_entry(self, run_id, model, tier, requests, input_tokens, output_tokens, cost, note=None):
        self.ledger.append((run_id, model, tier, requests, input_tokens, output_tokens, cost, note))


def test_go_tier_first():
    """Strict user-mandated order: Go subscription quota before everything else."""
    router = ModelRouter(make_config(), FakeDB(), budget_usd=20.0)
    picked = router.pick()
    assert picked.name == "go-model" and picked.tier == "go"


def test_go_endpoint_base_url():
    config = make_config()
    router = ModelRouter(config, FakeDB(), budget_usd=20.0)
    by_tier = {m.tier: m for m in router.models}
    assert by_tier["go"].base_url == config.go_base_url
    assert by_tier["go_paid"].base_url == config.go_base_url
    assert by_tier["free"].base_url == config.base_url
    assert by_tier["paid"].base_url == config.base_url


def test_429_benches_model_and_reroutes():
    config = make_config(tiers={"free": ["free-model-1", "free-model-2"]})
    router = ModelRouter(config, FakeDB(), budget_usd=20.0)
    first = router.pick()
    router.report_rate_limited(first)
    second = router.pick()
    assert second.name == "free-model-2"
    time.sleep(0.25)
    assert router.pick().name == "free-model-1"  # cooldown expired


def test_circuit_breaker_disables_model():
    router = ModelRouter(make_config(), FakeDB(), budget_usd=20.0)
    first = router.pick()
    router.report_failure(first)
    router.report_failure(first)
    assert first.disabled
    time.sleep(0.35)
    assert router.pick().name != first.name


def test_circuit_breaker_rearms_after_the_bench_expires(monkeypatch):
    """A tripped breaker must be a long cooldown, not a tombstone.

    A run spanning days outlives any transient endpoint outage, so a model that was
    benched has to come back on its own; otherwise every later pair silently falls
    through to human review.
    """
    monkeypatch.setattr("matcher.ai.tiers.MAX_COOLDOWN", 0.3)
    router = ModelRouter(make_config(tiers={"free": ["only-model"]}), FakeDB(), budget_usd=20.0)
    model = router.pick()
    router.report_failure(model)
    router.report_failure(model)
    assert model.disabled and model.breaker_trips == 1
    with pytest.raises(NoModelAvailable):
        router.pick()

    time.sleep(0.35)
    assert not model.disabled
    assert router.pick().name == "only-model"
    # Re-armed with a clean slate: it takes another full run of failures to trip.
    router.report_failure(model)
    assert not model.disabled


def test_go_quota_window_falls_to_free():
    router = ModelRouter(make_config(), FakeDB(), budget_usd=20.0)
    assert router.pick().tier == "go"
    assert router.pick().tier == "go"
    # Quota of 2 exhausted -> falls through to the free tier.
    assert router.pick().name == "free-model-1"


def test_go_paid_before_zen_paid():
    config = make_config(tiers={"go_paid": ["go-model"], "paid": ["paid-cheap"]})
    router = ModelRouter(config, FakeDB(), budget_usd=20.0)
    picked = router.pick()
    assert picked.tier == "go_paid" and picked.base_url == config.go_base_url


def test_paid_cost_accrues_and_budget_stops():
    config = make_config(tiers={"paid": ["paid-cheap"]})
    db = FakeDB()
    router = ModelRouter(config, db, budget_usd=0.0001)
    model = router.pick()
    cost = router.report_success(model, input_tokens=1_000_000, output_tokens=0)
    assert cost == pytest.approx(0.05)
    with pytest.raises(BudgetExceeded):
        router.pick()


def test_all_models_cooling_raises_wait():
    config = make_config(tiers={"free": ["free-model-1"], "go": [], "paid": []})
    router = ModelRouter(config, FakeDB(), budget_usd=20.0)
    router.report_rate_limited(router.pick(), retry_after=5.0)
    with pytest.raises(NoModelAvailable) as info:
        router.pick()
    assert 0 < info.value.wait_seconds <= 5.0


def test_free_success_costs_nothing():
    db = FakeDB()
    router = ModelRouter(make_config(), db, budget_usd=20.0)
    model = router.pick()
    cost = router.report_success(model, 500_000, 500_000)
    assert cost == 0.0
    assert router.spent_usd == 0.0


def test_discovery_filters_unknown_models():
    router = ModelRouter(
        make_config(),
        FakeDB(),
        budget_usd=20.0,
        zen_discovered={"free-model-2", "paid-cheap"},
        go_discovered=set(),
    )
    names = {m.name for m in router.models}
    assert names == {"free-model-2", "paid-cheap"}


def test_per_endpoint_discovery_filters_correctly():
    """Go models are only included if discovered on the Go endpoint;
    Zen models only if discovered on the Zen endpoint."""
    router = ModelRouter(
        make_config(),
        FakeDB(),
        budget_usd=20.0,
        zen_discovered={"free-model-2", "paid-cheap"},
        go_discovered={"go-model"},
    )
    names = {m.name for m in router.models}
    assert names == {"go-model", "free-model-2", "paid-cheap"}
    tiers = {m.name: m.tier for m in router.models}
    assert tiers["go-model"] in ("go", "go_paid")
    assert tiers["free-model-2"] == "free"
    assert tiers["paid-cheap"] == "paid"
