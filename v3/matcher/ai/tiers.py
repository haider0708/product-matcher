"""Tiered model router with adaptive rate limiting.

Strict order (user-mandated):
1. go       - Go subscription quota (ALL Go models, zen/go/v1 endpoint)
2. free     - Zen free models ($0, zen/v1 endpoint)
3. go_paid  - Go endpoint beyond quota (paid, cheapest first)
4. paid     - Zen pay-per-token (gpt-5-nano first, then cheapest)

Adaptive features:
- Exponential backoff: each consecutive 429/failure doubles the cooldown (capped)
- Auto-recovery: each success halves the failure counter, shrinking cooldown back
- Retry-After headers always honored as the minimum cooldown floor
- Global wait: when every model is cooling, returns the shortest wait (not 120s)
- Circuit breaker: after N consecutive failures a model is disabled for the run
"""

import threading
import time

TIER_ORDER = ["go", "free", "go_paid", "paid"]
PAID_TIERS = {"go_paid", "paid"}
GO_ENDPOINT_TIERS = {"go", "go_paid"}

MIN_COOLDOWN = 5.0
MAX_COOLDOWN = 600.0


class ModelState:
    def __init__(self, name, tier, base_url=None, base_cooldown=30.0):
        self.name = name
        self.tier = tier
        self.base_url = base_url
        self.base_cooldown = base_cooldown
        self.cooldown_until = 0.0
        self.consecutive_failures = 0
        self.total_429s = 0
        self.total_failures = 0
        self.disabled = False
        self.requests = 0
        self.successes = 0

    def adaptive_cooldown(self):
        """Exponential backoff: base * 2^(failures-1), clamped to [min_floor, MAX].

        First failure uses the base cooldown; each subsequent failure doubles it.
        """
        floor = min(MIN_COOLDOWN, self.base_cooldown)
        multiplier = 2 ** max(0, self.consecutive_failures - 1)
        return min(MAX_COOLDOWN, max(floor, self.base_cooldown * multiplier))

    def report_success(self):
        """Success halves the failure counter so cooldown shrinks back to normal."""
        self.consecutive_failures = max(0, self.consecutive_failures // 2)
        self.cooldown_until = 0.0
        self.successes += 1

    def report_rate_limited(self, retry_after=None):
        """429: use Retry-After as floor, exponential backoff as the cooldown."""
        self.total_429s += 1
        self.consecutive_failures += 1
        adaptive = self.adaptive_cooldown()
        cooldown = max(adaptive, retry_after or 0)
        self.cooldown_until = time.time() + min(cooldown, MAX_COOLDOWN)

    def report_failure(self, circuit_breaker_failures):
        """Transport error: shorter cooldown than 429, but still escalates."""
        self.total_failures += 1
        self.consecutive_failures += 1
        self.cooldown_until = time.time() + self.adaptive_cooldown()
        if self.consecutive_failures >= circuit_breaker_failures:
            self.disabled = True


class BudgetExceeded(RuntimeError):
    pass


class NoModelAvailable(RuntimeError):
    """All models are cooling down or disabled right now."""

    def __init__(self, wait_seconds):
        super().__init__(f"No model available; shortest cooldown ends in {wait_seconds:.0f}s")
        self.wait_seconds = wait_seconds


class ModelRouter:
    def __init__(self, ai_config, state_db, budget_usd, zen_discovered=None, go_discovered=None):
        self.config = ai_config
        self.db = state_db
        self.budget_usd = budget_usd
        self._lock = threading.Lock()
        self.models: list[ModelState] = []
        for tier in TIER_ORDER:
            base_url = ai_config.go_base_url if tier in GO_ENDPOINT_TIERS else ai_config.base_url
            tier_discovered = go_discovered if tier in GO_ENDPOINT_TIERS else zen_discovered
            for name in ai_config.tiers.get(tier, []):
                if tier_discovered is not None and name not in tier_discovered:
                    continue
                self.models.append(
                    ModelState(name, tier, base_url=base_url, base_cooldown=ai_config.cooldown_seconds)
                )
        self.spent_usd = state_db.total_spend() if state_db else 0.0

    def pick(self):
        """Return the best available ModelState, honoring tier order, cooldowns, quotas, budget."""
        now = time.time()
        shortest_wait = None
        with self._lock:
            for model in self.models:
                if model.disabled:
                    continue
                if model.cooldown_until > now:
                    wait = model.cooldown_until - now
                    shortest_wait = wait if shortest_wait is None else min(shortest_wait, wait)
                    continue
                if model.tier == "go" and not self._take_go_slot(model.name):
                    continue
                if model.tier in PAID_TIERS and self.spent_usd >= self.budget_usd:
                    continue
                return model
        if shortest_wait is not None:
            raise NoModelAvailable(shortest_wait)
        if self.spent_usd >= self.budget_usd:
            raise BudgetExceeded(
                f"Paid budget ${self.budget_usd:.2f} exhausted (spent ${self.spent_usd:.2f})"
            )
        raise NoModelAvailable(30.0)

    def _take_go_slot(self, model_name):
        quota = self.config.quota_for(model_name)
        if quota is None:
            return True
        if self.db is None:
            return True
        return self.db.take_window_slot(model_name, quota.requests, quota.window_hours * 3600)

    def report_success(self, model, input_tokens, output_tokens, run_id=None):
        price = self.config.price_for(model.name)
        cost = 0.0
        if model.tier in PAID_TIERS:
            cost = (input_tokens * price.input + output_tokens * price.output) / 1_000_000
        with self._lock:
            model.requests += 1
            model.report_success()
            self.spent_usd += cost
        if self.db:
            self.db.add_ledger_entry(run_id, model.name, model.tier, 1, input_tokens, output_tokens, cost)
        return cost

    def report_rate_limited(self, model, retry_after=None):
        with self._lock:
            model.requests += 1
            model.report_rate_limited(retry_after)

    def report_failure(self, model):
        with self._lock:
            model.requests += 1
            model.report_failure(self.config.circuit_breaker_failures)

    def snapshot(self):
        now = time.time()
        with self._lock:
            rows = []
            for model in self.models:
                status = "ok"
                if model.disabled:
                    status = "disabled"
                elif model.cooldown_until > now:
                    status = f"cooldown {model.cooldown_until - now:.0f}s"
                rows.append(
                    {
                        "model": model.name,
                        "tier": model.tier,
                        "requests": model.requests,
                        "successes": model.successes,
                        "status": status,
                        "429s": model.total_429s,
                        "failures": model.total_failures,
                    }
                )
            return {"models": rows, "spent_usd": round(self.spent_usd, 4), "budget_usd": self.budget_usd}
