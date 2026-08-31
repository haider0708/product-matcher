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
MAX_COOLDOWN = 1800.0  # 30 min ceiling for a model that keeps getting rate limited


class ModelState:
    def __init__(self, name, tier, base_url=None, base_cooldown=30.0, failure_cooldown=None):
        self.name = name
        self.tier = tier
        self.base_url = base_url
        self.base_cooldown = base_cooldown
        # Transport/5xx errors are not quota problems, so they recover faster than a 429.
        self.failure_cooldown = base_cooldown if failure_cooldown is None else failure_cooldown
        self.cooldown_until = 0.0
        self.consecutive_failures = 0
        self.total_429s = 0
        self.total_failures = 0
        self.breaker_until = 0.0
        self.breaker_trips = 0
        self.requests = 0
        self.successes = 0

    @property
    def disabled(self):
        """Benched by the circuit breaker, but only until `breaker_until`.

        The breaker used to be a tombstone that lasted the whole run. On a run that
        spans days that is the wrong trade: one transient endpoint outage would send
        every remaining pair to human review long after the endpoint had healed.
        """
        return self.breaker_until > time.time()

    def adaptive_cooldown(self, base=None):
        """Exponential backoff: base * 2^(failures-1), clamped to [min_floor, MAX].

        First failure uses the base cooldown; each subsequent failure doubles it.
        """
        base = self.base_cooldown if base is None else base
        floor = min(MIN_COOLDOWN, base)
        multiplier = 2 ** max(0, self.consecutive_failures - 1)
        return min(MAX_COOLDOWN, max(floor, base * multiplier))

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
        self.cooldown_until = time.time() + self.adaptive_cooldown(self.failure_cooldown)
        if self.consecutive_failures >= circuit_breaker_failures:
            # Bench for the maximum cooldown, then re-arm with a clean slate: it takes
            # another full run of consecutive failures to trip again.
            self.breaker_trips += 1
            self.breaker_until = time.time() + MAX_COOLDOWN
            self.consecutive_failures = 0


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
                    ModelState(
                        name,
                        tier,
                        base_url=base_url,
                        base_cooldown=ai_config.cooldown_seconds,
                        failure_cooldown=getattr(ai_config, "failure_cooldown_seconds", None),
                    )
                )
        # Per-RUN spend, not lifetime. `total_spend()` sums the ledger over every run ever
        # executed, so each new run started already "having spent" everything its
        # predecessors did -- $3,204.79 of the $12,000 cap on 2026-08-30, climbing every
        # time. That guard was going to fire mid-run eventually, and a budget stop is not
        # graceful degradation: `pick()` starts refusing paid models and every remaining
        # pair falls through to human review, silently changing the results. The budget is
        # a per-run runaway guard, so it is measured per run. Lifetime spend is still
        # tracked and reported, it just no longer gates anything.
        self.spent_usd = 0.0
        self.lifetime_usd = state_db.total_spend() if state_db else 0.0

    def pick(self):
        """Return the best available ModelState, honoring tier order, cooldowns, quotas, budget."""
        now = time.time()
        shortest_wait = None
        with self._lock:
            for model in self.models:
                # A benched model is cooling, not gone, so its remaining bench time
                # counts toward the shortest wait the caller should sleep for.
                until = max(model.cooldown_until, model.breaker_until)
                if until > now:
                    wait = until - now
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
            self.lifetime_usd += cost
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
                if model.breaker_until > now:
                    status = f"benched {model.breaker_until - now:.0f}s"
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
            return {
                "models": rows,
                "spent_usd": round(self.spent_usd, 4),
                "budget_usd": self.budget_usd,
                # Reported so the ledger total stays visible; it is not what the guard reads.
                "lifetime_usd": round(self.lifetime_usd, 4),
            }
