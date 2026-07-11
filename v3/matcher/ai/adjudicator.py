"""AI adjudication engine: caching, batching, threading, tier routing, budget stop."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..util import sha256_text
from .client import OpenCodeClient, RateLimited, TransportError
from .prompts import SYSTEM_PROMPT, batch_user_prompt
from .schemas import PROMPT_VERSION, parse_batch_response
from .tiers import BudgetExceeded, ModelRouter, NoModelAvailable

MAX_MODEL_ATTEMPTS_PER_BATCH = 5
MAX_BATCH_WAIT_SECONDS = 60  # cap total wait per batch when all models are cooling
GLOBAL_CIRCUIT_BREAKER_THRESHOLD = 30  # consecutive no-model-available -> stop queue


class Adjudicator:
    def __init__(self, ai_config, state_db, budget_usd, run_id=None):
        self.config = ai_config
        self.db = state_db
        self.run_id = run_id
        self.client = OpenCodeClient(
            base_url=ai_config.base_url,
            api_key=ai_config.api_key,
            timeout=ai_config.request_timeout,
            max_retries=ai_config.max_retries,
            backoff_base=ai_config.backoff_base_seconds,
        )
        # Discovery per endpoint so the router never wastes a request on a model
        # that isn't available on the target endpoint.
        zen_models = set(self.client.list_models())
        go_models = set(self.client.list_models(base_url=ai_config.go_base_url))
        self.discovered_models = sorted(zen_models | go_models)
        self.router = ModelRouter(
            ai_config,
            state_db,
            budget_usd,
            zen_discovered=zen_models or None,
            go_discovered=go_models or None,
        )
        self._stats_lock = threading.Lock()
        self.stats = {
            "cache_hits": 0,
            "judged": 0,
            "failed_pairs": 0,
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "budget_exhausted": False,
        }

    def close(self):
        self.client.close()

    def judge_queue(self, ai_queue, products_by_id, progress=None):
        """Judge all pairs in the queue. Returns {pair_id: judgement}.

        Pairs that could not be judged (all models failed / budget out) are absent
        from the result; the pipeline routes them to human review.
        """
        results = {}

        cache_keys = {}
        for pair in ai_queue:
            left = products_by_id[pair["left_id"]]
            right = products_by_id[pair["right_id"]]
            key = "judge:" + sha256_text(
                "||".join(sorted([left["content_hash"], right["content_hash"]]) + [PROMPT_VERSION])
            )
            cache_keys[pair["pair_id"]] = key

        cached = self.db.ai_cache_get_many(cache_keys.values()) if self.db else {}
        pending = []
        for pair in ai_queue:
            hit = cached.get(cache_keys[pair["pair_id"]])
            if hit:
                results[pair["pair_id"]] = hit
                self.stats["cache_hits"] += 1
            else:
                pending.append(pair)

        if progress:
            progress(len(results), len(ai_queue), self.snapshot())
        if not pending:
            return results

        batch_size = max(1, self.config.batch_pairs)
        batches = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]

        stop_flag = threading.Event()
        done_count = len(results)
        total = len(ai_queue)

        def worker(batch):
            if stop_flag.is_set():
                return {}
            return self._judge_batch(batch, products_by_id, stop_flag)

        with ThreadPoolExecutor(max_workers=self.config.concurrency) as executor:
            futures = {executor.submit(worker, batch): batch for batch in batches}
            for future in as_completed(futures):
                batch = futures[future]
                try:
                    judged = future.result()
                except BudgetExceeded:
                    stop_flag.set()
                    with self._stats_lock:
                        self.stats["budget_exhausted"] = True
                    judged = {}
                cache_rows = []
                for pair in batch:
                    pid = pair["pair_id"]
                    judgement = judged.get(pid)
                    if judgement:
                        results[pid] = judgement
                        cache_rows.append(
                            (cache_keys[pid], pid, judgement.get("model", "?"), PROMPT_VERSION, judgement)
                        )
                    else:
                        with self._stats_lock:
                            self.stats["failed_pairs"] += 1
                if cache_rows and self.db:
                    self.db.ai_cache_set_many(cache_rows)
                done_count += len(batch)
                if progress:
                    progress(min(done_count, total), total, self.snapshot())

        return results

    def _judge_batch(self, batch, products_by_id, stop_flag):
        expected = [pair["pair_id"] for pair in batch]
        user_prompt = batch_user_prompt(batch, products_by_id)
        judged = {}
        remaining = list(batch)
        total_waited = 0.0
        no_model_streak = 0

        for _attempt in range(MAX_MODEL_ATTEMPTS_PER_BATCH):
            if stop_flag.is_set() or not remaining:
                break
            try:
                model = self.router.pick()
            except NoModelAvailable as exc:
                wait = min(exc.wait_seconds + 1, 30)
                total_waited += wait
                no_model_streak += 1
                if no_model_streak >= GLOBAL_CIRCUIT_BREAKER_THRESHOLD:
                    stop_flag.set()
                    with self._stats_lock:
                        self.stats["budget_exhausted"] = True
                    break
                if total_waited >= MAX_BATCH_WAIT_SECONDS:
                    break
                time.sleep(wait)
                continue
            except BudgetExceeded:
                stop_flag.set()
                with self._stats_lock:
                    self.stats["budget_exhausted"] = True
                break

            no_model_streak = 0
            try:
                text, usage = self.client.chat(
                    model.name, SYSTEM_PROMPT, user_prompt, base_url=model.base_url
                )
            except RateLimited as exc:
                self.router.report_rate_limited(model, exc.retry_after)
                continue
            except TransportError:
                self.router.report_failure(model)
                continue
            except Exception:
                self.router.report_failure(model)
                continue

            self.router.report_success(
                model, usage["input_tokens"], usage["output_tokens"], run_id=self.run_id
            )
            with self._stats_lock:
                self.stats["requests"] += 1
                self.stats["input_tokens"] += usage["input_tokens"]
                self.stats["output_tokens"] += usage["output_tokens"]

            parsed = parse_batch_response(text, expected)
            newly_judged = 0
            for pid, judgement in parsed.items():
                if pid not in judged:
                    judgement["model"] = model.name
                    judgement["tier"] = model.tier
                    judged[pid] = judgement
                    newly_judged += 1
            with self._stats_lock:
                self.stats["judged"] = self.stats.get("judged", 0) + newly_judged

            remaining = [pair for pair in remaining if pair["pair_id"] not in judged]
            if remaining:
                user_prompt = batch_user_prompt(remaining, products_by_id)
                expected = [pair["pair_id"] for pair in remaining]

        return judged

    def snapshot(self):
        with self._stats_lock:
            stats = dict(self.stats)
        return {**stats, "router": self.router.snapshot()}
