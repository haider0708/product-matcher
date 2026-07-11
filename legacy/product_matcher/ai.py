import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .state import sha256_json, sha256_text


DEFAULT_AZURE_DEPLOYMENTS = [
    "GPT-5.3 Codex",
    "GPT-5.4 Pro",
    "GPT-5.4 secondary",
    "GPT-5.4-1",
    "GPT-OSS 120B",
    "AIPilot Kimi K2.6",
]

AIPILOT_OPENAI_COMPATIBLE_DEPLOYMENTS = [
    "gpt-5.5-1",
    "gpt-5.4-1",
    "gpt-oss-120b",
]

PAIR_JUDGEMENT_SCHEMA = {
    "name": "product_pair_judgement",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "relationship_type": {
                "type": "string",
                "enum": ["exact_match", "same_family", "reject", "needs_review"],
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "matched_attributes": {"type": "array", "items": {"type": "string"}},
            "conflicts": {"type": "array", "items": {"type": "string"}},
            "reason": {"type": "string"},
            "recommended_human_action": {
                "type": "string",
                "enum": ["accept_exact", "same_family", "reject", "skip", "needs_research"],
            },
        },
        "required": [
            "relationship_type",
            "confidence",
            "matched_attributes",
            "conflicts",
            "reason",
            "recommended_human_action",
        ],
    },
}

HARD_AI_BLOCKING_CONFLICTS = {
    "brand_conflict",
    "gpu_board_conflict",
    "gpu_conflict",
    "model_conflict",
    "network_conflict",
    "screen_size_conflict",
    "size_marker_conflict",
    "tier_conflict",
}
SAME_SKU_AI_NOISY_CONFLICTS = {"model_conflict", "tier_conflict"}


class UnsupportedReasoningEffort(RuntimeError):
    pass


class InvalidAIJudgement(RuntimeError):
    def __init__(self, errors):
        super().__init__("Invalid AI judgement: " + "; ".join(errors))
        self.errors = errors


@dataclass
class AzureAIConfig:
    endpoint: str
    api_key: str = field(repr=False)
    api_version: str = "preview"
    deployments: list = field(default_factory=lambda: list(DEFAULT_AZURE_DEPLOYMENTS))
    use_openai_base_url: bool = False


def load_azure_ai_config(env=None):
    env = env or os.environ
    aipilot_endpoint = env.get("AIPILOT_OPENAI_BASE_URL")
    endpoint = aipilot_endpoint or env.get("AZURE_OPENAI_ENDPOINT") or endpoint_from_resource_name(env.get("AZURE_RESOURCE_NAME"))
    use_openai_base_url = is_openai_compatible_base_url(aipilot_endpoint)
    default_deployments = default_deployments_for_env(env, use_openai_base_url)
    deployments = parse_deployments(env.get("AZURE_OPENAI_DEPLOYMENTS_JSON"), default=default_deployments)
    return AzureAIConfig(
        endpoint=(endpoint or "").rstrip("/"),
        api_key=env.get("AZURE_OPENAI_API_KEY", ""),
        api_version=env.get("AZURE_OPENAI_API_VERSION", "preview"),
        deployments=deployments,
        use_openai_base_url=use_openai_base_url,
    )


def endpoint_from_resource_name(resource_name):
    if not resource_name:
        return ""
    resource_name = resource_name.strip()
    if resource_name.startswith("http://") or resource_name.startswith("https://"):
        return resource_name
    return f"https://{resource_name}.openai.azure.com"


def parse_deployments(raw_value, default=None):
    if not raw_value:
        return list(default or DEFAULT_AZURE_DEPLOYMENTS)
    parsed = json.loads(raw_value)
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    if isinstance(parsed, dict):
        return [str(value) for value in parsed.values()]
    raise ValueError("AZURE_OPENAI_DEPLOYMENTS_JSON must be a JSON list or object")


def default_deployments_for_env(env, use_openai_base_url):
    defaults = AIPILOT_OPENAI_COMPATIBLE_DEPLOYMENTS if use_openai_base_url else DEFAULT_AZURE_DEPLOYMENTS
    configured = [
        env.get("AZURE_OPENAI_DEPLOYMENT"),
        env.get("OPENAI_MODEL"),
        env.get("CODEX_MODEL"),
    ]
    return unique_strings([*configured, *defaults])


def unique_strings(values):
    seen = set()
    result = []
    for value in values:
        value = str(value or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def is_openai_compatible_base_url(endpoint):
    if not endpoint:
        return False
    parsed = urlparse(endpoint)
    return bool(parsed.path and parsed.path.strip("/"))


def validate_pair_judgement(value):
    errors = []
    if not isinstance(value, dict):
        return False, ["judgement must be an object"]

    required = PAIR_JUDGEMENT_SCHEMA["schema"]["required"]
    for key in required:
        if key not in value:
            errors.append(f"missing {key}")

    if value.get("relationship_type") not in {"exact_match", "same_family", "reject", "needs_review"}:
        errors.append("relationship_type must be exact_match, same_family, reject, or needs_review")

    confidence = value.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        errors.append("confidence must be a number between 0 and 1")

    for key in ["matched_attributes", "conflicts"]:
        if key in value and not is_string_list(value.get(key)):
            errors.append(f"{key} must be a list of strings")

    if "reason" in value and not isinstance(value.get("reason"), str):
        errors.append("reason must be a string")

    if value.get("recommended_human_action") not in {
        "accept_exact",
        "same_family",
        "reject",
        "skip",
        "needs_research",
    }:
        errors.append("recommended_human_action is invalid")

    extra_keys = set(value) - set(required)
    if extra_keys:
        errors.append("unexpected keys: " + ", ".join(sorted(extra_keys)))

    return not errors, errors


def is_string_list(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


class AzureOpenAITransport:
    def __init__(self, config, timeout=90):
        self.config = config
        self.timeout = timeout
        self.client = None

    def _client(self):
        if not self.config.api_key:
            raise RuntimeError("AZURE_OPENAI_API_KEY is required when AI review assist is enabled")
        if not self.config.endpoint:
            raise RuntimeError(
                "Azure OpenAI endpoint is required. Set AIPILOT_OPENAI_BASE_URL, "
                "AZURE_OPENAI_ENDPOINT, or AZURE_RESOURCE_NAME."
            )
        if self.client is None:
            try:
                from openai import AzureOpenAI, OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The openai Python package is required when AI review assist is enabled"
                ) from exc
            if self.config.use_openai_base_url:
                self.client = OpenAI(
                    base_url=self.config.endpoint,
                    api_key=self.config.api_key,
                    timeout=self.timeout,
                )
            else:
                self.client = AzureOpenAI(
                    azure_endpoint=self.config.endpoint,
                    api_key=self.config.api_key,
                    api_version=self.config.api_version,
                    timeout=self.timeout,
                )
        return self.client

    def create_judgement(self, *, deployment, effort, system_prompt, user_payload, schema):
        start = time.perf_counter()
        try:
            content = self._create_responses_judgement(
                deployment=deployment,
                effort=effort,
                system_prompt=system_prompt,
                user_payload=user_payload,
                schema=schema,
            )
        except AttributeError:
            content = self._create_chat_judgement(
                deployment=deployment,
                effort=effort,
                system_prompt=system_prompt,
                user_payload=user_payload,
                schema=schema,
            )
        except Exception as exc:
            if is_unsupported_effort_error(exc, effort):
                raise UnsupportedReasoningEffort(str(exc)) from exc
            if is_responses_unavailable_error(exc):
                content = self._create_chat_judgement(
                    deployment=deployment,
                    effort=effort,
                    system_prompt=system_prompt,
                    user_payload=user_payload,
                    schema=schema,
                )
            else:
                raise
        latency_ms = int((time.perf_counter() - start) * 1000)
        return json.loads(content), latency_ms

    def _create_responses_judgement(self, *, deployment, effort, system_prompt, user_payload, schema):
        response = self._client().responses.create(
            model=deployment,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            reasoning={"effort": effort},
            text={"format": response_text_format(schema)},
        )
        return extract_response_text(response)

    def _create_chat_judgement(self, *, deployment, effort, system_prompt, user_payload, schema):
        try:
            response = self._client().chat.completions.create(
                model=deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                reasoning_effort=effort,
                response_format={"type": "json_schema", "json_schema": schema},
            )
        except Exception as exc:
            if is_unsupported_effort_error(exc, effort):
                raise UnsupportedReasoningEffort(str(exc)) from exc
            raise
        return response.choices[0].message.content


def response_text_format(schema):
    return {
        "type": "json_schema",
        "name": schema["name"],
        "strict": schema["strict"],
        "schema": schema["schema"],
    }


def extract_response_text(response):
    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                return text
    raise RuntimeError("Azure OpenAI response did not contain output text")


def is_unsupported_effort_error(exc, effort):
    message = str(exc).lower()
    return effort.lower() in message and (
        "unsupported" in message
        or "invalid" in message
        or "not supported" in message
        or "unrecognized" in message
    )


def is_responses_unavailable_error(exc):
    message = str(exc).lower()
    return "responses" in message and (
        "not found" in message
        or "not supported" in message
        or "unsupported" in message
        or "unknown api" in message
    )


PROMPT_VERSION = "product-review-v2"
AI_SCHEMA_VERSION = "pair-judgement-v2"


class AzureReviewAssist:
    def __init__(
        self,
        config=None,
        transport=None,
        efforts=("xhigh", "high"),
        state=None,
        refresh_cache=False,
        concurrency=None,
        progress_every=25,
    ):
        self.config = config or load_azure_ai_config()
        self.transport = transport or AzureOpenAITransport(self.config)
        self.efforts = efforts
        self.state = state
        self.refresh_cache = refresh_cache
        self.cache_hits = 0
        self.live_calls = 0
        self.cache_lock = threading.Lock()
        self.concurrency = normalize_positive_int(
            concurrency if concurrency is not None else os.environ.get("PRODUCT_MATCHER_AI_CONCURRENCY"),
            default=1,
        )
        self.progress_every = normalize_positive_int(progress_every, default=25)

    def judge_review_item(self, item, deployment):
        errors = []
        pair_key = pair_key_from_review_item(item)
        for effort in self.efforts:
            cached = None
            if self.state and not self.refresh_cache:
                with self.cache_lock:
                    cached = self.state.get_ai_cache(
                        pair_key,
                        deployment,
                        PROMPT_VERSION,
                        effort,
                        AI_SCHEMA_VERSION,
                    )
            if cached:
                cached = normalize_cached_review_item(item, cached)
                with self.cache_lock:
                    self.cache_hits += 1
                return cached
            try:
                with self.cache_lock:
                    self.live_calls += 1
                judgement, latency_ms = self.transport.create_judgement(
                    deployment=deployment,
                    effort=effort,
                    system_prompt=system_prompt(),
                    user_payload=review_prompt_payload(item),
                    schema=PAIR_JUDGEMENT_SCHEMA,
                )
                valid, validation_errors = validate_pair_judgement(judgement)
                if not valid:
                    raise InvalidAIJudgement(validation_errors)
                enriched = enrich_review_item(item, judgement, deployment, effort, latency_ms)
                if self.state:
                    with self.cache_lock:
                        self.state.set_ai_cache(
                            pair_key,
                            deployment,
                            PROMPT_VERSION,
                            effort,
                            AI_SCHEMA_VERSION,
                            enriched,
                        )
                return enriched
            except UnsupportedReasoningEffort as exc:
                errors.append(str(exc))
                continue
        raise UnsupportedReasoningEffort("; ".join(errors) or "No supported reasoning effort")

    def benchmark_reviews(self, reviews, sample_size=12):
        return benchmark_models(
            reviews,
            self,
            deployments=self.config.deployments,
            sample_size=sample_size,
        )

    def enrich_reviews(self, reviews, max_items=None, selected_deployment=None):
        self._reset_run_counters()
        reviews = list(reviews)
        benchmark = (
            {"selected_model": selected_deployment, "selected_reasoning_effort": None, "models": []}
            if selected_deployment
            else self.benchmark_reviews(reviews)
        )
        benchmark_live_calls = self.live_calls
        benchmark_cache_hits = self.cache_hits
        selected_model = benchmark.get("selected_model")
        enriched = []
        failures = 0
        if selected_model:
            selected_reviews = reviews[: max_items or len(reviews)]
            enriched, failures = self._enrich_selected_reviews(selected_reviews, selected_model)
        review_live_calls = self.live_calls - benchmark_live_calls
        review_cache_hits = self.cache_hits - benchmark_cache_hits
        latencies = [item["latency_ms"] for item in enriched]
        review_attempts = len(enriched) + failures
        schema_valid_rate = round(len(enriched) / review_attempts, 4) if review_attempts else 0.0
        cacheable_review_attempts = review_live_calls + review_cache_hits
        summary = {
            "ai_selected_model": selected_model,
            "ai_reasoning_effort": dominant_effort(enriched) or benchmark.get("selected_reasoning_effort"),
            "ai_calls": review_live_calls,
            "ai_failures": failures,
            "ai_latency_p50_ms": percentile(latencies, 50) if latencies else None,
            "ai_latency_p95_ms": percentile(latencies, 95) if latencies else None,
            "ai_schema_valid_rate": schema_valid_rate,
            "ai_cache_hits": review_cache_hits,
            "ai_cache_hit_rate": round(review_cache_hits / cacheable_review_attempts, 4)
            if cacheable_review_attempts
            else 0.0,
            "ai_benchmark_calls": benchmark_live_calls,
            "ai_benchmark_cache_hits": benchmark_cache_hits,
            "ai_concurrency": self.concurrency,
            "model_benchmark_results": benchmark,
        }
        return enriched, summary

    def _reset_run_counters(self):
        with self.cache_lock:
            self.cache_hits = 0
            self.live_calls = 0

    def _enrich_selected_reviews(self, reviews, selected_model):
        total = len(reviews)
        if total == 0:
            return [], 0
        print(
            f"AI review: judging {total} pairs with {selected_model} "
            f"(concurrency={self.concurrency})",
            flush=True,
        )
        if self.concurrency <= 1:
            enriched = []
            failures = 0
            for index, item in enumerate(reviews, start=1):
                try:
                    enriched.append(self.judge_review_item(item, selected_model))
                except Exception as exc:
                    failures += 1
                    print(f"AI review failure {index}/{total}: {type(exc).__name__}", flush=True)
                if index == total or index % self.progress_every == 0:
                    print(f"AI review progress: {index}/{total} pairs", flush=True)
            return enriched, failures

        results = [None] * total
        failures = 0
        completed = 0
        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            future_to_index = {
                executor.submit(self.judge_review_item, item, selected_model): index
                for index, item in enumerate(reviews)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                completed += 1
                try:
                    results[index] = future.result()
                except Exception as exc:
                    failures += 1
                    print(f"AI review failure {completed}/{total}: {type(exc).__name__}", flush=True)
                if completed == total or completed % self.progress_every == 0:
                    print(f"AI review progress: {completed}/{total} pairs", flush=True)
        return [item for item in results if item is not None], failures


def system_prompt():
    return (
        "You are a strict ecommerce product entity-resolution review assistant. "
        "Return exact_match only when the two records describe the same sellable product. "
        "Return same_family when they share a product family but differ by variant, color, storage, "
        "bundle, SKU, or another sellable dimension. Return needs_review for uncertainty. "
        "Return reject for incompatible brands, product types, model numbers, GPU/network variants, "
        "or other clear conflicts. Prefer high precision over recall."
    )


def review_prompt_payload(item):
    return {
        "task": "Decide whether two ecommerce product records describe the same real product.",
        "policy": [
            "Use high precision.",
            "Do not ignore conflicts produced by deterministic rules.",
            "For same-family but different SKU or variant evidence, use same_family, not exact_match.",
            "Use exact_match only when a human operator could safely merge the sellable products.",
        ],
        "current_rule_score": {
            "decision": item.get("decision"),
            "confidence": item.get("confidence"),
            "method": item.get("method"),
            "evidence": item.get("evidence"),
            "conflicts": item.get("conflicts"),
        },
        "left": item.get("left_product"),
        "right": item.get("right_product"),
    }


def enrich_review_item(item, judgement, deployment, effort, latency_ms):
    relationship_type = judgement["relationship_type"]
    rule_conflicts = sorted(set(item.get("conflicts") or []))
    ai_conflicts = sorted(set(judgement["conflicts"]))
    return {
        **item,
        "ai_decision": relationship_to_decision(relationship_type),
        "ai_relationship_type": relationship_type,
        "ai_confidence": float(judgement["confidence"]),
        "matched_attributes": judgement["matched_attributes"],
        "rule_conflicts": rule_conflicts,
        "ai_conflicts": ai_conflicts,
        "conflicts": sorted(set(rule_conflicts + ai_conflicts)),
        "reason": judgement["reason"],
        "recommended_human_action": judgement["recommended_human_action"],
        "model_used": deployment,
        "reasoning_effort_used": effort,
        "latency_ms": latency_ms,
    }


def normalize_cached_review_item(original_item, cached):
    cached = dict(cached)
    rule_conflicts = sorted(set(cached.get("rule_conflicts") or original_item.get("conflicts") or []))
    if "ai_conflicts" in cached:
        ai_conflicts = sorted(set(cached.get("ai_conflicts") or []))
    else:
        ai_conflicts = sorted(set(cached.get("conflicts") or []) - set(rule_conflicts))
    cached["rule_conflicts"] = rule_conflicts
    cached["ai_conflicts"] = ai_conflicts
    cached["conflicts"] = sorted(set(rule_conflicts + ai_conflicts))
    return cached


def relationship_to_decision(relationship_type):
    if relationship_type == "exact_match":
        return "match"
    if relationship_type == "reject":
        return "reject"
    return "review"


def pair_key_from_review_item(item):
    left_key = ai_product_cache_key(item["left_product"])
    right_key = ai_product_cache_key(item["right_product"])
    return "ai-pair:" + sha256_text("||".join(sorted([left_key, right_key])))


def ai_product_cache_key(product):
    shop = str(product.get("shop") or "").strip().lower()
    url = str(product.get("url") or "").strip()
    if url:
        return "ai-product:" + sha256_text(f"{shop}:url:{url}")
    identity = {
        "shop": shop,
        "id": product.get("id") or "",
        "title": product.get("title") or "",
        "sku": product.get("sku") or "",
        "brand": product.get("brand") or "",
        "top_category": product.get("top_category") or "",
    }
    return "ai-product:" + sha256_json(identity)


def benchmark_models(review_items, assist, deployments=None, sample_size=12):
    deployments = list(deployments or assist.config.deployments)
    sample = stratified_review_sample(review_items, sample_size)
    model_results = []
    for deployment in deployments:
        latencies = []
        valid_count = 0
        failures = 0
        policy_violations = 0
        effort_counts = {}
        for item in sample:
            try:
                enriched = assist.judge_review_item(item, deployment)
                valid_count += 1
                latencies.append(enriched["latency_ms"])
                effort_counts[enriched["reasoning_effort_used"]] = (
                    effort_counts.get(enriched["reasoning_effort_used"], 0) + 1
                )
                if violates_review_policy(item, enriched):
                    policy_violations += 1
            except Exception:
                failures += 1
        total = len(sample)
        schema_valid_rate = valid_count / total if total else 0.0
        eligible = bool(
            total
            and valid_count == total
            and failures == 0
            and policy_violations == 0
            and dominant_effort_from_counts(effort_counts) in {"xhigh", "high"}
        )
        model_results.append(
            {
                "deployment": deployment,
                "eligible": eligible,
                "schema_valid_rate": round(schema_valid_rate, 4),
                "policy_violations": policy_violations,
                "failures": failures,
                "sample_size": total,
                "reasoning_effort": dominant_effort_from_counts(effort_counts),
                "latency_p50_ms": percentile(latencies, 50) if latencies else None,
                "latency_p95_ms": percentile(latencies, 95) if latencies else None,
            }
        )

    eligible_models = [model for model in model_results if model["eligible"]]
    selected = min(
        eligible_models,
        key=lambda model: (
            model["latency_p95_ms"] if model["latency_p95_ms"] is not None else float("inf"),
            model["latency_p50_ms"] if model["latency_p50_ms"] is not None else float("inf"),
        ),
        default=None,
    )
    return {
        "selected_model": selected["deployment"] if selected else None,
        "selected_reasoning_effort": selected["reasoning_effort"] if selected else None,
        "sample_size": len(sample),
        "models": model_results,
    }


def stratified_review_sample(review_items, sample_size):
    items = list(review_items)
    if len(items) <= sample_size:
        return items
    by_signature = {}
    for item in items:
        signature = tuple(sorted(item.get("conflicts") or []))
        by_signature.setdefault(signature, item)
        if len(by_signature) >= sample_size:
            break
    selected = list(by_signature.values())
    if len(selected) < sample_size:
        selected.extend(item for item in items if item not in selected)
    return selected[:sample_size]


def violates_review_policy(original_item, enriched_item):
    conflicts = set(original_item.get("conflicts") or [])
    if has_strong_same_sku_evidence(original_item):
        conflicts -= SAME_SKU_AI_NOISY_CONFLICTS
    return enriched_item.get("ai_relationship_type") == "exact_match" and bool(conflicts & HARD_AI_BLOCKING_CONFLICTS)


def has_strong_same_sku_evidence(item):
    evidence = item.get("evidence") or {}
    left_sku = str(evidence.get("left_sku") or "").strip()
    right_sku = str(evidence.get("right_sku") or "").strip()
    left_brand = str(evidence.get("left_brand") or "").strip()
    right_brand = str(evidence.get("right_brand") or "").strip()
    return bool(
        left_sku
        and left_sku == right_sku
        and left_brand
        and left_brand == right_brand
        and evidence.get("category_compatible") is True
    )


def percentile(values, percent):
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    index = (len(values) - 1) * (percent / 100)
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    if lower == upper:
        return values[lower]
    weight = index - lower
    return int(values[lower] * (1 - weight) + values[upper] * weight)


def dominant_effort(items):
    counts = {}
    for item in items:
        effort = item.get("reasoning_effort_used")
        if effort:
            counts[effort] = counts.get(effort, 0) + 1
    return dominant_effort_from_counts(counts)


def dominant_effort_from_counts(counts):
    if not counts:
        return None
    return max(counts.items(), key=lambda item: item[1])[0]


def normalize_positive_int(value, default):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


class OpenAIPairJudge(AzureReviewAssist):
    """Backward-compatible name for the previous optional AI judge."""

    def __init__(self, model=None, max_calls=250, api_key=None):
        env = dict(os.environ)
        if api_key:
            env["AZURE_OPENAI_API_KEY"] = api_key
        if model:
            env["AZURE_OPENAI_DEPLOYMENTS_JSON"] = json.dumps([model])
        super().__init__(config=load_azure_ai_config(env))
        self.max_calls = max_calls
