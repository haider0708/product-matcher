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
                "enum": [
                    "exact_match",
                    "same_family",
                    "related_accessory_or_compatible",
                    "reject",
                    "needs_human",
                    "needs_review",
                ],
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "matched_attributes": {"type": "array", "items": {"type": "string"}},
            "conflicts": {"type": "array", "items": {"type": "string"}},
            "variant_differences": {"type": "array", "items": {"type": "string"}},
            "reason": {"type": "string"},
            "recommended_human_action": {
                "type": "string",
                "enum": [
                    "accept_exact",
                    "same_family",
                    "related",
                    "reject",
                    "skip",
                    "needs_research",
                ],
            },
        },
        "required": [
            "relationship_type",
            "confidence",
            "matched_attributes",
            "conflicts",
            "variant_differences",
            "reason",
            "recommended_human_action",
        ],
    },
}

PAIR_JUDGEMENT_BATCH_SCHEMA = {
    "name": "product_pair_judgement_batch",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "pair_key": {"type": "string"},
                        **PAIR_JUDGEMENT_SCHEMA["schema"]["properties"],
                    },
                    "required": [
                        "pair_key",
                        *PAIR_JUDGEMENT_SCHEMA["schema"]["required"],
                    ],
                },
            }
        },
        "required": ["items"],
    },
}

PRODUCT_PROFILE_SCHEMA = {
    "name": "retail_product_profile",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "canonical_brand": {"type": "string"},
            "product_kind": {"type": "string"},
            "product_family": {"type": "string"},
            "normalized_model_reference": {"type": "string"},
            "model_tokens": {"type": "array", "items": {"type": "string"}},
            "variant_facts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "value": {"type": "string"},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "raw_text": {"type": "string"},
                    },
                    "required": ["name", "value", "confidence", "raw_text"],
                },
            },
            "identifiers": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "type": {"type": "string"},
                        "value": {"type": "string"},
                        "reliability": {
                            "type": "string",
                            "enum": ["primary", "corroborating", "weak", "unsafe"],
                        },
                    },
                    "required": ["type", "value", "reliability"],
                },
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "canonical_brand",
            "product_kind",
            "product_family",
            "normalized_model_reference",
            "model_tokens",
            "variant_facts",
            "identifiers",
            "confidence",
            "warnings",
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
class StructuredAIResult:
    payload: dict
    latency_ms: int
    usage: dict = field(default_factory=dict)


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
    endpoint = (
        aipilot_endpoint
        or env.get("AZURE_OPENAI_ENDPOINT")
        or endpoint_from_resource_name(env.get("AZURE_RESOURCE_NAME"))
    )
    use_openai_base_url = is_openai_compatible_base_url(aipilot_endpoint)
    default_deployments = default_deployments_for_env(env, use_openai_base_url)
    deployments = parse_deployments(
        env.get("AZURE_OPENAI_DEPLOYMENTS_JSON"), default=default_deployments
    )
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
    defaults = (
        AIPILOT_OPENAI_COMPATIBLE_DEPLOYMENTS
        if use_openai_base_url
        else DEFAULT_AZURE_DEPLOYMENTS
    )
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

    if value.get("relationship_type") not in {
        "exact_match",
        "same_family",
        "related_accessory_or_compatible",
        "reject",
        "needs_human",
        "needs_review",
    }:
        errors.append("relationship_type is invalid")

    confidence = value.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        errors.append("confidence must be a number between 0 and 1")

    for key in ["matched_attributes", "conflicts", "variant_differences"]:
        if key in value and not is_string_list(value.get(key)):
            errors.append(f"{key} must be a list of strings")

    if "reason" in value and not isinstance(value.get("reason"), str):
        errors.append("reason must be a string")

    if value.get("recommended_human_action") not in {
        "accept_exact",
        "same_family",
        "related",
        "reject",
        "skip",
        "needs_research",
    }:
        errors.append("recommended_human_action is invalid")

    extra_keys = set(value) - set(required)
    if extra_keys:
        errors.append("unexpected keys: " + ", ".join(sorted(extra_keys)))

    return not errors, errors


def validate_pair_judgement_batch(value, expected_pair_keys=None):
    if not isinstance(value, dict):
        return False, ["batch judgement must be an object"]
    items = value.get("items")
    if not isinstance(items, list):
        return False, ["items must be a list"]
    errors = []
    seen = set()
    expected = set(expected_pair_keys or [])
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"items[{index}] must be an object")
            continue
        pair_key = item.get("pair_key")
        if not isinstance(pair_key, str) or not pair_key:
            errors.append(f"items[{index}].pair_key is required")
            continue
        if pair_key in seen:
            errors.append(f"duplicate pair_key {pair_key}")
        seen.add(pair_key)
        valid, item_errors = validate_pair_judgement(
            {k: v for k, v in item.items() if k != "pair_key"}
        )
        errors.extend(f"{pair_key}: {message}" for message in item_errors)
    if expected and seen != expected:
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        if missing:
            errors.append("missing pair_keys: " + ", ".join(missing[:5]))
        if extra:
            errors.append("unexpected pair_keys: " + ", ".join(extra[:5]))
    extra_keys = set(value) - {"items"}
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
            raise RuntimeError(
                "AZURE_OPENAI_API_KEY is required when AI review assist is enabled"
            )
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
                    max_retries=0,
                )
            else:
                self.client = AzureOpenAI(
                    azure_endpoint=self.config.endpoint,
                    api_key=self.config.api_key,
                    api_version=self.config.api_version,
                    timeout=self.timeout,
                    max_retries=0,
                )
        return self.client

    def create_judgement(
        self, *, deployment, effort, system_prompt, user_payload, schema
    ):
        result = self.create_structured(
            deployment=deployment,
            effort=effort,
            system_prompt=system_prompt,
            user_payload=user_payload,
            schema=schema,
        )
        return result.payload, result.latency_ms

    def create_structured(
        self, *, deployment, effort, system_prompt, user_payload, schema
    ):
        start = time.perf_counter()
        response = None
        if self.config.use_openai_base_url:
            response = self._create_chat_structured(
                deployment=deployment,
                effort=effort,
                system_prompt=system_prompt,
                user_payload=user_payload,
                schema=schema,
            )
            content = response.choices[0].message.content
            latency_ms = int((time.perf_counter() - start) * 1000)
            return StructuredAIResult(
                json.loads(content), latency_ms, extract_usage(response)
            )
        try:
            response = self._create_responses_structured(
                deployment=deployment,
                effort=effort,
                system_prompt=system_prompt,
                user_payload=user_payload,
                schema=schema,
            )
            content = extract_response_text(response)
        except AttributeError:
            response = self._create_chat_structured(
                deployment=deployment,
                effort=effort,
                system_prompt=system_prompt,
                user_payload=user_payload,
                schema=schema,
            )
            content = response.choices[0].message.content
        except Exception as exc:
            if is_unsupported_effort_error(exc, effort):
                raise UnsupportedReasoningEffort(str(exc)) from exc
            if is_responses_unavailable_error(exc):
                response = self._create_chat_structured(
                    deployment=deployment,
                    effort=effort,
                    system_prompt=system_prompt,
                    user_payload=user_payload,
                    schema=schema,
                )
                content = response.choices[0].message.content
            else:
                raise
        latency_ms = int((time.perf_counter() - start) * 1000)
        return StructuredAIResult(
            json.loads(content), latency_ms, extract_usage(response)
        )

    def _create_responses_structured(
        self, *, deployment, effort, system_prompt, user_payload, schema
    ):
        return self._client().responses.create(
            model=deployment,
            input=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(user_payload, ensure_ascii=False),
                },
            ],
            reasoning={"effort": effort},
            text={"format": response_text_format(schema)},
            timeout=self.timeout,
        )

    def _create_chat_structured(
        self, *, deployment, effort, system_prompt, user_payload, schema
    ):
        try:
            return self._client().chat.completions.create(
                model=deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(user_payload, ensure_ascii=False),
                    },
                ],
                reasoning_effort=effort,
                response_format={"type": "json_schema", "json_schema": schema},
                timeout=self.timeout,
            )
        except Exception as exc:
            if is_unsupported_effort_error(exc, effort):
                raise UnsupportedReasoningEffort(str(exc)) from exc
            raise

    def _create_chat_judgement(
        self, *, deployment, effort, system_prompt, user_payload, schema
    ):
        return (
            self._create_chat_structured(
                deployment=deployment,
                effort=effort,
                system_prompt=system_prompt,
                user_payload=user_payload,
                schema=schema,
            )
            .choices[0]
            .message.content
        )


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


def extract_usage(response):
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if isinstance(usage, dict):
        raw = dict(usage)
    elif hasattr(usage, "model_dump"):
        raw = usage.model_dump()
    elif hasattr(usage, "to_dict"):
        raw = usage.to_dict()
    else:
        raw = {
            name: getattr(usage, name)
            for name in [
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "prompt_tokens",
                "completion_tokens",
            ]
            if hasattr(usage, name)
        }
    input_tokens = int(raw.get("input_tokens") or raw.get("prompt_tokens") or 0)
    output_tokens = int(raw.get("output_tokens") or raw.get("completion_tokens") or 0)
    total_tokens = int(raw.get("total_tokens") or (input_tokens + output_tokens) or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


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
            concurrency
            if concurrency is not None
            else os.environ.get("PRODUCT_MATCHER_AI_CONCURRENCY"),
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
                enriched = enrich_review_item(
                    item, judgement, deployment, effort, latency_ms
                )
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
        raise UnsupportedReasoningEffort(
            "; ".join(errors) or "No supported reasoning effort"
        )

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
            {
                "selected_model": selected_deployment,
                "selected_reasoning_effort": None,
                "models": [],
            }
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
            enriched, failures = self._enrich_selected_reviews(
                selected_reviews, selected_model
            )
        review_live_calls = self.live_calls - benchmark_live_calls
        review_cache_hits = self.cache_hits - benchmark_cache_hits
        latencies = [item["latency_ms"] for item in enriched]
        review_attempts = len(enriched) + failures
        schema_valid_rate = (
            round(len(enriched) / review_attempts, 4) if review_attempts else 0.0
        )
        cacheable_review_attempts = review_live_calls + review_cache_hits
        summary = {
            "ai_selected_model": selected_model,
            "ai_reasoning_effort": dominant_effort(enriched)
            or benchmark.get("selected_reasoning_effort"),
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
                    print(
                        f"AI review failure {index}/{total}: {type(exc).__name__}",
                        flush=True,
                    )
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
                    print(
                        f"AI review failure {completed}/{total}: {type(exc).__name__}",
                        flush=True,
                    )
                if completed == total or completed % self.progress_every == 0:
                    print(f"AI review progress: {completed}/{total} pairs", flush=True)
        return [item for item in results if item is not None], failures


def system_prompt():
    return (
        "You are a strict ecommerce product entity-resolution review assistant. "
        "Return exact_match only when the two records describe the same sellable product. "
        "Return same_family when they share a product family but differ by variant, color, storage, "
        "bundle, SKU, or another sellable dimension. Return related_accessory_or_compatible for "
        "accessories, consumables, spare parts, ink/toner, or compatibility relations. Return needs_human for uncertainty. "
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
            "For accessories, consumables, spare parts, or compatibility, use related_accessory_or_compatible.",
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
        "variant_differences": judgement.get("variant_differences", []),
        "conflicts": sorted(set(rule_conflicts + ai_conflicts)),
        "reason": judgement["reason"],
        "recommended_human_action": judgement["recommended_human_action"],
        "model_used": deployment,
        "reasoning_effort_used": effort,
        "latency_ms": latency_ms,
    }


def normalize_cached_review_item(original_item, cached):
    cached = dict(cached)
    rule_conflicts = sorted(
        set(cached.get("rule_conflicts") or original_item.get("conflicts") or [])
    )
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
            model["latency_p95_ms"]
            if model["latency_p95_ms"] is not None
            else float("inf"),
            model["latency_p50_ms"]
            if model["latency_p50_ms"] is not None
            else float("inf"),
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
    return enriched_item.get("ai_relationship_type") == "exact_match" and bool(
        conflicts & HARD_AI_BLOCKING_CONFLICTS
    )


def has_strong_same_sku_evidence(item):
    evidence = item.get("evidence") or {}
    left_sku = str(evidence.get("left_sku") or "").strip()
    right_sku = str(evidence.get("right_sku") or "").strip()
    left_brand = str(evidence.get("left_brand") or "").strip()
    right_brand = str(evidence.get("right_brand") or "").strip()
    left_sku_trust = str(evidence.get("left_sku_trust") or "").strip()
    right_sku_trust = str(evidence.get("right_sku_trust") or "").strip()
    return bool(
        left_sku
        and left_sku == right_sku
        and left_brand
        and left_brand == right_brand
        and left_sku_trust == "trusted"
        and right_sku_trust == "trusted"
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


class InvalidAIProfile(RuntimeError):
    def __init__(self, errors):
        super().__init__("Invalid AI product profile: " + "; ".join(errors))
        self.errors = errors


class AzureMaximumAI:
    """Azure-backed product profiler and pair adjudicator for maximum mode."""

    def __init__(
        self,
        config=None,
        transport=None,
        efforts=("xhigh", "high"),
        model=None,
        benchmark_sample_size=8,
    ):
        self.config = config or load_azure_ai_config()
        self.transport = transport or AzureOpenAITransport(self.config)
        self.efforts = tuple(efforts)
        self.model = model or (
            self.config.deployments[0] if self.config.deployments else ""
        )
        self.reasoning_effort = self.efforts[0] if self.efforts else "high"
        self.benchmark_sample_size = benchmark_sample_size
        self.benchmark_results = {
            "selected_model": self.model,
            "selected_reasoning_effort": self.reasoning_effort,
            "sample_size": 0,
            "models": [],
        }

    def benchmark_products(self, products, sample_size=None):
        sample = stratified_product_sample(
            products, sample_size or self.benchmark_sample_size
        )
        deployments = list(self.config.deployments or [self.model])
        model_results = []
        if not sample:
            self.benchmark_results = {
                "selected_model": self.model,
                "selected_reasoning_effort": self.reasoning_effort,
                "sample_size": 0,
                "models": [],
            }
            return self.benchmark_results

        for deployment in deployments:
            print(
                f"AI benchmark: testing {deployment} on {len(sample)} product profiles",
                flush=True,
            )
            latencies = []
            valid_count = 0
            failures = 0
            effort_counts = {}
            errors = []
            for product in sample:
                try:
                    profile = self._profile_with_benchmark_retries(product, deployment)
                    valid_count += 1
                    latencies.append(int(profile.get("latency_ms") or 0))
                    effort = profile.get("reasoning_effort_used")
                    if effort:
                        effort_counts[effort] = effort_counts.get(effort, 0) + 1
                except Exception as exc:
                    failures += 1
                    errors.append(type(exc).__name__)
                    break
            total = len(sample)
            dominant = dominant_effort_from_counts(effort_counts)
            eligible = bool(
                total
                and valid_count == total
                and failures == 0
                and dominant in {"xhigh", "high"}
            )
            model_results.append(
                {
                    "deployment": deployment,
                    "eligible": eligible,
                    "schema_valid_rate": round(valid_count / total, 4)
                    if total
                    else 0.0,
                    "failures": failures,
                    "sample_size": total,
                    "reasoning_effort": dominant,
                    "latency_p50_ms": percentile(latencies, 50) if latencies else None,
                    "latency_p95_ms": percentile(latencies, 95) if latencies else None,
                    "errors": errors,
                }
            )
            print(
                f"AI benchmark: {deployment} valid={valid_count}/{total} failures={failures} "
                f"effort={dominant or 'none'}",
                flush=True,
            )

        eligible_models = [item for item in model_results if item["eligible"]]
        selected = min(
            eligible_models,
            key=lambda item: (
                item["latency_p95_ms"]
                if item["latency_p95_ms"] is not None
                else float("inf"),
                item["latency_p50_ms"]
                if item["latency_p50_ms"] is not None
                else float("inf"),
            ),
            default=None,
        )
        if not selected:
            self.benchmark_results = {
                "selected_model": None,
                "selected_reasoning_effort": None,
                "sample_size": len(sample),
                "models": model_results,
            }
            raise RuntimeError(
                "No Azure deployment passed product profile schema and reasoning-effort gates"
            )

        self.model = selected["deployment"]
        self.reasoning_effort = selected["reasoning_effort"]
        self.benchmark_results = {
            "selected_model": self.model,
            "selected_reasoning_effort": self.reasoning_effort,
            "sample_size": len(sample),
            "models": model_results,
        }
        return self.benchmark_results

    def profile_product(self, product):
        return self._profile_with_deployment(product, self.model)

    def judge_pair(self, item):
        result = self._call_structured(
            deployment=self.model,
            system_prompt=maximum_pair_system_prompt(),
            user_payload=maximum_pair_prompt_payload(item),
            schema=PAIR_JUDGEMENT_SCHEMA,
            validator=validate_pair_judgement,
            error_class=InvalidAIJudgement,
        )
        return result

    def judge_pairs(self, items):
        items = list(items)
        if not items:
            return []
        pair_keys = [
            item.get("pair_key") or pair_key_from_review_item(item) for item in items
        ]
        result = self._call_structured(
            deployment=self.model,
            system_prompt=maximum_pair_system_prompt(),
            user_payload=maximum_pair_batch_prompt_payload(items),
            schema=PAIR_JUDGEMENT_BATCH_SCHEMA,
            validator=lambda value: validate_pair_judgement_batch(value, pair_keys),
            error_class=InvalidAIJudgement,
        )
        request_id = sha256_json(
            {
                "model": result.get("model_used"),
                "effort": result.get("reasoning_effort_used"),
                "pair_keys": pair_keys,
            }
        )
        usage_parts = split_usage(result.get("usage") or {}, len(items))
        latency_parts = split_integer(int(result.get("latency_ms") or 0), len(items))
        by_key = {item["pair_key"]: item for item in result.get("items", [])}
        judgements = []
        for index, pair_key in enumerate(pair_keys):
            judgement = dict(by_key[pair_key])
            judgement.pop("pair_key", None)
            judgement["usage"] = usage_parts[index]
            judgement["latency_ms"] = latency_parts[index]
            judgement["model_used"] = result.get("model_used", self.model)
            judgement["reasoning_effort_used"] = result.get(
                "reasoning_effort_used", self.reasoning_effort
            )
            judgement["api_request_id"] = request_id
            judgements.append(judgement)
        return judgements

    def _profile_with_deployment(self, product, deployment):
        return self._call_structured(
            deployment=deployment,
            system_prompt=product_profile_system_prompt(),
            user_payload=product_profile_payload(product),
            schema=PRODUCT_PROFILE_SCHEMA,
            validator=validate_product_profile,
            error_class=InvalidAIProfile,
        )

    def _profile_with_benchmark_retries(self, product, deployment, attempts=3):
        last_error = None
        for attempt in range(max(1, attempts)):
            try:
                return self._profile_with_deployment(product, deployment)
            except Exception as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    break
                time.sleep(0.5 * (attempt + 1))
        raise last_error

    def _call_structured(
        self, *, deployment, system_prompt, user_payload, schema, validator, error_class
    ):
        errors = []
        for effort in self.efforts:
            for attempt in range(3):
                try:
                    result = self.transport.create_structured(
                        deployment=deployment,
                        effort=effort,
                        system_prompt=system_prompt,
                        user_payload=user_payload,
                        schema=schema,
                    )
                    valid, validation_errors = validator(result.payload)
                    if not valid:
                        raise error_class(validation_errors)
                    payload = dict(result.payload)
                    payload["usage"] = result.usage
                    payload["latency_ms"] = result.latency_ms
                    payload["model_used"] = deployment
                    payload["reasoning_effort_used"] = effort
                    self.reasoning_effort = effort
                    return payload
                except UnsupportedReasoningEffort as exc:
                    errors.append(str(exc))
                    break
                except Exception:
                    if attempt >= 2:
                        raise
                    time.sleep(0.5 * (attempt + 1))
        if errors:
            raise UnsupportedReasoningEffort("; ".join(errors))
        raise RuntimeError(
            "Azure structured call failed before receiving a parseable response"
        )


def validate_product_profile(value):
    errors = []
    if not isinstance(value, dict):
        return False, ["profile must be an object"]

    required = PRODUCT_PROFILE_SCHEMA["schema"]["required"]
    for key in required:
        if key not in value:
            errors.append(f"missing {key}")

    for key in [
        "canonical_brand",
        "product_kind",
        "product_family",
        "normalized_model_reference",
    ]:
        if key in value and not isinstance(value.get(key), str):
            errors.append(f"{key} must be a string")

    if "model_tokens" in value and not is_string_list(value.get("model_tokens")):
        errors.append("model_tokens must be a list of strings")

    if "warnings" in value and not is_string_list(value.get("warnings")):
        errors.append("warnings must be a list of strings")

    identifiers = value.get("identifiers")
    if identifiers is not None and not is_identifier_list(identifiers):
        errors.append("identifiers must be a list of typed identifier objects")

    variant_facts = value.get("variant_facts")
    if variant_facts is not None and not is_variant_fact_list(variant_facts):
        errors.append("variant_facts must be a list of fact objects")

    confidence = value.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        errors.append("confidence must be a number between 0 and 1")

    extra_keys = set(value) - set(required)
    if extra_keys:
        errors.append("unexpected keys: " + ", ".join(sorted(extra_keys)))

    return not errors, errors


def is_identifier_list(values):
    if not isinstance(values, list):
        return False
    allowed = {"primary", "corroborating", "weak", "unsafe"}
    for item in values:
        if not isinstance(item, dict):
            return False
        if set(item) != {"type", "value", "reliability"}:
            return False
        if not isinstance(item["type"], str) or not isinstance(item["value"], str):
            return False
        if item["reliability"] not in allowed:
            return False
    return True


def is_variant_fact_list(values):
    if not isinstance(values, list):
        return False
    for item in values:
        if not isinstance(item, dict):
            return False
        if set(item) != {"name", "value", "confidence", "raw_text"}:
            return False
        if not isinstance(item["name"], str) or not isinstance(item["value"], str):
            return False
        if not isinstance(item["raw_text"], str):
            return False
        if (
            not isinstance(item["confidence"], (int, float))
            or not 0 <= item["confidence"] <= 1
        ):
            return False
    return True


def product_profile_system_prompt():
    return (
        "You are a strict retail catalog normalization expert for cross-shop product matching. "
        "Extract only evidence visible in the record. Do not invent missing brand, model, capacity, "
        "compatibility, pack size, or variant facts. Normalize French/Tunisian ecommerce wording, "
        "repair obvious mojibake mentally, and keep risky identifiers marked weak or unsafe."
    )


def product_profile_payload(product):
    return {
        "task": "Create a normalized product profile for entity resolution.",
        "policy": [
            "Prefer recall in candidate discovery, but exact matching later must remain strict.",
            "A product family groups variants; exact variants require matching sellable dimensions.",
            "If a SKU belongs to a risky shop or looks generic/dirty, mark it weak or unsafe.",
            "Use empty strings or empty arrays when evidence is absent.",
        ],
        "product": {
            "stable_id": product.get("stable_id") or product.get("id"),
            "shop": product.get("shop"),
            "title": product.get("title"),
            "rescued_title": product.get("rescued_title"),
            "brand": product.get("brand"),
            "sku": product.get("sku"),
            "normalized_sku": product.get("normalized_sku"),
            "sku_trust": product.get("sku_trust"),
            "price": product.get("price"),
            "category": {
                "top": product.get("top_category"),
                "low": product.get("low_category"),
                "sub": product.get("sub_category"),
            },
            "url": product.get("url"),
            "overview": product.get("overview"),
            "specifications": product.get("specifications"),
            "existing_normalized": {
                "brand": product.get("normalized_brand"),
                "title": product.get("normalized_title"),
                "model_tokens": product.get("model_tokens"),
                "variant_facts": product.get("variant_facts"),
            },
            "merged_evidence": product.get("merged_evidence"),
        },
    }


def maximum_pair_system_prompt():
    return (
        "You are the final AI adjudicator in a professional retail product matcher. "
        "Judge whether two cross-shop records are the same exact sellable product, the same family, "
        "a reject, or still need review. Exact match requires compatible brand/product type/model and "
        "no conflicting sellable dimensions such as RAM, storage, color, size, bundle, network, GPU board, "
        "pack size, accessory compatibility, or appliance capacity. Same family is allowed for related "
        "models or variants. Risky shop SKU evidence may create candidates but is never proof by itself."
    )


def maximum_pair_prompt_payload(item):
    return {
        "task": "Adjudicate a candidate pair generated by deterministic and embedding channels.",
        "policy": [
            "Return exact_match only if the records can be merged as the same sellable product.",
            "Return same_family for variants, bundles, colors, capacities, pack sizes, or closely related models.",
            "Return needs_review when evidence is insufficient even if similarity is non-zero.",
            "Return reject for true incompatibilities.",
            "Do not use category labels as a gate; categories are display context only.",
        ],
        "candidate_evidence": {
            "decision": item.get("decision"),
            "confidence": item.get("confidence"),
            "method": item.get("method"),
            "relationship_type": item.get("relationship_type"),
            "evidence": item.get("evidence"),
            "conflicts": item.get("conflicts"),
            "pair_key": item.get("pair_key"),
        },
        "left": item.get("left_product"),
        "right": item.get("right_product"),
    }


def maximum_pair_batch_prompt_payload(items):
    return {
        "task": "Adjudicate every candidate pair in this batch. Return one item per pair_key.",
        "policy": [
            "Return exact_match only if the records can be merged as the same sellable product.",
            "Return same_family for variants, bundles, colors, capacities, pack sizes, or closely related models.",
            "Return related_accessory_or_compatible for accessories, consumables, spare parts, or compatible products.",
            "Return needs_review when evidence is insufficient even if similarity is non-zero.",
            "Return reject for true incompatibilities.",
            "Do not use category labels as a gate; categories are display context only.",
            "Preserve each input pair_key exactly once in the output.",
        ],
        "pairs": [
            {
                "pair_key": item.get("pair_key") or pair_key_from_review_item(item),
                "candidate_evidence": {
                    "decision": item.get("decision"),
                    "confidence": item.get("confidence"),
                    "method": item.get("method"),
                    "relationship_type": item.get("relationship_type"),
                    "evidence": item.get("evidence"),
                    "conflicts": item.get("conflicts"),
                },
                "left": item.get("left_product"),
                "right": item.get("right_product"),
            }
            for item in items
        ],
    }


def split_usage(usage, count):
    count = max(1, int(count or 1))
    keys = ["input_tokens", "output_tokens", "total_tokens"]
    parts = [{key: 0 for key in keys} for _index in range(count)]
    for key in keys:
        values = split_integer(int((usage or {}).get(key) or 0), count)
        for index, value in enumerate(values):
            parts[index][key] = value
    return parts


def split_integer(value, count):
    count = max(1, int(count or 1))
    base = int(value) // count
    remainder = int(value) % count
    return [base + (1 if index < remainder else 0) for index in range(count)]


def stratified_product_sample(products, sample_size):
    products = list(products)
    if len(products) <= sample_size:
        return products
    selected = []
    seen_shops = set()
    for product in products:
        shop = product.get("shop")
        if shop in seen_shops:
            continue
        selected.append(product)
        seen_shops.add(shop)
        if len(selected) >= sample_size:
            return selected
    if len(selected) < sample_size:
        selected_ids = {id(item) for item in selected}
        selected.extend(item for item in products if id(item) not in selected_ids)
    return selected[:sample_size]


# ---------------------------------------------------------------------------
# Ollama provider
# ---------------------------------------------------------------------------


@dataclass
class OllamaConfig:
    """Configuration for a local Ollama instance."""

    base_url: str = "http://localhost:11434/v1"
    model: str = "llama3.1"
    timeout: int = 180


def load_ollama_config(env=None):
    env = env or os.environ
    return OllamaConfig(
        base_url=env.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
        model=env.get("OLLAMA_MODEL", "llama3.1"),
        timeout=int(env.get("OLLAMA_TIMEOUT", "180")),
    )


class OllamaTransport:
    """OpenAI-compatible transport for Ollama.

    Tries structured output (json_schema) first; falls back to json_object mode
    with the schema embedded in the system prompt for older models.
    reasoning_effort is silently ignored - Ollama does not support it.
    """

    def __init__(self, config, timeout=None):
        self.config = config
        self.timeout = timeout or config.timeout
        self._openai_client = None

    def _client(self):
        if self._openai_client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The openai Python package is required for Ollama AI calls. "
                    "Install it with: pip install openai"
                ) from exc
            self._openai_client = OpenAI(
                base_url=self.config.base_url,
                api_key="ollama",  # Ollama ignores the key
                timeout=self.timeout,
                max_retries=0,
            )
        return self._openai_client

    def create_structured(
        self, *, deployment, effort, system_prompt, user_payload, schema
    ):
        """Call Ollama and return a StructuredAIResult.

        effort is accepted for interface compatibility but is not forwarded.
        """
        start = time.perf_counter()
        # Attempt 1: native json_schema structured output (Ollama >= 0.5 + capable model)
        try:
            response = self._client().chat.completions.create(
                model=deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(user_payload, ensure_ascii=False),
                    },
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": schema,
                },
                timeout=self.timeout,
            )
            content = response.choices[0].message.content
            latency_ms = int((time.perf_counter() - start) * 1000)
            return StructuredAIResult(
                json.loads(content), latency_ms, extract_usage(response)
            )
        except Exception:
            pass  # fall through to json_object mode

        # Attempt 2: json_object mode with schema hint in system prompt
        schema_hint = json.dumps(
            schema.get("schema", schema), ensure_ascii=False, indent=2
        )
        augmented_system = (
            system_prompt
            + "\n\nYou MUST respond with a single valid JSON object that strictly matches this schema:\n"
            + schema_hint
        )
        response = self._client().chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": augmented_system},
                {
                    "role": "user",
                    "content": json.dumps(user_payload, ensure_ascii=False),
                },
            ],
            response_format={"type": "json_object"},
            timeout=self.timeout,
        )
        content = response.choices[0].message.content
        latency_ms = int((time.perf_counter() - start) * 1000)
        return StructuredAIResult(
            json.loads(content), latency_ms, extract_usage(response)
        )

    def create_judgement(
        self, *, deployment, effort, system_prompt, user_payload, schema
    ):
        result = self.create_structured(
            deployment=deployment,
            effort=effort,
            system_prompt=system_prompt,
            user_payload=user_payload,
            schema=schema,
        )
        return result.payload, result.latency_ms


class OllamaAI:
    """Ollama-backed product profiler and pair adjudicator.

    Implements the same interface as AzureMaximumAI so the runner can use
    either provider without changes.
    """

    def __init__(
        self,
        config=None,
        transport=None,
        model=None,
        concurrency=1,
    ):
        self.config = config or load_ollama_config()
        self.model = model or self.config.model
        self.reasoning_effort = "none"  # Ollama has no reasoning effort concept
        self.transport = transport or OllamaTransport(self.config)
        self.concurrency = max(1, int(concurrency or 1))
        self.benchmark_results = {
            "selected_model": self.model,
            "selected_reasoning_effort": None,
            "sample_size": 0,
            "models": [],
        }

    # ------------------------------------------------------------------
    # Lightweight benchmark: just verify the model responds correctly
    # ------------------------------------------------------------------
    def benchmark_products(self, products, sample_size=None):
        sample = stratified_product_sample(products, sample_size or 3)
        valid_count = 0
        failures = 0
        latencies = []
        errors = []
        for product in sample:
            try:
                profile = self._profile_with_retries(product, attempts=2)
                valid_count += 1
                latencies.append(int(profile.get("latency_ms") or 0))
            except Exception as exc:
                failures += 1
                errors.append(type(exc).__name__)
        total = len(sample)
        eligible = total > 0 and failures == 0
        model_entry = {
            "deployment": self.model,
            "eligible": eligible,
            "schema_valid_rate": round(valid_count / total, 4) if total else 0.0,
            "failures": failures,
            "sample_size": total,
            "reasoning_effort": None,
            "latency_p50_ms": percentile(latencies, 50) if latencies else None,
            "latency_p95_ms": percentile(latencies, 95) if latencies else None,
            "errors": errors,
        }
        print(
            f"Ollama benchmark: {self.model} valid={valid_count}/{total} failures={failures}",
            flush=True,
        )
        if not eligible:
            self.benchmark_results = {
                "selected_model": None,
                "selected_reasoning_effort": None,
                "sample_size": total,
                "models": [model_entry],
            }
            raise RuntimeError(
                f"Ollama model '{self.model}' failed product profile schema validation. "
                "Ensure Ollama is running and the model is pulled."
            )
        self.benchmark_results = {
            "selected_model": self.model,
            "selected_reasoning_effort": None,
            "sample_size": total,
            "models": [model_entry],
        }
        return self.benchmark_results

    def profile_product(self, product):
        return self._profile_with_retries(product)

    def judge_pair(self, item):
        return self._call_structured(
            system_prompt=maximum_pair_system_prompt(),
            user_payload=maximum_pair_prompt_payload(item),
            schema=PAIR_JUDGEMENT_SCHEMA,
            validator=validate_pair_judgement,
            error_class=InvalidAIJudgement,
        )

    def judge_pairs(self, items):
        """Judge pairs individually using concurrency (Ollama handles one at a time reliably)."""
        items = list(items)
        if not items:
            return []
        if self.concurrency <= 1 or len(items) == 1:
            return [self.judge_pair(item) for item in items]
        from concurrent.futures import ThreadPoolExecutor, as_completed

        results = [None] * len(items)
        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            futures = {
                executor.submit(self.judge_pair, item): index
                for index, item in enumerate(items)
            }
            for future in as_completed(futures):
                index = futures[future]
                results[index] = future.result()
        return results

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _profile_with_retries(self, product, attempts=3):
        last_error = None
        for attempt in range(max(1, attempts)):
            try:
                return self._call_structured(
                    system_prompt=product_profile_system_prompt(),
                    user_payload=product_profile_payload(product),
                    schema=PRODUCT_PROFILE_SCHEMA,
                    validator=validate_product_profile,
                    error_class=InvalidAIProfile,
                )
            except Exception as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    time.sleep(0.5 * (attempt + 1))
        raise last_error

    def _call_structured(
        self, *, system_prompt, user_payload, schema, validator, error_class
    ):
        for attempt in range(3):
            try:
                result = self.transport.create_structured(
                    deployment=self.model,
                    effort="none",  # ignored by OllamaTransport
                    system_prompt=system_prompt,
                    user_payload=user_payload,
                    schema=schema,
                )
                valid, validation_errors = validator(result.payload)
                if not valid:
                    raise error_class(validation_errors)
                payload = dict(result.payload)
                payload["usage"] = result.usage
                payload["latency_ms"] = result.latency_ms
                payload["model_used"] = self.model
                payload["reasoning_effort_used"] = None
                return payload
            except Exception:
                if attempt >= 2:
                    raise
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError("Ollama structured call failed after retries")


# ---------------------------------------------------------------------------
# ChatGPT / direct OpenAI provider
# ---------------------------------------------------------------------------


@dataclass
class ChatGPTConfig:
    """Configuration for the direct OpenAI API (ChatGPT)."""

    api_key: str = field(repr=False, default="")
    model: str = "gpt-4o"
    timeout: int = 90
    reasoning_effort: str = "high"  # for o-series models; ignored by gpt-4o etc.


def load_chatgpt_config(env=None, model=None, api_key=None):
    env = env or os.environ
    return ChatGPTConfig(
        api_key=api_key or env.get("OPENAI_API_KEY", ""),
        model=model or env.get("OPENAI_MODEL", "gpt-4o"),
        timeout=int(env.get("OPENAI_TIMEOUT", "90")),
        reasoning_effort=env.get("OPENAI_REASONING_EFFORT", "high"),
    )


class ChatGPTTransport:
    """Direct OpenAI API transport (ChatGPT).

    Supports structured output via json_schema. Passes reasoning_effort only
    for o-series models (e.g. o1, o3); silently drops it on others.
    """

    # Models that accept the reasoning_effort parameter
    REASONING_MODELS = {"o1", "o1-mini", "o1-preview", "o3", "o3-mini", "o4-mini"}

    def __init__(self, config, timeout=None):
        self.config = config
        self.timeout = timeout or config.timeout
        self._openai_client = None

    def _client(self):
        if self._openai_client is None:
            if not self.config.api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY is required for ChatGPT AI calls. "
                    "Set it via --openai-api-key or the OPENAI_API_KEY environment variable."
                )
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The openai Python package is required for ChatGPT AI calls. "
                    "Install it with: pip install openai"
                ) from exc
            self._openai_client = OpenAI(
                api_key=self.config.api_key,
                timeout=self.timeout,
                max_retries=0,
            )
        return self._openai_client

    def _uses_reasoning(self, model):
        base = model.split("-")[0].lower() if "-" in model else model.lower()
        return base in self.REASONING_MODELS or model.lower() in self.REASONING_MODELS

    def create_structured(
        self, *, deployment, effort, system_prompt, user_payload, schema
    ):
        start = time.perf_counter()
        extra_kwargs = {}
        if effort and self._uses_reasoning(deployment):
            extra_kwargs["reasoning_effort"] = effort
        response = self._client().chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(user_payload, ensure_ascii=False),
                },
            ],
            response_format={"type": "json_schema", "json_schema": schema},
            timeout=self.timeout,
            **extra_kwargs,
        )
        content = response.choices[0].message.content
        latency_ms = int((time.perf_counter() - start) * 1000)
        return StructuredAIResult(
            json.loads(content), latency_ms, extract_usage(response)
        )

    def create_judgement(
        self, *, deployment, effort, system_prompt, user_payload, schema
    ):
        result = self.create_structured(
            deployment=deployment,
            effort=effort,
            system_prompt=system_prompt,
            user_payload=user_payload,
            schema=schema,
        )
        return result.payload, result.latency_ms


class ChatGPTAI:
    """Direct OpenAI (ChatGPT) product profiler and pair adjudicator.

    Implements the same interface as AzureMaximumAI so the runner can use
    any provider interchangeably.
    """

    def __init__(
        self,
        config=None,
        transport=None,
        model=None,
        api_key=None,
        concurrency=1,
        benchmark_sample_size=4,
    ):
        self.config = config or load_chatgpt_config(model=model, api_key=api_key)
        self.model = self.config.model
        self.reasoning_effort = self.config.reasoning_effort
        self.transport = transport or ChatGPTTransport(self.config)
        self.concurrency = max(1, int(concurrency or 1))
        self.benchmark_sample_size = benchmark_sample_size
        self.benchmark_results = {
            "selected_model": self.model,
            "selected_reasoning_effort": self.reasoning_effort,
            "sample_size": 0,
            "models": [],
        }

    # ------------------------------------------------------------------
    # Benchmark: validate the model produces correct structured output
    # ------------------------------------------------------------------
    def benchmark_products(self, products, sample_size=None):
        sample = stratified_product_sample(
            products, sample_size or self.benchmark_sample_size
        )
        valid_count = 0
        failures = 0
        latencies = []
        errors = []
        for product in sample:
            try:
                profile = self._profile_with_retries(product, attempts=2)
                valid_count += 1
                latencies.append(int(profile.get("latency_ms") or 0))
            except Exception as exc:
                failures += 1
                errors.append(type(exc).__name__)
        total = len(sample)
        eligible = total > 0 and failures == 0
        model_entry = {
            "deployment": self.model,
            "eligible": eligible,
            "schema_valid_rate": round(valid_count / total, 4) if total else 0.0,
            "failures": failures,
            "sample_size": total,
            "reasoning_effort": self.reasoning_effort,
            "latency_p50_ms": percentile(latencies, 50) if latencies else None,
            "latency_p95_ms": percentile(latencies, 95) if latencies else None,
            "errors": errors,
        }
        print(
            f"ChatGPT benchmark: {self.model} valid={valid_count}/{total} failures={failures}",
            flush=True,
        )
        if not eligible:
            self.benchmark_results = {
                "selected_model": None,
                "selected_reasoning_effort": None,
                "sample_size": total,
                "models": [model_entry],
            }
            raise RuntimeError(
                f"OpenAI model '{self.model}' failed product profile schema validation."
            )
        self.benchmark_results = {
            "selected_model": self.model,
            "selected_reasoning_effort": self.reasoning_effort,
            "sample_size": total,
            "models": [model_entry],
        }
        return self.benchmark_results

    def profile_product(self, product):
        return self._profile_with_retries(product)

    def judge_pair(self, item):
        return self._call_structured(
            system_prompt=maximum_pair_system_prompt(),
            user_payload=maximum_pair_prompt_payload(item),
            schema=PAIR_JUDGEMENT_SCHEMA,
            validator=validate_pair_judgement,
            error_class=InvalidAIJudgement,
        )

    def judge_pairs(self, items):
        """Judge a batch of pairs with concurrency."""
        items = list(items)
        if not items:
            return []
        if len(items) == 1:
            return [self.judge_pair(items[0])]
        # Prefer individual calls with concurrency for reliability
        if self.concurrency <= 1:
            return [self.judge_pair(item) for item in items]
        from concurrent.futures import ThreadPoolExecutor, as_completed

        results = [None] * len(items)
        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            futures = {
                executor.submit(self.judge_pair, item): index
                for index, item in enumerate(items)
            }
            for future in as_completed(futures):
                index = futures[future]
                results[index] = future.result()
        return results

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _profile_with_retries(self, product, attempts=3):
        last_error = None
        for attempt in range(max(1, attempts)):
            try:
                return self._call_structured(
                    system_prompt=product_profile_system_prompt(),
                    user_payload=product_profile_payload(product),
                    schema=PRODUCT_PROFILE_SCHEMA,
                    validator=validate_product_profile,
                    error_class=InvalidAIProfile,
                )
            except Exception as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    time.sleep(0.5 * (attempt + 1))
        raise last_error

    def _call_structured(
        self, *, system_prompt, user_payload, schema, validator, error_class
    ):
        for attempt in range(3):
            try:
                result = self.transport.create_structured(
                    deployment=self.model,
                    effort=self.reasoning_effort,
                    system_prompt=system_prompt,
                    user_payload=user_payload,
                    schema=schema,
                )
                valid, validation_errors = validator(result.payload)
                if not valid:
                    raise error_class(validation_errors)
                payload = dict(result.payload)
                payload["usage"] = result.usage
                payload["latency_ms"] = result.latency_ms
                payload["model_used"] = self.model
                payload["reasoning_effort_used"] = self.reasoning_effort
                return payload
            except Exception:
                if attempt >= 2:
                    raise
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError("ChatGPT structured call failed after retries")
