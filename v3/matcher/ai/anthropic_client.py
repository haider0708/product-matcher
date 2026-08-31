"""HTTP client for the Anthropic Messages API (direct or Azure AI Foundry).

Same surface as OpenCodeClient (chat/list_models/close) so the adjudicator and
router are backend-agnostic, but speaks the native Messages API: `/messages`,
`x-api-key` + `anthropic-version` headers, a required `max_tokens`, `system` as
a top-level field, and a content-block list in the response.

Retry policy is tuned for a single-model run: transient transport and 5xx errors
retry in-call after a short delay, while a persistent 429 raises RateLimited so
the router can bench the model for a long cooldown instead of hammering it.
"""

import random
import time

import httpx

from .client import RateLimited, TransportError, _retry_after_seconds


class AnthropicClient:
    def __init__(
        self,
        base_url,
        api_key,
        timeout=150.0,
        max_retries=4,
        backoff_base=5.0,
        api_version="2023-06-01",
        max_output_tokens=4096,
        thinking="disabled",
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.max_output_tokens = max_output_tokens
        self.thinking = thinking
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=20.0, read=timeout),
            headers={
                "x-api-key": api_key,
                "anthropic-version": api_version,
                "content-type": "application/json",
            },
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
            transport=httpx.HTTPTransport(retries=2),
        )

    def close(self):
        self._client.close()

    def list_models(self, base_url=None):
        """Foundry exposes no usable model list; return [] so the router trusts config."""
        return []

    def chat(self, model, system_prompt, user_prompt, temperature=None, base_url=None):
        """One Messages call with in-call retries. Returns (text, usage_dict).

        Raises RateLimited on a persistent 429 so the router benches the model.

        temperature is omitted unless explicitly given: the newest models reject it
        ("`temperature` is deprecated for this model") with a hard 400.
        """
        endpoint = f"{(base_url or self.base_url).rstrip('/')}/messages"
        body = {
            "model": model,
            "max_tokens": self.max_output_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        # Opus 5 thinks *adaptively* unless told not to, and thinking tokens bill as
        # output ($75/M). Measured over 8 identical 24-pair batches, it fired on 3 of
        # them for 889-1639 tokens and stayed silent on the other 5 -- so the same batch
        # could cost 1x or 4x with nothing to show for it, since the verdict shape asks
        # for no reasoning anyway. Pinning it off also made the model MORE repeatable:
        # verdict self-agreement across reruns went 0.906 (adaptive) -> 0.969 (disabled),
        # and adaptive agrees with disabled (0.932) more than it agrees with itself.
        if self.thinking:
            body["thinking"] = {"type": self.thinking}
        if temperature is not None:
            body["temperature"] = temperature
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(endpoint, json=body)
            except (httpx.HTTPError, OSError) as exc:
                last_error = TransportError(f"{type(exc).__name__}: {exc}")
                self._sleep(attempt)
                continue

            if response.status_code == 429:
                retry_after = _retry_after_seconds(response)
                if attempt >= min(1, self.max_retries):
                    raise RateLimited(retry_after)
                self._sleep(attempt, floor=retry_after or 0)
                continue
            # 529 is Anthropic's "overloaded"; treat it like a transient 5xx.
            if response.status_code in (500, 502, 503, 504, 524, 529):
                last_error = TransportError(f"HTTP {response.status_code}")
                self._sleep(attempt)
                continue
            if response.status_code >= 400:
                raise TransportError(f"HTTP {response.status_code}: {response.text[:300]}")

            payload = response.json()
            try:
                text = "".join(
                    block.get("text", "")
                    for block in payload["content"]
                    if block.get("type") == "text"
                )
            except (KeyError, TypeError, AttributeError) as exc:
                raise TransportError("Malformed Messages payload") from exc
            usage = payload.get("usage") or {}
            details = usage.get("output_tokens_details") or {}
            return text, {
                "input_tokens": int(usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
                # Billed inside output_tokens, not on top of them. Reported separately so
                # a run can show whether the thinking-off setting actually held.
                "thinking_tokens": int(details.get("thinking_tokens") or 0),
                # A max_tokens stop returns unterminated JSON that extract_json
                # rejects like any other malformed body, so without this the caller
                # cannot tell "the model was cut off" from "the model went off-script"
                # and would keep re-sending a batch that can never fit.
                "stop_reason": payload.get("stop_reason"),
            }

        raise last_error or TransportError("exhausted retries")

    def _sleep(self, attempt, floor=0.0):
        delay = max(floor, self.backoff_base * (2**attempt) + random.uniform(0, 1))
        time.sleep(min(delay, 60))
