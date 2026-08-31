"""HTTP client for the OpenCode Zen/Go OpenAI-compatible endpoint.

Handles transient SSL errors, connection drops, and 429/5xx with exponential
backoff. The client never raises on a single failure — it retries up to
max_retries, then raises so the router can cool down the model.
"""

import random
import time

import httpx


class RateLimited(Exception):
    def __init__(self, retry_after=None):
        super().__init__("rate limited")
        self.retry_after = retry_after


class TransportError(Exception):
    pass


class OpenCodeClient:
    def __init__(self, base_url, api_key, timeout=150.0, max_retries=4, backoff_base=2.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=20.0, read=timeout),
            headers={"Authorization": f"Bearer {api_key}"},
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            transport=httpx.HTTPTransport(retries=2),
        )

    def close(self):
        self._client.close()

    def list_models(self, base_url=None):
        """Model IDs the API key can use. Returns [] on failure (router falls back to config)."""
        try:
            response = self._client.get(f"{(base_url or self.base_url).rstrip('/')}/models")
            response.raise_for_status()
            payload = response.json()
            data = payload.get("data", payload if isinstance(payload, list) else [])
            return [item.get("id") for item in data if isinstance(item, dict) and item.get("id")]
        except Exception:
            return []

    def chat(self, model, system_prompt, user_prompt, temperature=0.0, base_url=None):
        """One chat completion with in-call retries for transient errors.

        `base_url` overrides the default endpoint (Go models use zen/go/v1).
        Raises RateLimited on persistent 429 so the router can bench the model.
        Returns (text, usage_dict).
        """
        endpoint = f"{(base_url or self.base_url).rstrip('/')}/chat/completions"
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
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
            if response.status_code in (500, 502, 503, 504, 524, 422):
                last_error = TransportError(f"HTTP {response.status_code}")
                self._sleep(attempt)
                continue
            if response.status_code >= 400:
                raise TransportError(f"HTTP {response.status_code}: {response.text[:300]}")

            payload = response.json()
            try:
                text = payload["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise TransportError("Malformed completion payload") from exc
            usage = payload.get("usage") or {}
            return text, {
                "input_tokens": int(usage.get("prompt_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or 0),
            }

        raise last_error or TransportError("exhausted retries")

    def _sleep(self, attempt, floor=0.0):
        delay = max(floor, self.backoff_base * (2**attempt) + random.uniform(0, 1))
        time.sleep(min(delay, 60))


def _retry_after_seconds(response):
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def make_client(ai_config, base_url=None, timeout=None):
    """Build the client for the configured provider ('anthropic' or 'opencode')."""
    kwargs = {
        "base_url": base_url or ai_config.base_url,
        "api_key": ai_config.api_key,
        "timeout": timeout or ai_config.request_timeout,
        "max_retries": ai_config.max_retries,
        "backoff_base": ai_config.backoff_base_seconds,
    }
    if ai_config.provider == "anthropic":
        from .anthropic_client import AnthropicClient

        return AnthropicClient(
            api_version=ai_config.anthropic_version,
            max_output_tokens=ai_config.max_output_tokens,
            thinking=ai_config.thinking,
            **kwargs,
        )
    return OpenCodeClient(**kwargs)
