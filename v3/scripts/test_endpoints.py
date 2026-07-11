"""Test which models work via /chat/completions on both Go and Zen endpoints."""
import httpx
import os
import time

key = os.environ.get("OPENCODE_API_KEY", "")
if not key:
    for line in open(os.path.join(os.path.dirname(__file__), "..", ".env")):
        if line.startswith("OPENCODE_API_KEY="):
            key = line.split("=", 1)[1].strip()
            break

headers = {"Authorization": f"Bearer {key}"}
sys_prompt = "You are a product matching assistant. Reply with valid JSON only."
user_prompt = 'Is "Dell Latitude 5420" the same product as "Dell Latitude 5420"? Reply: {"match": true, "confidence": 0.95}'

tests = [
    # (label, endpoint, model, expected_format)
    ("go/ds-flash", "https://opencode.ai/zen/go/v1", "deepseek-v4-flash", "chat"),
    ("go/mimo-v2.5", "https://opencode.ai/zen/go/v1", "mimo-v2.5", "chat"),
    ("go/minimax-m2.7", "https://opencode.ai/zen/go/v1", "minimax-m2.7", "messages"),
    ("go/qwen3.7-plus", "https://opencode.ai/zen/go/v1", "qwen3.7-plus", "messages"),
    ("go/glm-5.2", "https://opencode.ai/zen/go/v1", "glm-5.2", "chat"),
    ("zen/ds-flash-free", "https://opencode.ai/zen/v1", "deepseek-v4-flash-free", "chat"),
    ("zen/gpt-5-nano", "https://opencode.ai/zen/v1", "gpt-5-nano", "responses"),
    ("zen/minimax-m2.7", "https://opencode.ai/zen/v1", "minimax-m2.7", "messages"),
    ("zen/qwen3.6-plus", "https://opencode.ai/zen/v1", "qwen3.6-plus", "messages"),
    ("zen/hy3-free", "https://opencode.ai/zen/v1", "hy3-free", "chat"),
]

for label, base, model, expected in tests:
    url = f"{base}/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 100,
    }
    try:
        r = httpx.post(url, json=body, headers=headers, timeout=30)
        if r.status_code == 200:
            data = r.json()
            text = data.get("choices", [{}])[0].get("message", {}).get("content", "")[:60]
            usage = data.get("usage", {})
            print(f"  OK  {label:30s}  {model:25s}  tok={usage.get('prompt_tokens',0)}/{usage.get('completion_tokens',0)}  text={text[:40]}")
        else:
            print(f"  ERR {label:30s}  {model:25s}  HTTP {r.status_code}: {r.text[:100]}")
    except Exception as exc:
        print(f"  EXC {label:30s}  {model:25s}  {type(exc).__name__}: {str(exc)[:80]}")
    time.sleep(0.5)
