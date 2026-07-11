"""Query both OpenCode endpoints (Go and Zen) for available models."""
import httpx
import json
import os
import sys

key = os.environ.get("OPENCODE_API_KEY", "")
if not key:
    key_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(key_path):
        for line in open(key_path):
            if line.startswith("OPENCODE_API_KEY="):
                key = line.split("=", 1)[1].strip()
                break

if not key:
    print("No API key found")
    sys.exit(1)

headers = {"Authorization": f"Bearer {key}"}

for label, url in [("ZEN (zen/v1)", "https://opencode.ai/zen/v1/models"),
                   ("GO  (zen/go/v1)", "https://opencode.ai/zen/go/v1/models")]:
    print(f"\n{'='*60}")
    print(f"{label}  ->  {url}")
    print(f"{'='*60}")
    try:
        r = httpx.get(url, headers=headers, timeout=30)
        if r.status_code != 200:
            print(f"  HTTP {r.status_code}: {r.text[:300]}")
            continue
        data = r.json()
        models = data.get("data", [])
        models.sort(key=lambda m: m.get("id", ""))
        for m in models:
            mid = m.get("id", "?")
            owner = m.get("owned_by", "")
            print(f"  {mid:40s}  owner={owner}")
        print(f"  total: {len(models)}")
    except Exception as exc:
        print(f"  ERROR: {type(exc).__name__}: {exc}")
