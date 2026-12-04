"""Check the ASU CreateAI gateway: list models and send one tiny request per candidate model,
printing latency, token counts and (via the native endpoint) the monthly budget status.

ASU_CREATEAI_TOKEN must be set in the environment. The token is never printed.
python check_asu.py [model ...]
"""
import os
import sys
import time

import openai
import requests

BASE = "https://api-main.aiml.asu.edu"
tok = os.environ.get("ASU_CREATEAI_TOKEN")
if not tok:
    sys.exit("ASU_CREATEAI_TOKEN is not set")
client = openai.OpenAI(base_url=BASE + "/v1", api_key=tok, timeout=120)

try:
    models = sorted(m.id for m in client.models.list())
    print(f"{len(models)} models:", ", ".join(models))
except Exception as e:
    models = []
    print("model listing failed:", type(e).__name__, str(e)[:300])

cands = sys.argv[1:] or [m for m in models if any(k in m for k in ("claude", "gpt5", "gemini", "deepseek", "qwen"))]
for name in cands:
    t0 = time.time()
    try:
        r = client.chat.completions.create(model=name, max_tokens=50, messages=[
            {"role": "user", "content": "Reply with exactly: OK"}])
        u = r.usage
        print(f"{name:35} ok  {time.time() - t0:5.1f}s  reply={r.choices[0].message.content!r:12} "
              f"tokens in/out={getattr(u, 'prompt_tokens', None)}/{getattr(u, 'completion_tokens', None)}")
    except Exception as e:
        print(f"{name:35} FAIL {type(e).__name__}: {str(e)[:200]}")

# native endpoint reports the monthly budget in usage_metric
try:
    r = requests.post(BASE + "/query", timeout=120, headers={"Authorization": f"Bearer {tok}"},
                      json={"action": "query", "request_source": "override_params",
                            "model_provider": "openai", "model_name": "gpt4o", "query": "Reply OK"})
    um = r.json().get("response", {}).get("metadata", {}).get("usage_metric", {})
    print("budget:", {k: um.get(k) for k in ("cost_per_month", "cost_per_month_used",
                                               "cost_per_month_percent_used", "tpm")})
except Exception as e:
    print("budget check failed:", type(e).__name__, str(e)[:200])
