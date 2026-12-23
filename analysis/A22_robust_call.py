"""
A22_robust_call.py
==================
A retry layer for the published pipeline's model calls, used by the replicate runs
(A18) and the stabilised runs (A21).

Why this exists
---------------
`call_openai` in generate_and_run_ext_study1_fixed.py reads the HTTP status as

    status = e.response.status_code if e.response else None

and `requests.Response.__bool__` returns `Response.ok`, which is False for every error
response. The status is therefore None for a 429, the 429 branch is never taken, and the
function returns an error instead of backing off. The original study ran one process at a
time and never reached the rate limit, so the defect stayed hidden; running replicates in
parallel reaches it on nearly every call.

We do not edit the published pipeline, because it is the artefact the paper describes.
Instead we wrap its call function from outside. The wrapper changes no prompt, no model,
no parameter and no simulation logic: it only repeats a call that the service refused.

Author: Keito Inoshita
Date  : 2026-12-23
"""

from __future__ import annotations

import random
import time
from typing import Callable

RETRYABLE = ("429", "500", "502", "503", "504", "Failed after", "timed out", "Timeout")


def is_retryable(err: str | None) -> bool:
    return bool(err) and any(tok in err for tok in RETRYABLE)


def make_robust(orig_call: Callable, max_retries: int = 8, base: float = 2.0,
                cap: float = 90.0, verbose: bool = True) -> Callable:
    """Return a drop-in replacement for call_openai that backs off on a refusal."""
    def robust(api_key, messages, max_tokens, seed=None):
        for attempt in range(1, max_retries + 1):
            res = orig_call(api_key, messages, max_tokens, seed)
            if res.get("content") or not is_retryable(res.get("error")):
                return res
            wait = min(cap, base ** attempt) * (0.7 + 0.6 * random.random())
            if verbose:
                print(f"      [robust {attempt}/{max_retries}] {str(res.get('error'))[:60]} "
                      f"-> wait {wait:.1f}s", flush=True)
            time.sleep(wait)
        return res
    return robust


# ── OpenRouter route for the pipeline's own model ───────────────────────────
#
# The project's direct OpenAI account ran out of credit during this revision, so the
# replicate runs reach the same model, openai/gpt-5.4-mini, through OpenRouter. The model
# is identical; only the route differs, and the paper says so.

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "openai/gpt-5.4-mini"


def _openrouter_key() -> str:
    import os
    from pathlib import Path
    env = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env:
        return env
    path = Path.home() / ".claude" / "api_keys.env"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY not found")


def make_openrouter_call(model: str = OPENROUTER_MODEL) -> Callable:
    """A call_openai-compatible function that posts to OpenRouter."""
    import requests

    key = _openrouter_key()

    def call(api_key, messages, max_tokens, seed=None):
        payload = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if seed is not None:
            payload["seed"] = seed
        try:
            r = requests.post(OPENROUTER_URL,
                              headers={"Content-Type": "application/json",
                                       "Authorization": f"Bearer {key}"},
                              json=payload, timeout=120)
            if r.status_code != 200:
                return {"content": None, "raw_response": None,
                        "error": f"HTTP {r.status_code}: {r.text[:300]}"}
            data = r.json()
            if "error" in data and not data.get("choices"):
                return {"content": None, "raw_response": data,
                        "error": f"openrouter error: {str(data['error'])[:300]}"}
            content = (data["choices"][0]["message"].get("content") or "").strip()
            if not content:
                return {"content": None, "raw_response": data, "error": "empty content"}
            return {"content": content, "raw_response": data, "error": None}
        except Exception as exc:                      # noqa: BLE001
            return {"content": None, "raw_response": None,
                    "error": f"{type(exc).__name__}: {exc}"}

    return call
