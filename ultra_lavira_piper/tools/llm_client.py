"""Minimal stdlib OpenAI-compatible JSON client used by the handover LA release checker.

Reads the API key strictly from the `DEEPSEEK_API_KEY` environment variable at call time;
never prints or logs the key. Optional `LLM_BASE_URL` and `LLM_MODEL` overrides are supported.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

DS_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/chat/completions")
DS_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash")
MAX_TOKENS = 3000
RATE_WAIT_CAP_S = 86400.0

USAGE: dict = {
    "calls": {},
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "rate_limited": 0,
    "wait_s": 0.0,
    "errors": 0,
}

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        out = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise ValueError("no JSON object in reply")
        out = json.loads(m.group(0))
    if not isinstance(out, dict):
        raise ValueError("reply JSON is not an object")
    return out


def has_key() -> bool:
    return bool(os.environ.get("DEEPSEEK_API_KEY"))


def ds_json(messages: list[dict], kind: str, max_tokens: int = MAX_TOKENS, timeout: float = 180.0) -> dict:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY not set (run: export DEEPSEEK_API_KEY=<your-key>)")
    url = os.environ.get("LLM_BASE_URL", DS_URL)
    model = os.environ.get("LLM_MODEL", DS_MODEL)
    body = {
        "model": model,
        "messages": messages,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
        "max_tokens": int(max(max_tokens, 3000)),
    }
    USAGE["calls"][kind] = USAGE["calls"].get(kind, 0) + 1
    waited, backoff, hard, bad = 0.0, 4.0, 0, 0
    while True:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        status, text, retry_after = None, "", None
        try:
            with _NO_PROXY.open(req, timeout=timeout) as r:
                status, text = r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            status, text = e.code, e.read().decode("utf-8", "replace")[:400]
            retry_after = e.headers.get("Retry-After") if e.headers else None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            status = -1
        if status == -1 or status == 429 or (status is not None and status >= 500):
            if waited >= RATE_WAIT_CAP_S:
                raise RuntimeError(f"LLM endpoint transient errors for {waited:.0f}s (status {status})")
            dt = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else backoff
            USAGE["rate_limited"] += 1
            time.sleep(dt)
            waited += dt
            USAGE["wait_s"] += dt
            backoff = min(60.0, backoff * 1.7)
            continue
        if status != 200:
            hard += 1
            USAGE["errors"] += 1
            if hard >= 2:
                raise RuntimeError(f"LLM endpoint http {status}: {text[:200]}")
            time.sleep(2.0)
            continue
        try:
            j = json.loads(text)
        except ValueError:
            j = {}
        u = j.get("usage") or {}
        USAGE["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        USAGE["completion_tokens"] += int(u.get("completion_tokens") or 0)
        content = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        try:
            out = _extract_json(content)
            out["_model"] = j.get("model") or model
            return out
        except Exception as e:  # noqa: BLE001
            bad += 1
            USAGE["errors"] += 1
            if bad >= 3:
                raise RuntimeError(f"LLM unparsable reply: {type(e).__name__}") from None
            body["max_tokens"] = int(min(8000, body["max_tokens"] * 1.5))
