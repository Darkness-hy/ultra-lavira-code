"""Provider-agnostic OpenAI-compatible multimodal HTTP client (`OpenAIVLMClient`).

Driven by env vars: `LAVIRA_LLM_URL` (or `OPENAI_BASE_URL`), `LAVIRA_LLM_API_KEY`
(or `OPENAI_API_KEY`), `LAVIRA_LLM_MODEL` (or `OPENAI_MODEL`), and optional
`LAVIRA_LLM_ENV_FILE`. Zero hardcoded vendor or internal endpoints.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import httpx
import numpy as np

_deadline: ContextVar[float | None] = ContextVar("vlm_planning_deadline", default=None)

DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
MAX_IMG_W, MAX_IMG_H, JPEG_QUALITY = 960, 540, 86
TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def remaining_time(limit: float) -> float:
    deadline = _deadline.get()
    secs = float(limit) if deadline is None else min(float(limit), deadline - time.monotonic())
    if secs <= 0.0:
        raise TimeoutError("planning_budget_exhausted")
    return secs


@contextmanager
def planning_budget(seconds: float):
    token = _deadline.set(time.monotonic() + remaining_time(seconds))
    try:
        yield
        remaining_time(seconds)
    finally:
        _deadline.reset(token)


def bounded_call(fn: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(fn)
    def _run(self, *args: Any, **kwargs: Any) -> Any:
        client = getattr(self, "client", self)
        with planning_budget(getattr(client, "timeout_s", 15.0)):
            return fn(self, *args, **kwargs)
    return _run


def _read_env_file(env_file: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not env_file.is_file():
        return vals
    try:
        for raw in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and v:
                    vals[k] = v
    except OSError:
        pass
    return vals


def _resolve_env_file(env_file: str | Path | None = None) -> Path | None:
    if env_file is not None and str(env_file).strip():
        return Path(env_file).expanduser()
    raw = os.environ.get("LAVIRA_LLM_ENV_FILE", "").strip()
    return Path(raw).expanduser() if raw else None


def resolve_llm_url(url: str | None = None, *, env_file: str | Path | None = None) -> str:
    if url and str(url).strip():
        return str(url).strip()
    env_url = os.environ.get("LAVIRA_LLM_URL", "").strip()
    if env_url:
        return env_url
    base = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
    if base:
        return base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    ef = _resolve_env_file(env_file)
    if ef is not None:
        vals = _read_env_file(ef)
        if vals.get("LAVIRA_LLM_URL"):
            return vals["LAVIRA_LLM_URL"]
        if vals.get("OPENAI_BASE_URL"):
            b = vals["OPENAI_BASE_URL"].rstrip("/")
            return b if b.endswith("/chat/completions") else f"{b}/chat/completions"
    return DEFAULT_OPENAI_URL


def resolve_llm_model(model: str | None = None, *, env_file: str | Path | None = None) -> str:
    if model and str(model).strip():
        return str(model).strip()
    for var in ("LAVIRA_LLM_MODEL", "OPENAI_MODEL"):
        if os.environ.get(var, "").strip():
            return os.environ[var].strip()
    ef = _resolve_env_file(env_file)
    if ef is not None:
        vals = _read_env_file(ef)
        for var in ("LAVIRA_LLM_MODEL", "OPENAI_MODEL"):
            if vals.get(var):
                return vals[var]
    return DEFAULT_LLM_MODEL


def load_api_key(api_key: str | None = None, *, env_file: str | Path | None = None) -> str:
    if api_key is not None and str(api_key).strip():
        return str(api_key).strip()
    for var in ("LAVIRA_LLM_API_KEY", "OPENAI_API_KEY"):
        if os.environ.get(var, "").strip():
            return os.environ[var].strip()
    ef = _resolve_env_file(env_file)
    if ef is not None:
        vals = _read_env_file(ef)
        for var in ("LAVIRA_LLM_API_KEY", "OPENAI_API_KEY"):
            if vals.get(var):
                return vals[var]
    raise RuntimeError("LLM API key not found. Set LAVIRA_LLM_API_KEY or OPENAI_API_KEY.")


def has_api_key(env_file: str | Path | None = None) -> bool:
    try:
        return bool(load_api_key(env_file=env_file))
    except RuntimeError:
        return False


def encode_rgb_jpeg(rgb: np.ndarray | bytes | bytearray, max_w: int = MAX_IMG_W, max_h: int = MAX_IMG_H, quality: int = JPEG_QUALITY) -> bytes:
    if isinstance(rgb, (bytes, bytearray)):
        if len(rgb) <= 120_000:
            return bytes(rgb)
        bgr = cv2.imdecode(np.frombuffer(rgb, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return bytes(rgb)
    else:
        bgr = cv2.cvtColor(np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[..., :3]), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_w) / max(1, w), float(max_h) / max(1, h))
    if scale < 0.999:
        bgr = cv2.resize(bgr, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg) failed")
    return buf.tobytes()


def image_to_data_uri(jpg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def _scan_balanced_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': in_str = False
        elif ch == '"': in_str = True
        elif ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def extract_json(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    if not s:
        raise ValueError("empty LLM reply; expected JSON object")
    cands: list[str] = []
    fm = re.search(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.S | re.I)
    if fm:
        cands.append(fm.group(1).strip())
    if s.startswith("```"):
        cands.append(re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)).strip())
    cands.append(s)
    for cand in cands:
        for snippet in (cand, _scan_balanced_json_object(cand)):
            if snippet:
                try:
                    out = json.loads(snippet)
                    if isinstance(out, dict):
                        return out
                except Exception:
                    pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            out = json.loads(m.group(0))
            if isinstance(out, dict):
                return out
        except Exception:
            pass
    raise ValueError("no valid JSON object in LLM reply")


def _parse_tool_calls(raw_tool_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tool_calls, list):
        return []
    out = []
    for i, tc in enumerate(raw_tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", tc.get("arguments", "{}"))
        if isinstance(raw_args, dict):
            parsed, raw_str = dict(raw_args), json.dumps(raw_args, ensure_ascii=False)
        else:
            raw_str = str(raw_args or "{}").strip()
            try:
                loaded = json.loads(raw_str) if raw_str else {}
                parsed = loaded if isinstance(loaded, dict) else {}
            except Exception:
                try: parsed = extract_json(raw_str)
                except Exception: parsed = {}
        out.append({"id": str(tc.get("id") or f"call_{i}"), "name": name, "arguments": parsed, "raw_arguments": raw_str})
    return out


@dataclass
class ClientResponse:
    parsed: dict[str, Any] = field(default_factory=dict)
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tokens: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    model: str = DEFAULT_LLM_MODEL
    raw_response: dict[str, Any] = field(default_factory=dict)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class OpenAIVLMClient:
    """Provider-agnostic OpenAI-compatible multimodal JSON client."""

    def __init__(self, *, url: str | None = None, model: str | None = None, api_key: str | None = None, env_file: str | Path | None = None, timeout_s: float = 20.0, max_tokens: int = 380, max_retries: int = 2, retry_backoff_s: float = 0.35, http_client: httpx.Client | None = None, transport_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None) -> None:
        self.env_file = _resolve_env_file(env_file)
        self.url = resolve_llm_url(url, env_file=self.env_file)
        self.model = resolve_llm_model(model, env_file=self.env_file)
        self.timeout_s, self.max_tokens = float(timeout_s), int(max_tokens)
        self.max_retries, self.retry_backoff_s = max(0, int(max_retries)), max(0.0, float(retry_backoff_s))
        self._api_key, self._transport_fn, self._owns_client = api_key, transport_fn, http_client is None
        self._lock = threading.Lock()
        self._client = http_client if http_client is not None else httpx.Client(timeout=httpx.Timeout(self.timeout_s, connect=5.0), limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=120.0))
        self.stats: dict[str, Any] = {"calls": 0, "errors": 0, "retries": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "last_latency_ms": 0.0}

    def get_usage_stats(self) -> dict[str, Any]:
        with self._lock:
            pt, cached = int(self.stats["prompt_tokens"]), int(self.stats["cached_tokens"])
            return {"calls": int(self.stats["calls"]), "errors": int(self.stats["errors"]), "retries": int(self.stats["retries"]), "prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": int(self.stats["completion_tokens"]), "cache_hit_rate": round((cached / float(pt)) if pt > 0 else 0.0, 4), "last_latency_ms": float(self.stats["last_latency_ms"])}

    def reset_usage(self) -> dict[str, Any]:
        with self._lock:
            for k in ("calls", "errors", "retries", "prompt_tokens", "completion_tokens", "cached_tokens"):
                self.stats[k] = 0
            self.stats["last_latency_ms"] = 0.0
        return self.get_usage_stats()

    def close(self) -> None:
        if self._owns_client:
            try: self._client.close()
            except Exception: pass

    def __del__(self) -> None:
        self.close()

    def warmup(self, system_prompt: str = "You are a robot planner. Return JSON only.") -> float:
        t0 = time.perf_counter()
        try:
            self.chat_json([{"role": "system", "content": system_prompt}, {"role": "user", "content": 'Return JSON {"ok": true}.'}], max_tokens=48)
        except Exception:
            pass
        return (time.perf_counter() - t0) * 1000.0

    def _record_usage(self, data: dict[str, Any], dt_ms: float) -> dict[str, Any]:
        u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        cached = int(u.get("prompt_cache_hit_tokens") or (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        tok = {"prompt_tokens": pt, "completion_tokens": ct, "cached_tokens": cached, "cache_hit_rate": round((cached / float(pt)) if pt > 0 else 0.0, 4)}
        with self._lock:
            self.stats["calls"] += 1; self.stats["prompt_tokens"] += pt; self.stats["completion_tokens"] += ct
            self.stats["cached_tokens"] += cached; self.stats["last_latency_ms"] = round(dt_ms, 1)
        return tok

    @bounded_call
    def chat_json(self, messages: Sequence[dict[str, Any]], *, max_tokens: int | None = None, reasoning_effort: str | None = None, tools: Sequence[dict[str, Any]] | None = None, tool_choice: str | dict[str, Any] | None = None, temperature: float = 0.0, timeout_s: float | None = None, response_format_json: bool = True) -> ClientResponse:
        body: dict[str, Any] = {"model": self.model, "temperature": float(temperature), "max_tokens": int(max_tokens or self.max_tokens), "messages": list(messages)}
        if reasoning_effort and str(reasoning_effort).strip():
            body["reasoning_effort"] = str(reasoning_effort).strip().lower()
        if response_format_json:
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = list(tools)
            body["tool_choice"] = tool_choice if tool_choice is not None else "auto"
        headers = {} if self._transport_fn is not None else {"Authorization": f"Bearer {load_api_key(self._api_key, env_file=self.env_file)}", "Content-Type": "application/json"}
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            rem = remaining_time(self.timeout_s if timeout_s is None else timeout_s)
            t0 = time.perf_counter()
            try:
                if self._transport_fn is not None:
                    data = self._transport_fn(body)
                    if not isinstance(data, dict):
                        raise ValueError("transport_fn must return a dict")
                else:
                    resp = self._client.post(self.url, headers=headers, json=body, timeout=httpx.Timeout(rem, connect=min(5.0, rem)))
                    if resp.status_code in TRANSIENT_STATUS_CODES:
                        last_err = RuntimeError(f"LLM transient HTTP {resp.status_code}")
                        with self._lock:
                            self.stats["errors"] += 1
                            if attempt < self.max_retries: self.stats["retries"] += 1
                        if attempt < self.max_retries and self.retry_backoff_s > 0.0:
                            time.sleep(remaining_time(self.retry_backoff_s * (attempt + 1)))
                        continue
                    if resp.status_code != 200:
                        with self._lock: self.stats["errors"] += 1
                        raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:200]}")
                    data = resp.json()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                choices = data.get("choices") or [{}]
                msg = (choices[0].get("message") if isinstance(choices[0], dict) else {}) or {}
                content = str(msg.get("content") or "")
                tcs = _parse_tool_calls(msg.get("tool_calls"))
                parsed: dict[str, Any] = {}
                if tcs or not response_format_json:
                    if content.strip():
                        try: parsed = extract_json(content)
                        except ValueError: parsed = {}
                else:
                    parsed = extract_json(content)
                return ClientResponse(parsed, content, tcs, self._record_usage(data, dt_ms), round(dt_ms, 1), self.model, data)
            except (httpx.TimeoutException, httpx.TransportError, ValueError) as exc:
                last_err = exc
                with self._lock:
                    self.stats["errors"] += 1
                    if attempt < self.max_retries: self.stats["retries"] += 1
                if attempt < self.max_retries:
                    if isinstance(exc, ValueError) and response_format_json:
                        body["temperature"] = 0.0
                        body.pop("tools", None); body.pop("tool_choice", None)
                    if self.retry_backoff_s > 0.0:
                        time.sleep(remaining_time(self.retry_backoff_s * (attempt + 1)))
                    continue
                raise RuntimeError(f"LLM call failed: {type(exc).__name__}: {exc}") from None
        raise RuntimeError(f"LLM call exhausted retries: {last_err}")

    def post_json(self, messages: Sequence[dict[str, Any]], *, max_tokens: int | None = None, reasoning_effort: str | None = None, temperature: float = 0.0, timeout_s: float | None = None) -> tuple[dict[str, Any], dict[str, Any], float]:
        res = self.chat_json(messages, max_tokens=max_tokens, reasoning_effort=reasoning_effort, temperature=temperature, timeout_s=timeout_s, response_format_json=True)
        return res.parsed, res.tokens, res.latency_ms


__all__ = [
    "ClientResponse", "DEFAULT_LLM_MODEL", "DEFAULT_OPENAI_URL", "JPEG_QUALITY",
    "MAX_IMG_H", "MAX_IMG_W", "OpenAIVLMClient", "TRANSIENT_STATUS_CODES",
    "bounded_call", "encode_rgb_jpeg", "extract_json", "has_api_key",
    "image_to_data_uri", "load_api_key", "planning_budget", "remaining_time",
    "resolve_llm_model", "resolve_llm_url",
]
