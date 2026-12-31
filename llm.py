"""Async Gemini client with disk cache, RPM/TPM rate limiter, daily caps, and retries."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from collections import deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from config import (
    LLM_CACHE_DIR,
    LLM_USAGE_PATH,
    ensure_dirs,
    get_env_int,
    get_gemini_api_key,
    get_reflect_model,
    get_worker_model,
    sanitize_secrets,
)

T = TypeVar("T", bound=BaseModel)


class StructuredLLM(Protocol):
    async def generate_json(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        schema: type[T],
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        purpose: str = "generic",
    ) -> T: ...


def wrap_untrusted_data(label: str, text: str) -> str:
    """Delimit untrusted article text so prompt injections cannot close the data block."""
    safe_label = "".join(ch for ch in label.lower() if ch.isalnum() or ch == "_") or "data"
    escaped = text.replace(f"</{safe_label}>", f"&lt;/{safe_label}&gt;")
    escaped = escaped.replace(f"<{safe_label}>", f"&lt;{safe_label}&gt;")
    return f"<{safe_label}>\n{escaped}\n</{safe_label}>"


def estimate_tokens(text: str) -> int:
    # Conservative character-to-token estimate (~3.5 chars per token).
    return max(1, (len(text) + 2) // 3)


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return True
    msg = str(exc).lower()
    markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "quota",
        "500",
        "502",
        "503",
        "504",
        "internal",
        "unavailable",
        "deadline",
        "timeout",
        "timed out",
        "connection",
        "eof while parsing",
    )
    return any(m in msg for m in markers)


class _ModelRateLimiter:
    """Shared async sliding-window RPM + TPM limiter for a single model."""

    def __init__(self, rpm: int, tpm: int) -> None:
        self.rpm = max(1, rpm)
        self.tpm = max(1000, tpm)
        self._lock = asyncio.Lock()
        self._events: deque[tuple[float, int]] = deque()

    async def acquire(self, est_tokens: int) -> None:
        est_tokens = max(1, min(est_tokens, self.tpm))
        while True:
            async with self._lock:
                now = time.monotonic()
                cutoff = now - 60.0
                while self._events and self._events[0][0] <= cutoff:
                    self._events.popleft()

                req_count = len(self._events)
                tok_count = sum(t for _, t in self._events)

                if req_count < self.rpm and (tok_count + est_tokens) <= self.tpm:
                    self._events.append((now, est_tokens))
                    return

                wait_for_rpm = (
                    (self._events[0][0] + 60.05 - now)
                    if req_count >= self.rpm and self._events
                    else 0.0
                )
                wait_for_tpm = 0.0
                if tok_count + est_tokens > self.tpm and self._events:
                    freed = 0
                    for ts, tok in self._events:
                        freed += tok
                        if (tok_count - freed + est_tokens) <= self.tpm:
                            wait_for_tpm = ts + 60.05 - now
                            break
                    else:
                        wait_for_tpm = self._events[-1][0] + 60.05 - now
                sleep_sec = max(0.25, wait_for_rpm, wait_for_tpm)
            await asyncio.sleep(sleep_sec)

    async def record_actual_adjustment(self, est_tokens: int, actual_tokens: int) -> None:
        delta = actual_tokens - est_tokens
        if delta <= 0:
            return
        async with self._lock:
            self._events.append((time.monotonic(), delta))


@dataclass
class LLMStats:
    live_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class DailyCapExceededError(RuntimeError):
    """Raised when the configured per-model daily API call cap is reached."""


class GeminiLLMClient:
    """Async Gemini structured-JSON client with disk caching and safety limits."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path = LLM_CACHE_DIR,
        usage_path: Path = LLM_USAGE_PATH,
    ) -> None:
        self._api_key = (api_key if api_key is not None else get_gemini_api_key()).strip()
        self._cache_dir = cache_dir
        self._usage_path = usage_path
        self._client: Any = None
        self._limiters: dict[str, _ModelRateLimiter] = {}
        self._usage_lock = asyncio.Lock()
        self._timeout_sec = float(get_env_int("GEMINI_REQUEST_TIMEOUT_SEC", 90))
        self.bypass_cache = False
        self.stats = LLMStats()
        ensure_dirs()
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_sdk_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to .env (see .env.example)."
            )
        from google import genai

        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _model_limits(self, model: str) -> tuple[int, int, int]:
        if model == get_reflect_model() or ("flash-lite" not in model and "lite" not in model):
            return (
                get_env_int("GEMINI_REFLECT_RPM", 4),
                get_env_int("GEMINI_REFLECT_TPM", 100000),
                get_env_int("GEMINI_REFLECT_DAILY_CAP", 18),
            )
        return (
            get_env_int("GEMINI_WORKER_RPM", 14),
            get_env_int("GEMINI_WORKER_TPM", 200000),
            get_env_int("GEMINI_WORKER_DAILY_CAP", 480),
        )

    def _get_limiter(self, model: str) -> _ModelRateLimiter:
        if model not in self._limiters:
            rpm, tpm, _ = self._model_limits(model)
            self._limiters[model] = _ModelRateLimiter(rpm=rpm, tpm=tpm)
        return self._limiters[model]

    def _cache_key(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        schema: type[BaseModel],
        temperature: float,
        max_output_tokens: int,
    ) -> str:
        payload = {
            "model": model,
            "system_instruction": system_instruction,
            "prompt": prompt,
            "schema": schema.model_json_schema(),
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return digest

    def _read_usage(self) -> dict[str, dict[str, int]]:
        if not self._usage_path.exists():
            return {}
        try:
            return json.loads(self._usage_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _write_usage(self, data: dict[str, dict[str, int]]) -> None:
        self._usage_path.parent.mkdir(parents=True, exist_ok=True)
        self._usage_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    async def _reserve_daily_call(self, model: str) -> None:
        _, _, daily_cap = self._model_limits(model)
        today = date.today().isoformat()
        async with self._usage_lock:
            usage = self._read_usage()
            day_counts = usage.setdefault(today, {})
            used = day_counts.get(model, 0)
            if used >= daily_cap:
                raise DailyCapExceededError(
                    f"Daily call cap reached for {model} ({used}/{daily_cap} on {today})."
                )
            day_counts[model] = used + 1
            self._write_usage(usage)

    async def generate_json(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        schema: type[T],
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        purpose: str = "generic",
    ) -> T:
        key = self._cache_key(
            model=model,
            system_instruction=system_instruction,
            prompt=prompt,
            schema=schema,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        cache_file = self._cache_dir / f"{key}.json"
        if not self.bypass_cache and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            self.stats.cache_hits += 1
            return schema.model_validate(cached["data"])

        client = self._ensure_sdk_client()
        from google.genai import types

        limiter = self._get_limiter(model)
        est_in = estimate_tokens(system_instruction) + estimate_tokens(prompt)
        est_total = est_in + min(max_output_tokens, 1500)

        max_retries = 5
        last_exc: Exception | None = None
        thinking_budget = 512 if ("lite" not in model.lower()) else None

        for attempt in range(max_retries):
            await limiter.acquire(est_total)
            await self._reserve_daily_call(model)
            try:
                cfg_kwargs: dict[str, Any] = {
                    "system_instruction": system_instruction,
                    "temperature": temperature,
                    "max_output_tokens": max_output_tokens,
                    "response_mime_type": "application/json",
                    "response_schema": schema,
                }
                if thinking_budget is not None:
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_budget=thinking_budget
                    )
                config = types.GenerateContentConfig(**cfg_kwargs)
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=config,
                    ),
                    timeout=self._timeout_sec,
                )

                parsed_obj: T
                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, schema):
                    parsed_obj = parsed
                elif isinstance(parsed, dict):
                    parsed_obj = schema.model_validate(parsed)
                else:
                    text = getattr(response, "text", None) or ""
                    if not text.strip():
                        raise ValueError(f"Empty JSON response for {purpose}")
                    parsed_obj = schema.model_validate_json(text)

                usage_meta = getattr(response, "usage_metadata", None)
                in_tok = int(getattr(usage_meta, "prompt_token_count", 0) or est_in)
                out_tok = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
                await limiter.record_actual_adjustment(est_total, in_tok + out_tok)

                self.stats.live_calls += 1
                self.stats.input_tokens += in_tok
                self.stats.output_tokens += out_tok

                cache_file.write_text(
                    json.dumps(
                        {
                            "model": model,
                            "purpose": purpose,
                            "input_tokens": in_tok,
                            "output_tokens": out_tok,
                            "data": parsed_obj.model_dump(mode="json"),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                return parsed_obj

            except DailyCapExceededError:
                raise
            except Exception as exc:
                last_exc = exc
                safe_msg = sanitize_secrets(str(exc)) or type(exc).__name__
                if attempt + 1 >= max_retries or not _is_retryable_error(exc):
                    raise RuntimeError(
                        f"Gemini call failed ({purpose}, model={model}, attempt={attempt + 1}): {safe_msg}"
                    ) from None
                # Exponential backoff with jitter (cap 45s).
                delay = min(45.0, (2.0 ** attempt) * 2.0) + random.uniform(0.0, 1.5)
                await asyncio.sleep(delay)

        raise RuntimeError(
            f"Gemini call exhausted retries ({purpose}, model={model}): "
            f"{sanitize_secrets(str(last_exc)) or type(last_exc).__name__}"
        )


def default_worker_model() -> str:
    return get_worker_model()


def default_reflect_model() -> str:
    return get_reflect_model()
