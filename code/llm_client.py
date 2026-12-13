"""Thread-safe multi-key + multi-model OpenAI-compatible client rotator."""

from __future__ import annotations

import threading
import time
from typing import Any

from openai import OpenAI

from config import AGENT_FALLBACK_MODELS, AGENT_MODEL, LLM_API_KEYS, LLM_BASE_URL


class KeyModelRotator:
    """Rotates across multiple API keys and fallback models on rate-limit/quota errors."""

    def __init__(self, api_keys: list[str] | None = None, base_url: str | None = LLM_BASE_URL) -> None:
        keys = api_keys or LLM_API_KEYS
        if not keys:
            raise RuntimeError("No API keys configured. Set GEMINI_API_KEYS or OPENAI_API_KEY in root .env.")
        kwargs_base: dict[str, Any] = {"max_retries": 0}
        if base_url:
            kwargs_base["base_url"] = base_url
        self.clients: list[OpenAI] = [OpenAI(api_key=k, **kwargs_base) for k in keys]
        self._lock = threading.Lock()
        self._cursor = 0
        self._exhausted: set[tuple[int, str]] = set()
        self._cooldown_until: dict[tuple[int, str], float] = {}

    def _is_available(self, key_idx: int, model: str, now: float) -> bool:
        pair = (key_idx, model)
        if pair in self._exhausted:
            return False
        return now >= self._cooldown_until.get(pair, 0.0)

    def chat_completion(
        self,
        preferred_model: str = AGENT_MODEL,
        fallback_models: list[str] | None = None,
        timeout: float = 45.0,
        **kwargs: Any,
    ) -> tuple[Any, str]:
        models = [preferred_model] + [
            m for m in (fallback_models or AGENT_FALLBACK_MODELS) if m != preferred_model
        ]
        n_keys = len(self.clients)
        last_exc: Exception | None = None

        # Up to 3 full passes across all (model, key) pairs
        for pass_idx in range(3):
            with self._lock:
                start_idx = self._cursor
                self._cursor = (self._cursor + 1) % n_keys

            made_call = False
            for mod in models:
                for offset in range(n_keys):
                    k_idx = (start_idx + offset) % n_keys
                    now = time.time()
                    with self._lock:
                        if not self._is_available(k_idx, mod, now):
                            continue
                    made_call = True
                    try:
                        resp = self.clients[k_idx].chat.completions.create(
                            model=mod, timeout=timeout, **kwargs
                        )
                        return resp, mod
                    except Exception as exc:
                        last_exc = exc
                        status = getattr(exc, "status_code", None)
                        if status == 400:
                            raise
                        msg = str(exc).lower()
                        with self._lock:
                            if status == 404 or (
                                "429" in msg and ("perday" in msg or "free_tier_requests" in msg)
                            ):
                                self._exhausted.add((k_idx, mod))
                            elif "429" in msg or "503" in msg or "timed out" in msg:
                                self._cooldown_until[(k_idx, mod)] = time.time() + min(30.0, 8.0 * (pass_idx + 1))
                            else:
                                self._cooldown_until[(k_idx, mod)] = time.time() + 5.0

            if not made_call:
                # All (key, model) pairs are either exhausted or cooling down
                with self._lock:
                    non_exhausted = [
                        self._cooldown_until.get((k, m), 0.0)
                        for m in models
                        for k in range(n_keys)
                        if (k, m) not in self._exhausted
                    ]
                if not non_exhausted:
                    break
                wait_s = max(1.0, min(non_exhausted) - time.time())
                time.sleep(min(wait_s, 20.0))

        raise RuntimeError(f"All keys/models exhausted or failed ({models}): {last_exc}") from last_exc


_DEFAULT_ROTATOR: KeyModelRotator | None = None
_ROTATOR_LOCK = threading.Lock()


def get_rotator() -> KeyModelRotator:
    global _DEFAULT_ROTATOR
    with _ROTATOR_LOCK:
        if _DEFAULT_ROTATOR is None:
            _DEFAULT_ROTATOR = KeyModelRotator()
        return _DEFAULT_ROTATOR
