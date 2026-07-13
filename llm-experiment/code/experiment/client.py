"""Thin OpenAI-compatible client wrapper for vLLM endpoints.

Centralizes retry, timeout, and deterministic seeding.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

try:
    from openai import OpenAI  # openai>=1.0
    from openai import APIError, APITimeoutError
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "The `openai` package is required. Install it: pip install -r code/requirements.txt"
    ) from exc

log = logging.getLogger(__name__)


@dataclass
class SamplingParams:
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 200
    seed: int | None = None  # vLLM supports deterministic per-request seed


def _model_id_matches(requested: str, candidate: str) -> bool:
    """Loose matching to tolerate vLLM served model ids like full paths."""
    req = requested.strip().lower()
    cand = candidate.strip().lower()
    if not req or not cand:
        return False
    if req == cand:
        return True
    if cand.endswith(f"/{req}"):
        return True
    return False


def _is_qwen_model(model: str) -> bool:
    return "qwen" in model.strip().lower()


def _resolve_model_id(requested: str, available: list[str]) -> str | None:
    """Resolve requested model to an available server id."""
    for mid in available:
        if requested.strip().lower() == mid.strip().lower():
            return mid
    suffix_matches = [mid for mid in available if _model_id_matches(requested, mid)]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return None


class LLMClient:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout: float = 90.0,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.request_model = model
        self.api_key = api_key
        self.timeout = timeout
        # Disable SDK internal retries; we control retries explicitly in this module.
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)

    def preflight_check(
        self,
        *,
        timeout: float = 8.0,
        max_retries: int = 2,
        backoff: float = 1.5,
    ) -> None:
        """Validate endpoint responsiveness and model availability before session run."""
        probe = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout,
            max_retries=0,
        )
        last_exc: Exception | None = None
        ids: list[str] = []

        for attempt in range(1, max_retries + 1):
            try:
                models = probe.models.list()
                ids = [str(m.id) for m in getattr(models, "data", [])]
                break
            except (APITimeoutError, APIError) as exc:
                last_exc = exc
                if attempt < max_retries:
                    wait = backoff ** attempt
                    log.warning(
                        "preflight failed (attempt %d/%d): %s; retry in %.1fs",
                        attempt,
                        max_retries,
                        exc,
                        wait,
                    )
                    time.sleep(wait)
            except Exception as exc:  # pragma: no cover - defensive fallback
                raise RuntimeError(
                    f"Preflight failed for {self.base_url}: {exc}"
                ) from exc

        if not ids:
            raise RuntimeError(
                "Preflight failed: endpoint did not return /models in time. "
                f"base_url={self.base_url}, timeout={timeout}s. "
                "Please verify the port maps to a running vLLM OpenAI API server."
                + (f" Last error: {last_exc}" if last_exc else "")
            )

        resolved = _resolve_model_id(self.model, ids)
        if not resolved:
            raise RuntimeError(
                f"Model mismatch for base_url={self.base_url}: requested model={self.model!r}, "
                f"available models={ids}. Please align --base-url and --model."
            )
        self.request_model = resolved

    def chat(
        self,
        messages: list[dict],
        *,
        params: SamplingParams,
        max_retries: int = 3,
        backoff: float = 2.0,
    ) -> str:
        """Single chat.completions call with retry. Returns assistant content string."""
        kwargs = {
            "model": self.request_model,
            "messages": messages,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
        }
        if params.seed is not None:
            kwargs["seed"] = params.seed
        if _is_qwen_model(self.request_model):
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False},
            }
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                return content
            except (APITimeoutError, APIError) as exc:
                last_exc = exc
                wait = backoff ** attempt
                log.warning(
                    "chat failed (attempt %d/%d): %s; retry in %.1fs",
                    attempt, max_retries, exc, wait,
                )
                time.sleep(wait)
        raise RuntimeError(f"LLM chat failed after {max_retries} attempts: {last_exc}")
