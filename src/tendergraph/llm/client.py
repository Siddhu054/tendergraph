"""LiteLLM-backed client with structured output, retries, caching and cost tracking."""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from tendergraph.config import Settings
from tendergraph.interfaces import LLMUsage
from tendergraph.llm.cache import LLMCache

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The LLM could not be reached or did not return usable output."""


class LiteLLMClient:
    def __init__(self, settings: Settings, cache: LLMCache | None = None) -> None:
        self.settings = settings
        self.cache = cache
        self.total = LLMUsage()
        self._lock = threading.Lock()
        self._no_temperature: set[str] = set()

    def complete(self, system: str, user: str, model: str) -> tuple[str, LLMUsage]:
        return self._call(system, user, model, json_mode=False)

    def structured(self, system: str, user: str, schema: type[T], model: str) -> tuple[T, LLMUsage]:
        """Return a validated `schema` instance, with one repair attempt on invalid JSON."""
        sys_prompt = (
            f"{system}\n\nReply with one JSON object that validates against this JSON schema. "
            f"No markdown, no commentary.\n{json.dumps(schema.model_json_schema())}"
        )
        usage = LLMUsage()
        prompt, error = user, ""
        for _ in range(2):
            text, u = self._call(sys_prompt, prompt, model, json_mode=True)
            usage.add(u)
            try:
                return schema.model_validate_json(extract_json(text)), usage
            except (ValidationError, ValueError) as exc:
                error = str(exc)[:600]
                prompt = (
                    f"{user}\n\nYour previous reply was invalid: {error}\n"
                    "Reply again with only valid JSON."
                )
        raise LLMError(f"Invalid structured output from {model}: {error}")

    def _call(self, system: str, user: str, model: str, json_mode: bool) -> tuple[str, LLMUsage]:
        if not model:
            raise LLMError(
                "No LLM model configured. Set LLM_PROVIDER_MODEL_EXTRACT and "
                "LLM_PROVIDER_MODEL_ANSWER in .env."
            )
        key = LLMCache.key(model, system, user, str(json_mode))
        if self.cache and (hit := self.cache.get(key)):
            # Tokens and cost of the original call are kept so reports stay comparable.
            usage = LLMUsage(**{**hit["usage"], "cached_calls": 1})
            self._track(usage)
            return hit["text"], usage
        resp = self._request(system, user, model, json_mode)
        text = resp.choices[0].message.content or ""
        usage = LLMUsage(
            calls=1,
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
            cost_usd=_cost(resp),
        )
        self._track(usage)
        if self.cache and text:
            self.cache.put(key, {"text": text, "usage": usage.model_dump()})
        return text, usage

    def _track(self, usage: LLMUsage) -> None:
        with self._lock:
            self.total.add(usage)

    def _request(self, system: str, user: str, model: str, json_mode: bool) -> Any:
        import litellm

        litellm.drop_params = True
        litellm.suppress_debug_info = True
        litellm.telemetry = False
        s = self.settings
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "timeout": s.llm_timeout_s,
            "num_retries": s.llm_max_retries,  # exponential backoff inside LiteLLM
            "max_tokens": 4096,
        }
        if model not in self._no_temperature:
            kwargs["temperature"] = 0
        if s.llm_api_key:
            kwargs["api_key"] = s.llm_api_key
        if s.llm_api_base:
            kwargs["api_base"] = s.llm_api_base
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            return litellm.completion(**kwargs)
        except litellm.BadRequestError as exc:
            if "temperature" in str(exc).lower() and "temperature" in kwargs:
                self._no_temperature.add(model)
                kwargs.pop("temperature")
                try:
                    return litellm.completion(**kwargs)
                except Exception as exc2:  # noqa: BLE001
                    raise LLMError(f"LLM request failed: {type(exc2).__name__}") from exc2
            raise LLMError(f"LLM request rejected: {type(exc).__name__}") from exc
        except Exception as exc:  # noqa: BLE001
            # Provider messages can echo keys or document text, so only the type is surfaced.
            raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc


def _cost(resp: Any) -> float:
    import litellm

    try:
        return float(litellm.completion_cost(resp) or 0.0)
    except Exception:  # noqa: BLE001 - unknown/local models have no price
        return 0.0


def extract_json(text: str) -> str:
    """Strip code fences and prose around a JSON object."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in reply")
    return text[start : end + 1]
