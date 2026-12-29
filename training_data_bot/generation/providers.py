"""Model provider abstraction: one contract, many backends (distilabel pattern).

The core pipeline is deterministic and offline and never calls a model.
Real providers are opt-in: an OpenAI-compatible HTTP backend (which is also
how Hugging Face Inference endpoints speak) configured entirely through
environment variables — credentials are never hardcoded, never logged, and a
missing configuration fails loudly instead of silently degrading.

Consumption is bounded (OWASP LLM10): every call is pre-checked against a
usage budget, wrapped in a timeout, and retried only for the transient error
classes (429/5xx/network). Provider failures surface as typed exceptions with
the HTTP status and response body — transparent errors, never swallowed.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from ..core.exceptions import ConfigurationError, TrainingDataBotError
from ..core.resilience import RetryPolicy, UsageBudget, with_retry


class ProviderError(TrainingDataBotError):
    """Base class for provider failures."""


class ProviderAuthError(ProviderError):
    pass


class ProviderRateLimitError(ProviderError):
    pass


class ProviderResponseError(ProviderError):
    pass


class BudgetRefusedError(ProviderError):
    """The call was refused before it was made: the budget is exhausted."""


@dataclass
class GenerationRequest:
    system: str = ""
    prompt: str = ""
    max_tokens: int = 512
    temperature: float = 0.7  # hint; deterministic paths ignore it
    response_format: Optional[Dict[str, Any]] = None  # e.g. {"type": "json_object"}


@dataclass
class GenerationResponse:
    text: str
    provider_id: str
    model_id: str
    usage: Dict[str, Any] = field(default_factory=dict)


class ModelProvider(ABC):
    provider_id: str = "abstract"
    model_id: str = "unconfigured"

    @abstractmethod
    def complete(self, request: GenerationRequest) -> GenerationResponse:
        """Produce a completion. Implementations must enforce budgets/timeouts."""


class OpenAICompatibleProvider(ModelProvider):
    """Any endpoint speaking the OpenAI chat-completions protocol.

    Configuration (environment variables, first match wins):

    - API base: ``TRAINING_DATA_BOT_API_BASE`` (e.g. an HF router URL or a
      local vLLM server); falls back to ``OPENAI_BASE_URL``.
    - API key: ``TRAINING_DATA_BOT_API_KEY``; falls back to ``OPENAI_API_KEY``.
    - Model: ``TRAINING_DATA_BOT_MODEL`` — required; there is deliberately no
      default model, because a silent default would charge someone's account
      without an explicit choice.
    """

    provider_id = "openai-compatible"

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
        budget: Optional[UsageBudget] = None,
        retry_policy: Optional[RetryPolicy] = None,
    ):
        self.base_url = (base_url or os.getenv("TRAINING_DATA_BOT_API_BASE") or os.getenv("OPENAI_BASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("TRAINING_DATA_BOT_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        self.model = model or os.getenv("TRAINING_DATA_BOT_MODEL") or ""
        self.timeout = timeout
        self.budget = budget or UsageBudget()
        self.retry_policy = retry_policy or RetryPolicy(
            max_attempts=3,
            backoff_seconds=0.5,
            retry_on=(ProviderRateLimitError, ProviderResponseError),
        )
        if not self.base_url:
            raise ConfigurationError(
                "no API base URL configured: set TRAINING_DATA_BOT_API_BASE (or OPENAI_BASE_URL)"
            )
        if not self.api_key:
            raise ConfigurationError(
                "no API key configured: set TRAINING_DATA_BOT_API_KEY (or OPENAI_API_KEY); "
                "credentials are never hardcoded or logged"
            )
        if not self.model:
            raise ConfigurationError(
                "no model configured: set TRAINING_DATA_BOT_MODEL — there is no default model "
                "because model choice has cost and licensing consequences"
            )

    # ------------------------------------------------------------------ call
    def complete(self, request: GenerationRequest) -> GenerationResponse:
        if not self.budget.can_spend(calls=1):
            raise BudgetRefusedError("generation budget exhausted before the call was made")

        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if request.response_format:
            payload["response_format"] = request.response_format

        body = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}/chat/completions"
        http_request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        def _do_request() -> Dict[str, Any]:
            try:
                with urllib.request.urlopen(http_request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                status = error.code
                detail = error.read().decode("utf-8", errors="replace")[:500]
                if status == 401 or status == 403:
                    raise ProviderAuthError(f"authentication failed (HTTP {status})") from None
                if status == 429:
                    raise ProviderRateLimitError(f"rate limited (HTTP 429): {detail}") from None
                if status >= 500:
                    raise ProviderResponseError(f"server error (HTTP {status}): {detail}") from None
                raise ProviderError(f"request failed (HTTP {status}): {detail}") from None
            except urllib.error.URLError as error:
                raise ProviderResponseError(f"network error: {error.reason}") from None
            except json.JSONDecodeError as error:
                raise ProviderResponseError(f"response was not valid JSON: {error}") from None

        result = with_retry(_do_request, self.retry_policy)
        try:
            text = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderResponseError(f"unexpected response shape: {json.dumps(result)[:300]}") from error

        usage = result.get("usage") or {}
        self.budget.spend(
            calls=1,
            tokens=int(usage.get("completion_tokens", 0) or 0),
        )
        return GenerationResponse(
            text=text,
            provider_id=self.provider_id,
            model_id=self.model,
            usage=usage,
        )


class HFInferenceProvider(OpenAICompatibleProvider):
    """Hugging Face inference endpoints via their OpenAI-compatible router.

    Uses ``HUGGING_FACE_HUB_TOKEN`` (or ``HF_TOKEN``) for auth and requires
    ``TRAINING_DATA_BOT_MODEL`` to name the endpoint/model explicitly.
    """

    provider_id = "hf-inference"

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ):
        super().__init__(
            base_url=base_url or "https://router.huggingface.co/v1",
            api_key=api_key
            or os.getenv("HUGGING_FACE_HUB_TOKEN")
            or os.getenv("HF_TOKEN"),
            model=model,
            **kwargs,
        )


class NullProvider(ModelProvider):
    """Explicit no-op: the deterministic engine's placeholder.

    ``complete()`` always raises — the deterministic generators never call a
    model, and any code path that tries to without configuring a provider
    must fail loudly rather than silently produce "model" output.
    """

    provider_id = "none"
    model_id = "none (deterministic engine)"

    def complete(self, request: GenerationRequest) -> GenerationResponse:
        raise ConfigurationError(
            "no model provider is configured. The deterministic engine generates offline; "
            "for real model generation configure an OpenAI-compatible provider "
            "(TRAINING_DATA_BOT_API_BASE, TRAINING_DATA_BOT_API_KEY, TRAINING_DATA_BOT_MODEL)."
        )
