"""Единый интерфейс OpenAI, OpenRouter и GigaChat."""

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Protocol
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI
import requests

# USD за миллион токенов; оценка без скидок за кэш.
OPENAI_MODEL = "gpt-6-luna"
OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1214"
QWEN_MODEL = "qwen/qwen3.5-flash-02-23"
GIGACHAT_MODEL = "GigaChat-4-37B-A4B"
OPENAI_URL = "https://api.openai.com/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
GIGACHAT_STUDIO_URL = "https://api.aistudio.giga.chat/v1"
MISSING_COST_METADATA = "Missing usage/cost metadata from provider"
PRICES = {
    OPENAI_MODEL: (0.10, 0.50),
    OPENROUTER_MODEL: (0.019, 0.130),
    QWEN_MODEL: (0.065, 0.26),
    GIGACHAT_MODEL: (0.0, 0.0),  # Бесплатный тариф AI Studio.
}


class ProviderNotConfiguredError(RuntimeError):
    """Отсутствуют необходимые credentials."""


@dataclass(frozen=True)
class LLMResponse:
    model: str
    text: str
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    finish_reason: str | None
    cost_usd: float | None = None
    cost_source: str | None = None
    error: str | None = None


def load_credentials():
    root = Path(__file__).resolve().parents[3]
    load_dotenv(root / ".env.local")
    load_dotenv(root / ".env")


def estimate_cost(model, prompt_tokens, completion_tokens):
    for name in sorted(PRICES, key=len, reverse=True):
        if model == name or model.startswith(name + "-"):
            if prompt_tokens is not None and completion_tokens is not None:
                input_price, output_price = PRICES[name]
                return (prompt_tokens*input_price + completion_tokens*output_price)/1_000_000
    return None


class LLMProvider(Protocol):
    def complete(self, model: str, prompt: str, max_tokens: int = 256) -> LLMResponse: ...


class OpenAICompatibleProvider:
    def __init__(self, provider="openai", *, api_key=None, base_url=None, response_format=None):
        if provider not in ("openai", "openrouter"):
            raise ValueError(f"Неизвестный provider: {provider}")
        self.provider = provider
        self.response_format = response_format
        load_credentials()
        variable = "OPENAI_API_KEY" if provider == "openai" else "OPENROUTER_API_KEY"
        key = api_key or os.getenv(variable)
        if not key:
            raise ProviderNotConfiguredError(f"Не задана переменная {variable}")
        expected_url = OPENAI_URL if provider == "openai" else OPENROUTER_URL
        if base_url is not None and base_url.rstrip("/") != expected_url:
            raise ValueError(f"Недопустимый base_url для {provider}")
        base_url = expected_url
        self.client = OpenAI(api_key=key, base_url=base_url, timeout=40, max_retries=0)

    def complete(self, model, prompt, max_tokens=256):
        if (self.provider == "openai" and "/" in model
                or self.provider == "openrouter" and ("/" not in model or model.startswith("openai/"))):
            raise ValueError(f"Model {model} is incompatible with provider {self.provider}")
        start = time.perf_counter()
        options = {"response_format": self.response_format} if self.response_format else {}
        if self.provider == "openai":
            options.update(max_completion_tokens=max_tokens, reasoning_effort="none")
        else:
            options.update(max_tokens=max_tokens, extra_body={"reasoning": {"enabled": False}})
        response = self.client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            temperature=0, **options)
        elapsed = time.perf_counter()-start
        choice = response.choices[0]
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else None
        completion_tokens = usage.completion_tokens if usage else None
        total = usage.total_tokens if usage else None
        cost = getattr(usage, "cost", None) if self.provider == "openrouter" else None
        source = "usage.cost" if cost is not None else None
        if cost is None:
            cost = estimate_cost(model, prompt_tokens, completion_tokens)
            source = "pricing" if cost is not None else None
        return LLMResponse(response.model, choice.message.content or "", elapsed, prompt_tokens,
                           completion_tokens, total, choice.finish_reason, cost, source,
                           MISSING_COST_METADATA if cost is None else None)


class GigaChatStudioProvider:
    """AI Studio использует постоянный Bearer API key вместо OAuth."""

    def __init__(self, *, api_key=None):
        load_credentials()
        key = api_key or os.getenv("GIGACHAT_API_KEY")
        if not key:
            raise ProviderNotConfiguredError("Не задана переменная GIGACHAT_API_KEY")
        self.client = OpenAI(api_key=key, base_url=GIGACHAT_STUDIO_URL,
                             timeout=40, max_retries=0)
        self.next_request_at = 0.0

    def complete(self, model, prompt, max_tokens=256):
        # 25 RPM: пауза между вызовами входит в wall time нагрузки, но не в latency API.
        time.sleep(max(0, self.next_request_at - time.monotonic()))
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=0, max_tokens=max_tokens)
        finally:
            self.next_request_at = time.monotonic() + 2.5
        elapsed = time.perf_counter() - start
        choice = response.choices[0]
        usage = response.usage
        cost = 0.0 if model == GIGACHAT_MODEL else None
        return LLMResponse(response.model, choice.message.content or "", elapsed,
                           usage.prompt_tokens if usage else None,
                           usage.completion_tokens if usage else None,
                           usage.total_tokens if usage else None,
                           choice.finish_reason, cost, "free_tier" if cost is not None else None,
                           MISSING_COST_METADATA if cost is None else None)


class GigaChatProvider:
    def __init__(self, *, credentials=None, scope=None,
                 oauth_url="https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
                 base_url="https://api.giga.chat/api/v1", session=None, verify=True):
        load_credentials()
        self.credentials = credentials or os.getenv("GIGACHAT_CREDENTIALS")
        if not self.credentials:
            raise ProviderNotConfiguredError("Не задана переменная GIGACHAT_CREDENTIALS")
        self.scope = scope or os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
        self.oauth_url = oauth_url
        self.base_url = base_url.rstrip("/")
        self.session = session if session is not None else requests.Session()
        self.verify = verify
        self.token = None
        self.expires_at = 0

    def _access_token(self):
        if self.token and time.time() < self.expires_at-30:
            return self.token
        response = self.session.post(
            self.oauth_url, headers={"Authorization": f"Basic {self.credentials}",
                                     "RqUID": str(uuid4()), "Accept": "application/json",
                                     "Content-Type": "application/x-www-form-urlencoded"},
            data={"scope": self.scope}, timeout=30, verify=self.verify)
        response.raise_for_status()
        payload = response.json()
        self.token = payload["access_token"]
        self.expires_at = payload["expires_at"]/1000
        return self.token

    def _chat(self, model, prompt, max_tokens):
        return self.session.post(
            self.base_url + "/chat/completions",
            headers={"Authorization": f"Bearer {self._access_token()}", "Accept": "application/json"},
            json={"model": model, "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": max_tokens, "temperature": 0.1, "stream": False},
            timeout=40, verify=self.verify)

    def complete(self, model, prompt, max_tokens=256):
        start = time.perf_counter()
        response = self._chat(model, prompt, max_tokens)
        if response.status_code == 401:
            self.token = None
            response = self._chat(model, prompt, max_tokens)
        response.raise_for_status()
        elapsed = time.perf_counter()-start
        payload = response.json()
        usage = payload.get("usage", {})
        choice = payload["choices"][0]
        return LLMResponse(payload.get("model", model), choice["message"]["content"], elapsed,
                           usage.get("prompt_tokens"), usage.get("completion_tokens"),
                           usage.get("total_tokens"), choice.get("finish_reason"))


class LLMRouter:
    def __init__(self, providers: dict[str, LLMProvider]):
        self.providers = providers

    def complete(self, provider: str, model: str, prompt: str, max_tokens=256) -> LLMResponse:
        if provider not in self.providers:
            raise ProviderNotConfiguredError(f"Провайдер {provider} не настроен")
        return self.providers[provider].complete(model, prompt, max_tokens)
