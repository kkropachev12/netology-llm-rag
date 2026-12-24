"""Provider-specific chat clients sharing a thread-safe run budget."""
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import sleep
import json
import os

from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, APIStatusError
import tiktoken

ENV_DIR = Path(__file__).resolve().parents[3]
MAX_BUDGET = 0.18
OPENROUTER_RESERVATION_MULTIPLIER = 4.0


@dataclass(frozen=True)
class Pricing:
    input_per_million: float
    output_per_million: float

    def cost(self, input_tokens, output_tokens):
        return (input_tokens * self.input_per_million + output_tokens * self.output_per_million) / 1_000_000


PROVIDERS = {
    "openai": ("gpt-6-luna", "https://api.openai.com/v1", "OPENAI_API_KEY", Pricing(0.10, 0.50)),
    "openrouter": ("deepseek/deepseek-v4.1-flash-1214", "https://openrouter.ai/api/v1",
                   "OPENROUTER_API_KEY", Pricing(0.019, 0.130)),
}


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    usd: float = 0.0
    finish_reason: str | None = None


class BudgetLedger:
    def __init__(self, budget=MAX_BUDGET, usage_path=None):
        if not 0 < budget <= MAX_BUDGET:
            raise ValueError(f"Budget must be between zero and ${MAX_BUDGET}")
        self.budget = budget
        self.usage_path = Path(usage_path) if usage_path else None
        self.reserved = 0.0
        self.totals = {}
        self.lock = RLock()
        self._persist_usage()

    @property
    def cost(self):
        with self.lock:
            return sum(row["usd"] for row in self.totals.values())

    def snapshot(self):
        with self.lock:
            return {"budget_usd": self.budget, "total_usd": self.cost,
                    "input_tokens": sum(row["input_tokens"] for row in self.totals.values()),
                    "output_tokens": sum(row["output_tokens"] for row in self.totals.values()),
                    "successful_calls": sum(row["calls"] for row in self.totals.values()),
                    "reserved_usd": self.reserved,
                    "breakdown": [dict(row) for row in self.totals.values()]}

    def _persist_usage(self):
        if self.usage_path:
            temporary = self.usage_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.snapshot(), indent=2))
            temporary.replace(self.usage_path)

    def reserve(self, amount):
        with self.lock:
            if self.cost + self.reserved + amount > self.budget:
                raise RuntimeError("Shared API budget exhausted")
            self.reserved += amount
            self._persist_usage()

    def settle(self, metadata, completion, reserve, reported_cost):
        key = tuple(metadata[k] for k in ("provider", "model", "role"))
        with self.lock:
            row = self.totals.setdefault(key, {**metadata, "input_tokens": 0, "output_tokens": 0,
                                               "usd": 0.0, "calls": 0, "reported_cost_calls": 0})
            row["input_tokens"] += completion.input_tokens
            row["output_tokens"] += completion.output_tokens
            row["usd"] += completion.usd
            row["calls"] += 1
            row["reported_cost_calls"] += int(reported_cost)
            self.reserved = max(0.0, self.reserved - reserve)
            self._persist_usage()
            if self.cost + self.reserved > self.budget:
                raise RuntimeError("Actual API usage exceeded the shared budget")


class ChatClient:
    def __init__(self, provider="openai", model=None, pricing=None, *, ledger=None, role="generator"):
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider: {provider}")
        default_model, base_url, key_name, default_pricing = PROVIDERS[provider]
        model = default_model if model is None else model
        if (not model or provider == "openai" and "/" in model
                or provider == "openrouter" and ("/" not in model or model.startswith("openai/"))):
            raise ValueError(f"Model {model} is incompatible with provider {provider}")
        if model != default_model and pricing is None:
            raise ValueError("Supply pricing for a custom model")
        load_dotenv(ENV_DIR / ".env.local")
        load_dotenv(ENV_DIR / ".env")
        self.client = OpenAI(api_key=os.environ[key_name], base_url=base_url, max_retries=0, timeout=90)
        self.provider = provider
        self.model = model
        self.pricing = pricing or default_pricing
        self.role = role
        self.ledger = ledger if ledger is not None else BudgetLedger()
        self.encoding = tiktoken.get_encoding("o200k_base")
        self.usage = ContextVar("usage", default=(0, 0, 0.0))

    @property
    def metadata(self):
        return {"provider": self.provider, "model": self.model, "role": self.role,
                "base_url": PROVIDERS[self.provider][1],
                "input_per_million": self.pricing.input_per_million,
                "output_per_million": self.pricing.output_per_million}

    def complete(self, system, user, max_tokens=300, json_mode=False):
        for attempt in range(3):
            try:
                return self._complete_once(system, user, max_tokens, json_mode)
            except (APIConnectionError, APIStatusError) as exc:
                if isinstance(exc, APIStatusError) and exc.status_code not in (408, 409, 429, 500, 502, 503, 504):
                    raise
                if attempt == 2:
                    raise
                sleep(2 ** (attempt + 1))

    def _complete_once(self, system, user, max_tokens, json_mode):
        # Reserve input with a conservative tokenizer/framing margin and the full output limit.
        estimate = 2 * len(self.encoding.encode(system + user)) + 256
        reserve = self.pricing.cost(estimate, max_tokens)
        if self.provider == "openrouter":
            # Upstream routing can cost substantially more than the listed tariff.
            reserve *= OPENROUTER_RESERVATION_MULTIPLIER
        self.ledger.reserve(reserve)
        options = {"response_format": {"type": "json_object"}} if json_mode else {}
        if self.provider == "openai":
            options.update(max_completion_tokens=max_tokens, reasoning_effort="none")
        else:
            options.update(max_tokens=max_tokens, extra_body={"reasoning": {"enabled": False}})
        # Failed requests retain their reservation because they may have incurred cost.
        response = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": system},
                                        {"role": "user", "content": user}],
            temperature=0, **options,
        )
        usage = response.usage
        reported_cost = getattr(usage, "cost", None) if self.provider == "openrouter" else None
        usd = float(reported_cost) if reported_cost is not None else self.pricing.cost(
            usage.prompt_tokens, usage.completion_tokens)
        completion = Completion(response.choices[0].message.content or "", usage.prompt_tokens,
                                usage.completion_tokens, usd, getattr(response.choices[0], "finish_reason", None))
        self.ledger.settle(self.metadata, completion, reserve, reported_cost is not None)
        tokens = self.usage.get()
        self.usage.set((tokens[0] + completion.input_tokens, tokens[1] + completion.output_tokens,
                        tokens[2] + completion.usd))
        return completion
