import json
import time
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

import pytest
import requests
import pandas as pd

from docdb_rag import llm_providers as providers
from docdb_rag import llm_bench
from docdb_rag.llm_bench import BudgetedRunner


@pytest.fixture(autouse=True)
def no_credentials(monkeypatch):
    monkeypatch.setattr(providers, "load_credentials", lambda: None)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENROUTER_API_KEY",
                 "GIGACHAT_CREDENTIALS", "GIGACHAT_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_missing_config():
    for provider in ("openai", "openrouter"):
        with pytest.raises(providers.ProviderNotConfiguredError):
            providers.OpenAICompatibleProvider(provider)
    with pytest.raises(providers.ProviderNotConfiguredError, match="GIGACHAT_CREDENTIALS"):
        providers.GigaChatProvider()
    with pytest.raises(providers.ProviderNotConfiguredError, match="GIGACHAT_API_KEY"):
        providers.GigaChatStudioProvider()
    with pytest.raises(providers.ProviderNotConfiguredError):
        providers.LLMRouter({}).complete("missing", "model", "prompt")
    with pytest.raises(providers.ProviderNotConfiguredError):
        llm_bench.configure_benchmark()


def test_benchmark_openai_only_config(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "mock-openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    with patch.object(providers, "OpenAI") as sdk:
        router, targets, judge = llm_bench.configure_benchmark()
    assert set(router.providers) == {"openai", "judge"}
    assert targets == [("openai", providers.OPENAI_MODEL)]
    assert judge == ("judge", providers.OPENAI_MODEL)
    assert router.providers["judge"].response_format == llm_bench.RUBRIC_RESPONSE_FORMAT
    assert sdk.call_count == 2
    for call in sdk.call_args_list:
        assert call.kwargs["api_key"] == "mock-openai"
        assert call.kwargs["base_url"] == "https://api.openai.com/v1"


def test_benchmark_requires_direct_openai_judge(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-openrouter")
    with pytest.raises(providers.ProviderNotConfiguredError, match="OPENAI_API_KEY"):
        llm_bench.configure_benchmark()


def test_benchmark_dual_provider(monkeypatch):
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "mock-gigachat")
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-openrouter")
    monkeypatch.setenv("OPENAI_API_KEY", "mock-openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    with patch.object(providers, "OpenAI") as sdk:
        router, targets, judge = llm_bench.configure_benchmark()
    assert set(router.providers) == {"openai", "openrouter", "judge"}
    assert targets == [("openai", providers.OPENAI_MODEL), ("openrouter", providers.OPENROUTER_MODEL),
                       ("openrouter", providers.QWEN_MODEL)]
    assert judge == ("judge", providers.OPENAI_MODEL)
    assert [(call.kwargs["api_key"], call.kwargs["base_url"]) for call in sdk.call_args_list] == [
        ("mock-openai", "https://api.openai.com/v1"),
        ("mock-openai", "https://api.openai.com/v1"),
        ("mock-openrouter", "https://openrouter.ai/api/v1"),
    ]

    def complete(model, prompt, max_tokens):
        answer = "Ответ"
        if prompt.startswith("Оцени ответы"):
            answer = json.dumps({task: {"accuracy": 1, "structure": 1, "groundedness": 1, "note": ""}
                                 for task in llm_bench.TASK_NAMES})
        return providers.LLMResponse(
            model, answer, 0.1, 10, 5, 15, "stop",
            providers.estimate_cost(model, 10, 5), "pricing")

    for provider in router.providers.values():
        monkeypatch.setattr(provider, "complete", MagicMock(side_effect=complete))
    monkeypatch.setattr(llm_bench, "configure_benchmark", lambda: (router, targets, judge))
    calls, rubric, load, reserved = llm_bench.run_llm_benchmark("context")
    tasks = calls[calls.stage == "tasks"]
    assert set(zip(tasks.provider, tasks.requested_model)) == set(targets)
    assert len(tasks) == 12
    assert len(rubric) == 12
    judged = calls[calls.stage == "judge"]
    assert len(judged) == 3
    assert set(zip(judged.provider, judged.model)) == {judge}
    assert judged.cost_usd.sum() > 0
    assert set(calls[calls.stage == "load"].provider) == {"openai", "openrouter"}
    assert load.set_index(["provider", "requested_model"]).requests.to_dict() == dict.fromkeys(targets, 12)
    assert (load.requests_s > 0).all()
    assert len(calls) == 57
    assert calls.cost_usd.sum() < reserved <= 0.05
    assert (calls.cost_usd > 0).all()
    assert calls.reserved_usd.sum() == pytest.approx(reserved)
    assert len(llm_bench.summarize_models(calls, rubric)) == 3
    assert llm_bench.summarize_costs(calls).cost_usd.sum() == pytest.approx(calls.cost_usd.sum())
    selected = [("openrouter", providers.QWEN_MODEL)]
    calls, rubric, load, reserved = llm_bench.run_llm_benchmark("context", targets=selected)
    assert set(zip(calls[calls.stage != "judge"].provider,
                   calls[calls.stage != "judge"].requested_model)) == set(selected)
    assert len(calls) == 19


def test_benchmark_gigachat_studio_config(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "mock-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-openrouter")
    monkeypatch.setenv("GIGACHAT_API_KEY", "mock-gigachat")
    with patch.object(providers, "OpenAI") as sdk:
        router, targets, judge = llm_bench.configure_benchmark()
    assert set(router.providers) == {"openai", "judge", "openrouter", "gigachat"}
    assert targets == [("openai", providers.OPENAI_MODEL), ("openrouter", providers.OPENROUTER_MODEL),
                       ("openrouter", providers.QWEN_MODEL), ("gigachat", providers.GIGACHAT_MODEL)]
    assert sdk.call_args.kwargs["api_key"] == "mock-gigachat"
    assert sdk.call_args.kwargs["base_url"] == providers.GIGACHAT_STUDIO_URL
    assert judge == ("judge", providers.OPENAI_MODEL)


@pytest.mark.parametrize("name,model,url,expected_cost", [
    ("openai", providers.OPENAI_MODEL, "https://api.openai.com/v1", .0000035),
    ("openrouter", providers.OPENROUTER_MODEL, "https://openrouter.ai/api/v1", .00000084),
    ("openrouter", providers.QWEN_MODEL, "https://openrouter.ai/api/v1", .00000195),
])
def test_openai_compatible(name, model, url, expected_cost, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY" if name == "openai" else "OPENROUTER_API_KEY", "mock-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    with patch.object(providers, "OpenAI") as sdk:
        response = SimpleNamespace(
            model=model+"-snapshot",
            choices=[SimpleNamespace(message=SimpleNamespace(content="Ответ"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15))
        sdk.return_value.chat.completions.create.return_value = response
        provider = providers.OpenAICompatibleProvider(name)
        result = providers.LLMRouter({name: provider}).complete(name, model, "Запрос", 40)
        assert sdk.call_args.kwargs["base_url"] == url
        assert sdk.call_args.kwargs["max_retries"] == 0
        assert result.text == "Ответ" and result.total_tokens == 15
        assert result.cost_usd == pytest.approx(expected_cost)
        assert result.cost_source == "pricing"
        options = sdk.return_value.chat.completions.create.call_args.kwargs
        assert options["model"] == model
        assert options["temperature"] == 0
        if name == "openai":
            assert options["max_completion_tokens"] == 40
            assert options["reasoning_effort"] == "none"
            assert "max_tokens" not in options
            assert "extra_body" not in options
        else:
            assert options["max_tokens"] == 40
            assert options["extra_body"] == {"reasoning": {"enabled": False}}
            assert "max_completion_tokens" not in options
            assert "reasoning_effort" not in options


@pytest.mark.parametrize("reported_cost", [0.0, 0.000123])
def test_openrouter_reported_cost(reported_cost):
    with patch.object(providers, "OpenAI") as sdk:
        sdk.return_value.chat.completions.create.return_value = SimpleNamespace(
            model=providers.OPENROUTER_MODEL,
            choices=[SimpleNamespace(message=SimpleNamespace(content="Ответ"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15,
                                  cost=reported_cost))
        result = providers.OpenAICompatibleProvider("openrouter", api_key="mock").complete(
            providers.OPENROUTER_MODEL, "Запрос")
        assert result.cost_usd == reported_cost
        assert result.cost_source == "usage.cost"


def test_direct_openai_rejects_custom_endpoint():
    with pytest.raises(ValueError, match="base_url"):
        providers.OpenAICompatibleProvider(api_key="mock", base_url="https://openrouter.ai/api/v1")


@pytest.mark.parametrize("name,model", [
    ("openrouter", providers.OPENAI_MODEL),
    ("openrouter", "openai/" + providers.OPENAI_MODEL),
    ("openrouter", "gpt-4o"),
    ("openai", providers.OPENROUTER_MODEL),
    ("openai", "other/custom-model"),
])
def test_cross_routed_model_rejected(name, model, monkeypatch):
    monkeypatch.setitem(providers.PRICES, model, (.10, .50))
    with patch.object(providers, "OpenAI") as sdk:
        provider = providers.OpenAICompatibleProvider(name, api_key="mock")
        with pytest.raises(ValueError, match="incompatible with provider"):
            provider.complete(model, "Запрос")
        sdk.return_value.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("name,model", [
    ("openai", providers.OPENAI_MODEL),
    ("openrouter", providers.OPENROUTER_MODEL),
])
@pytest.mark.parametrize("usage", [None, SimpleNamespace(prompt_tokens=10, completion_tokens=None,
                                                        total_tokens=None)])
def test_missing_cost_metadata_uses_reservation(name, model, usage):
    with patch.object(providers, "OpenAI") as sdk:
        response = SimpleNamespace(
            model=model,
            choices=[SimpleNamespace(message=SimpleNamespace(content="Ответ"), finish_reason="stop")],
            usage=usage)
        sdk.return_value.chat.completions.create.return_value = response
        provider = providers.OpenAICompatibleProvider(name, api_key="mock")
        result = provider.complete(model, "Запрос")
        assert result.cost_usd is None
        assert result.error == providers.MISSING_COST_METADATA

        runner = BudgetedRunner(providers.LLMRouter({name: provider}), budget_usd=.001)
        missing = runner.call(model, "logic", "Запрос", 40, "tasks", provider=name)
        assert missing["error"] == providers.MISSING_COST_METADATA
        assert missing["cost_source"] == "reservation"
        assert missing["cost_usd"] == missing["reserved_usd"] == runner.reserved

        response.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        priced = runner.call(model, "code", "Запрос", 40, "tasks", provider=name)
        assert priced["error"] is None
        calls = pd.DataFrame(runner.rows)
        for summary in (llm_bench.summarize_costs(calls), llm_bench.summarize_models(calls, pd.DataFrame())):
            assert summary.iloc[0].unpriced_calls == 1
            assert summary.iloc[0].errors == 1
            assert summary.iloc[0].cost_usd == pytest.approx(missing["reserved_usd"] + priced["cost_usd"])


def http_response(payload, status=200):
    response = MagicMock()
    response.status_code = status
    response.json.return_value = payload
    if status >= 400:
        response.raise_for_status.side_effect = requests.HTTPError()
    return response


def oauth_response():
    return http_response({"access_token": "mock-access", "expires_at": (time.time()+1800)*1000})


def chat_response():
    return http_response({
        "model": "GigaChat",
        "choices": [{"message": {"content": "Ответ"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
    })


def test_gigachat_oauth_cache_and_chat(monkeypatch):
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "mock-credentials")
    session = MagicMock()
    session.post.side_effect = [oauth_response(), chat_response(), chat_response()]
    provider = providers.GigaChatProvider(session=session)
    result = provider.complete("GigaChat", "Запрос", 64)
    provider.complete("GigaChat", "Второй запрос")
    assert result.text == "Ответ" and result.total_tokens == 15 and result.cost_usd is None
    assert session.post.call_count == 3
    auth, chat, _ = session.post.call_args_list
    assert auth.kwargs["headers"]["Authorization"] == "Basic mock-credentials"
    assert auth.kwargs["data"]["scope"] == "GIGACHAT_API_PERS"
    assert chat.kwargs["headers"]["Authorization"] == "Bearer mock-access"
    assert chat.args[0].endswith("/chat/completions")
    assert chat.kwargs["json"]["max_tokens"] == 64
    assert chat.kwargs["verify"] is True


def test_gigachat_refresh_401_and_errors():
    session = MagicMock()
    session.post.side_effect = [oauth_response(), http_response({}, 401),
                                oauth_response(), chat_response(), http_response({}, 500)]
    provider = providers.GigaChatProvider(credentials="mock", session=session)
    assert provider.complete("GigaChat", "Вопрос").finish_reason == "stop"
    with pytest.raises(requests.HTTPError):
        provider.complete("GigaChat", "Вопрос")


def test_gigachat_studio_bearer_and_pacing(monkeypatch):
    monkeypatch.setenv("GIGACHAT_API_KEY", "mock-studio")
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "mock-oauth")
    monkeypatch.setattr(providers.time, "monotonic", lambda: 100.0)
    with patch.object(providers, "OpenAI") as sdk, patch.object(providers.time, "sleep") as sleep:
        sdk.return_value.chat.completions.create.return_value = SimpleNamespace(
            model=providers.GIGACHAT_MODEL,
            choices=[SimpleNamespace(message=SimpleNamespace(content="Ответ"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=4, total_tokens=15))
        provider = providers.GigaChatStudioProvider()
        runner = BudgetedRunner(providers.LLMRouter({"gigachat": provider}))
        row = runner.call(providers.GIGACHAT_MODEL, "logic", "Запрос", 64, "tasks", provider="gigachat")
        provider.complete(providers.GIGACHAT_MODEL, "Вопрос", 64)
        sdk.assert_called_once_with(api_key="mock-studio", base_url=providers.GIGACHAT_STUDIO_URL,
                                    timeout=40, max_retries=0)
        assert row["text"] == "Ответ" and row["total_tokens"] == 15
        assert row["cost_usd"] == 0 and row["cost_source"] == "free_tier"
        assert row["error"] is None and runner.reserved == 0
        assert sdk.return_value.chat.completions.create.call_args.kwargs == {
            "model": providers.GIGACHAT_MODEL, "messages": [{"role": "user", "content": "Вопрос"}],
            "temperature": 0, "max_tokens": 64}
        sleep.assert_called_with(2.5)


@pytest.mark.parametrize("provider,model,stage", [
    ("openai", providers.OPENAI_MODEL, "tasks"),
    ("openrouter", providers.OPENROUTER_MODEL, "tasks"),
    ("judge", providers.OPENAI_MODEL, "judge"),
])
def test_budget_guard(provider, model, stage):
    runner = BudgetedRunner(MagicMock(), budget_usd=1.0)
    assert runner.budget_usd == 0.05
    with pytest.raises(RuntimeError, match="лимит"):
        runner.call(model, "huge", "а"*2_000_000, 200, stage, provider=provider)
    assert runner.router.complete.call_count == 0


def test_budget_is_shared_and_retains_reservation_for_errors():
    router = MagicMock()
    router.complete.side_effect = TimeoutError
    runner = BudgetedRunner(router, budget_usd=.001)
    runner.call(providers.OPENAI_MODEL, "logic", "a"*6000, 100, "tasks")
    runner.call(providers.OPENROUTER_MODEL, "logic", "a"*6000, 100, "tasks", provider="openrouter")
    assert runner.rows[0]["error"] == "TimeoutError"
    assert runner.rows[1]["error"] == "TimeoutError"
    assert runner.reserved > .0007
    with pytest.raises(RuntimeError, match="лимит"):
        runner.call(providers.OPENAI_MODEL, "judge", "a"*3000, 300, "judge", provider="judge")
    assert router.complete.call_count == 2


def test_budget_accounts_for_actual_cost_above_reservation():
    router = MagicMock()
    router.complete.return_value = providers.LLMResponse(
        providers.OPENROUTER_MODEL, "Ответ", 0.1, 10, 5, 15, "stop", .0005, "usage.cost")
    runner = BudgetedRunner(router, budget_usd=.0006)
    runner.call(providers.OPENROUTER_MODEL, "logic", "prompt", 100, "tasks", provider="openrouter")
    assert runner.reserved == pytest.approx(.0005)
    with pytest.raises(RuntimeError, match="лимит"):
        runner.call(providers.OPENAI_MODEL, "logic", "a"*1000, 100, "tasks")
    assert router.complete.call_count == 1


def test_model_pricing():
    assert providers.estimate_cost(providers.OPENAI_MODEL+"-snapshot", 1000, 250) == pytest.approx(.000225)
    assert providers.estimate_cost(providers.OPENROUTER_MODEL, 1000, 250) == pytest.approx(.0000515)
    assert providers.estimate_cost(providers.QWEN_MODEL, 1_000_000, 1_000_000) == pytest.approx(.325)
    assert providers.estimate_cost(providers.GIGACHAT_MODEL, 1000, 250) == 0
    assert providers.estimate_cost("unknown", 1000, 250) is None


def test_logic_reference_corrects_judge_false_positive():
    from docdb_rag.llm_bench import cross_check

    scores = {"accuracy": 2, "structure": 2, "groundedness": 2, "note": "Судья"}
    wrong = {"task": "logic", "text": "Анна: Chroma; Борис: Qdrant; Вера: FAISS."}
    assert cross_check(wrong, scores.copy())["accuracy"] == 1
    correct = {"task": "logic", "text": "Анна: FAISS; Борис: Qdrant; Вера: Chroma."}
    assert cross_check(correct, scores.copy())["accuracy"] == 2



def test_rag_reference_checks_missing_version_and_quote():
    from docdb_rag.llm_bench import cross_check

    scores = {"accuracy": 2, "structure": 2, "groundedness": 2}
    quote = "Chunking: ориентир 800 символов и overlap 100 символов."
    wrong = {"task": "rag", "text": quote + "\nКаждый фрагмент связан с версией документа."}
    assert cross_check(wrong, scores.copy())["accuracy"] == 1
    correct = {"task": "rag", "text": quote + "\nВ документе не указан номер версии сервиса."}
    assert cross_check(correct, scores.copy())["accuracy"] == 2


def test_judge_json_mode():
    with patch.object(providers, "OpenAI") as sdk:
        sdk.return_value.chat.completions.create.return_value = SimpleNamespace(
            model=providers.OPENAI_MODEL, choices=[SimpleNamespace(message=SimpleNamespace(content="{}"),
            finish_reason="stop")], usage=None)
        provider = providers.OpenAICompatibleProvider(api_key="mock", response_format={"type": "json_object"})
        provider.complete(providers.OPENAI_MODEL, "Return JSON")
        assert sdk.return_value.chat.completions.create.call_args.kwargs["response_format"] == {"type": "json_object"}


def test_parse_judge_rejects_incomplete_json():
    from docdb_rag.llm_bench import parse_judge

    group = [{"task": "logic"}]
    invalid = {"error": None, "text": "{}"}
    assert parse_judge(invalid, group) == {}
    assert invalid["error"] == "InvalidJudgeJSON"
    valid = {"error": None, "text": '{"logic":{"accuracy":2,"structure":2,"groundedness":2}}'}
    assert parse_judge(valid, group)["logic"]["accuracy"] == 2
