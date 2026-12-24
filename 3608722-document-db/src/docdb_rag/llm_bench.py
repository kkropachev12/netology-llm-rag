"""Живой эксперимент, ограниченный бюджетом; ошибки сохраняются в таблицах."""

from dataclasses import asdict
import json
import os
import re
import time

import pandas as pd

from . import llm_providers
from .llm_providers import (
    LLMRouter, OpenAICompatibleProvider, OPENAI_MODEL, OPENAI_URL,
    OPENROUTER_MODEL, OPENROUTER_URL, QWEN_MODEL, GIGACHAT_MODEL,
    GigaChatStudioProvider, PRICES,
)


BUDGET_USD = 0.05
CRITERIA = ("accuracy", "structure", "groundedness")
TASK_NAMES = ("logic", "code", "analysis", "rag")
SCORE_SCHEMA = {
    "type": "object",
    "properties": {**{key: {"type": "integer", "enum": [0, 1, 2]} for key in CRITERIA},
                   "note": {"type": "string"}},
    "required": [*CRITERIA, "note"],
    "additionalProperties": False,
}
RUBRIC_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "task_rubric",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {task: SCORE_SCHEMA for task in TASK_NAMES},
            "required": list(TASK_NAMES),
            "additionalProperties": False,
        },
    },
}


def configure_benchmark():
    llm_providers.load_credentials()
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise llm_providers.ProviderNotConfiguredError("Для фиксированного судьи нужен OPENAI_API_KEY")
    providers = {
        "openai": OpenAICompatibleProvider(api_key=key, base_url=OPENAI_URL),
        "judge": OpenAICompatibleProvider(
            api_key=key, base_url=OPENAI_URL, response_format=RUBRIC_RESPONSE_FORMAT),
    }
    targets = [("openai", OPENAI_MODEL)]
    if key := os.getenv("OPENROUTER_API_KEY"):
        providers["openrouter"] = OpenAICompatibleProvider(
            "openrouter", api_key=key, base_url=OPENROUTER_URL)
        targets.extend([("openrouter", OPENROUTER_MODEL), ("openrouter", QWEN_MODEL)])
    if os.getenv("GIGACHAT_API_KEY"):
        providers["gigachat"] = GigaChatStudioProvider()
        targets.append(("gigachat", GIGACHAT_MODEL))
    return LLMRouter(providers), targets, ("judge", OPENAI_MODEL)


def benchmark_tasks(context):
    return {
        "logic": (
            "Три инженера Анна, Борис, Вера используют разные БД: Qdrant, Chroma, FAISS. "
            "Анна не использует Qdrant. Борис не использует Chroma и не использует FAISS. "
            "Вера не использует FAISS. Кто какую БД использует? Ответь первой строкой в формате "
            "Анна: БД; Борис: БД; Вера: БД. Затем кратко объясни.",
            "Борис — Qdrant, Вера — Chroma, Анна — FAISS. Единственное решение."),
        "code": (
            "Напиши Python-функцию batches(items, size), которая лениво выдаёт списки "
            "не более size элементов из любого iterable, включая генераторы. "
            "При size <= 0 выбрасывать ValueError. В ответе только код и два коротких примера. "
            "Без внешних библиотек.",
            "Обрабатывать любой iterable без полной материализации; не терять последний "
            "неполный пакет; size <= 0 вызывает ValueError; пустой iterable даёт 0 пакетов."),
        "analysis": (
            "Сравни точный cosine search и HNSW для RAG на 500 и 1 млн векторов. "
            "Укажи компромиссы latency, recall, RAM и стоимость перестроения индекса. "
            "Не выдумывай точные числа. Два коротких абзаца, по одному на масштаб. "
            "В каждом перечисли все четыре компромисса и рекомендацию, всего до 120 слов.",
            "Точный поиск даёт exact recall, линейную стоимость сравнения; HNSW approximate, "
            "граф занимает дополнительную RAM, есть затраты построения; выбор зависит от SLA и данных."),
        "rag": (
            f"Ответь только по документу. Какой размер chunk и overlap "
            f"рекомендуются? Какой номер версии сервиса указан? Две строки: точная цитата "
            f"с числами и статус номера версии.\nДокумент:\n{context}",
            "800 символов, overlap 100; номер версии сервиса в контексте отсутствует."),
    }


def long_prompt():
    lines = [f"Record {i:03d}: site north; component retrieval; batch size {32+i}; "
             f"the operator checks index integrity, metadata and response latency every hour."
             for i in range(85)]
    lines.insert(37, "Record KEY-37: recovery checksum = ALPHA-7831; approved owner = Vera.")
    return ("Прочитай журнал и верни только checksum и owner записи KEY-37.\n" +
            "\n".join(lines))


class BudgetedRunner:
    def __init__(self, router, budget_usd=BUDGET_USD):
        self.router = router
        self.budget_usd = min(budget_usd, BUDGET_USD)
        self.reserved = 0.0
        self.rows = []

    def call(self, model, task, prompt, max_tokens, stage, requested_model=None, *, provider=None):
        provider = provider or ("judge" if stage == "judge" else "openai")
        price_in, price_out = PRICES[model]
        # UTF-8 bytes дают консервативную оценку для обоих токенизаторов.
        input_bound = len(prompt.encode("utf-8")) + 128
        if stage == "judge":
            input_bound += len(json.dumps(RUBRIC_RESPONSE_FORMAT).encode("utf-8"))
        reserve = (input_bound*price_in + max_tokens*price_out)/1_000_000
        if self.reserved + reserve > self.budget_usd:
            raise RuntimeError("Достигнут общий лимит расходов на LLM")
        self.reserved += reserve
        started = time.perf_counter()
        row = dict(stage=stage, task=task, requested_model=requested_model or model, model=model,
                   provider=provider, latency_s=0.0, text="", chars=0, prompt_tokens=None, completion_tokens=None,
                   total_tokens=None, finish_reason=None, cost_usd=None, cost_source=None,
                   reserved_usd=reserve, error=None, status=None)
        try:
            response = self.router.complete(provider, model, prompt, max_tokens)
            row.update(asdict(response), chars=len(response.text))
        except Exception as exc:
            row.update(latency_s=time.perf_counter()-started, error=type(exc).__name__,
                       status=getattr(exc, "status_code", None))
        if row["cost_usd"] is None:
            # Keep unknown charges visible in totals using the retained reservation.
            row.update(cost_usd=reserve, cost_source="reservation",
                       error=row["error"] or llm_providers.MISSING_COST_METADATA)
        self.rows.append(row)
        if row["cost_usd"] is not None and row["cost_usd"] > reserve:
            self.reserved += row["cost_usd"] - reserve
            row["reserved_usd"] = row["cost_usd"]
            if self.reserved > self.budget_usd:
                raise RuntimeError("Достигнут общий лимит расходов на LLM")
        return row


def cross_check(row, scores):
    """Проверка двух заданий с однозначным эталоном независимо от судьи."""
    text = row["text"].replace("**", "")
    if row["task"] == "logic":
        matches = dict(re.findall(r"(Анна|Борис|Вера)\s*[:—–-]\s*(FAISS|Qdrant|Chroma)", text))
        expected = {"Анна": "FAISS", "Борис": "Qdrant", "Вера": "Chroma"}
        correct = sum(matches.get(name) == db for name, db in expected.items())
        if matches:
            scores["accuracy"] = 2 if correct == 3 else int(correct > 0)
            scores["note"] = f'Судья: {scores.get("note", "")} Проверка эталона: {correct}/3.'
    elif row["task"] == "rag":
        has_quote = "Chunking: ориентир 800 символов и overlap 100 символов." in text
        absence = r"(?:не указа|отсутств|не приве|нет (?:данных|номера|информации|сведений))"
        version = r"верси[ияю]"
        no_version = bool(re.search(f"(?:{version}.{{0,50}}{absence}|{absence}.{{0,50}}{version})",
                                    text, re.I | re.S))
        scores["accuracy"] = int(has_quote) + int(no_version)
        scores["note"] = f'Судья: {scores.get("note", "")} Цитата: {has_quote}; версия отсутствует: {no_version}.'
    return scores


def parse_judge(row, group):
    if row["error"]:
        return {}
    try:
        value = json.loads(row["text"].strip().removeprefix("```json").removesuffix("```"))
        expected = {item["task"] for item in group}
        if not isinstance(value, dict) or not expected.issubset(value):
            raise ValueError("Неполный результат судьи")
        value = {item["task"]: value[item["task"]] for item in group}
        if any(not isinstance(scores, dict) or any(scores.get(key) not in (0, 1, 2)
                   for key in CRITERIA) for scores in value.values()):
            raise ValueError("Некорректная шкала")
        return value
    except (ValueError, AttributeError, TypeError):
        row["error"] = "InvalidJudgeJSON"
        return {}


def evaluate_quality(runner, tasks, task_rows, judge=("judge", OPENAI_MODEL)):
    rubric = {}
    provider, judge_model = judge
    for target_provider, model in dict.fromkeys(
            (row["provider"], row["requested_model"]) for row in task_rows):
        group = [row for row in task_rows if row["provider"] == target_provider
                 and row["requested_model"] == model and not row["error"]]
        if not group:
            continue
        payload = [{"task": row["task"], "reference": tasks[row["task"]][1],
                    "question": tasks[row["task"]][0], "answer": row["text"],
                    "finish_reason": row["finish_reason"]} for row in group]
        prompt = ("Оцени ответы по эталонам. Для каждой задачи выставь целые баллы 0–2: "
                  "accuracy (0 неверно, 1 частично, 2 точно), structure (0 непонятно, "
                  "1 частично, 2 ясно), groundedness (0 существенная выдумка, 1 сомнительное "
                  "утверждение, 2 без выдумок). Верни только JSON-объект {task: "
                  "{accuracy: 0, structure: 0, groundedness: 0, note: \"кратко\"}}. "
                  "Проверяй код по требованиям, не делай предположений о запуске. При finish_reason=length учитывай неполноту.\n"
                  + json.dumps(payload, ensure_ascii=False))
        judged = runner.call(judge_model, model, prompt, 500, "judge", provider=provider)
        value = parse_judge(judged, group)
        if not value:
            judged = runner.call(judge_model, model, prompt + "\nСтрого JSON без Markdown.",
                                 600, "judge", provider=provider)
            value = parse_judge(judged, group)
        for task, scores in value.items():
            row = next(row for row in group if row["task"] == task)
            rubric[target_provider, model, task] = cross_check(row, scores)
    return pd.DataFrame([dict(provider=provider, requested_model=model, task=task, **scores)
                         for (provider, model, task), scores in rubric.items()])


def run_llm_benchmark(context, budget_usd=BUDGET_USD, *, targets=None):
    router, configured_targets, judge = configure_benchmark()
    targets = configured_targets if targets is None else list(targets)
    if not set(targets).issubset(configured_targets):
        raise llm_providers.ProviderNotConfiguredError("Не все выбранные модели настроены")
    runner = BudgetedRunner(router, budget_usd)
    tasks = benchmark_tasks(context)
    for provider, model in targets:
        for task, limit in (("logic", 180), ("code", 500), ("analysis", 500), ("rag", 120)):
            runner.call(model, task, tasks[task][0], limit, "tasks", provider=provider)
        for _ in range(2):
            row = runner.call(model, "long_prompt", long_prompt(), 70, "long", provider=provider)
            row["key_correct"] = "ALPHA-7831" in row["text"] and "Vera" in row["text"]
    task_rows = [row for row in runner.rows if row["stage"] == "tasks"]
    rubric = evaluate_quality(runner, tasks, task_rows, judge)
    load_summary = []
    for provider, model in targets:
        load_start = time.perf_counter()
        start_row = len(runner.rows)
        for i in range(12):
            runner.call(model, f"load_{i+1:02d}",
                        f"Запрос {i+1}: в одном предложении объясни cosine similarity.",
                        60, "load", provider=provider)
        load_seconds = time.perf_counter()-load_start
        load = pd.DataFrame(runner.rows[start_row:])
        load_summary.append(dict(
            provider=provider, requested_model=model, requests=len(load),
            p50_s=load.latency_s.median(), p95_s=load.latency_s.quantile(.95),
            total_s=load_seconds, requests_s=len(load)/load_seconds,
            output_tokens_s=load.completion_tokens.sum()/load_seconds,
            prompt_tokens=load.prompt_tokens.sum(), completion_tokens=load.completion_tokens.sum(),
            cost_usd=load.cost_usd.sum(min_count=1),
            unpriced_calls=load.cost_source.eq("reservation").sum(), error_rate=load.error.notna().mean()))
    calls = pd.DataFrame(runner.rows)
    return calls, rubric, pd.DataFrame(load_summary), runner.reserved


def summarize_models(calls, rubric):
    tasks = calls[calls.stage == "tasks"]
    if tasks.empty:
        return pd.DataFrame()
    keys = ["provider", "requested_model"]
    summary = tasks.groupby(keys).agg(
        model=("model", lambda models: ", ".join(models.unique())),
        tasks=("task", "count"), mean_s=("latency_s", "mean"), chars=("chars", "mean"),
        prompt_tokens=("prompt_tokens", "sum"), completion_tokens=("completion_tokens", "sum"),
        total_tokens=("total_tokens", "sum"), cost_usd=("cost_usd", lambda costs: costs.sum(min_count=1)),
        errors=("error", "count"),
        unpriced_calls=("cost_source", lambda sources: sources.eq("reservation").sum())).reset_index()
    if not rubric.empty:
        quality = rubric.assign(quality=rubric[["accuracy", "structure", "groundedness"]].sum(axis=1))
        summary = summary.merge(quality.groupby(keys).quality.mean(), on=keys, how="left")
    return summary


def summarize_costs(calls):
    reservation = {"reserved_usd": ("reserved_usd", "sum")} if "reserved_usd" in calls else {}
    return calls.groupby(["provider", "stage"], as_index=False).agg(
        requests=("task", "count"), prompt_tokens=("prompt_tokens", "sum"),
        completion_tokens=("completion_tokens", "sum"), total_tokens=("total_tokens", "sum"),
        cost_usd=("cost_usd", lambda costs: costs.sum(min_count=1)),
        **reservation, errors=("error", "count"),
        unpriced_calls=("cost_source", lambda sources: sources.eq("reservation").sum()))


def plot_llm_benchmark(summary, load_summary, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    panels = [
        (summary, "mean_s", "Средняя задержка 4 задач, с"),
        (summary, "cost_usd", "Стоимость 4 задач, USD"),
        (summary, "quality", "Качество, 0–6"),
        (load_summary, "p95_s", "p95 нагрузки, с"),
        (load_summary, "requests_s", "Нагрузка, запросов/с"),
        (load_summary, "cost_usd", "Стоимость 12 запросов, USD"),
    ]
    for ax, (frame, metric, label) in zip(axes.flat, panels):
        if not frame.empty and metric in frame:
            labels = frame.provider + "\n" + frame.requested_model.str.split("/").str[-1]
            colors = frame.provider.map({"openai": "#2878b5", "openrouter": "#e07a37",
                                         "gigachat": "#39965d"})
            ax.bar(labels, frame[metric], color=colors)
            ax.tick_params(axis="x", labelsize=8)
        else:
            ax.text(.5, .5, "Нет данных", ha="center", transform=ax.transAxes)
        ax.set_ylabel(label)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
