"""Cross-provider tables, figures and Russian experiment report."""
import json

import matplotlib.pyplot as plt
import pandas as pd

from .evaluation import METRICS
from .experiments import by_type, summary, select_best

DISPLAY_COLUMNS = [*METRICS, "faithfulness", "correctness", "retrieval_ms", "rerank_ms", "context_ms",
                   "generation_ms", "total_ms", "judge_ms", "input_tokens", "output_tokens", "usd", "judge_usd"]
RERANK_NAMES = ["Hybrid", "mMARCO", "MS MARCO"]


def table(frame, floatfmt=".6f"):
    return frame.to_markdown(floatfmt=floatfmt)


def side_by_side(frame, columns=None):
    columns = DISPLAY_COLUMNS if columns is None else columns
    return frame[columns].unstack("provider").sort_index(axis=1, level=0, sort_remaining=False)


def comparison_chart(frame, title, path):
    providers = frame.index.get_level_values("provider").unique()
    fig, axes = plt.subplots(len(providers), 4, figsize=(22, 5 * len(providers)), squeeze=False)
    for provider, row in zip(providers, axes):
        part = frame.loc[provider]
        part[list(METRICS)].plot.bar(ax=row[0], ylim=(0, 1.05), rot=35, width=.82)
        part[["faithfulness", "correctness"]].plot.bar(ax=row[1], ylim=(0, 5.2), rot=35)
        part[["retrieval_ms", "rerank_ms", "context_ms", "generation_ms"]].plot.bar(stacked=True, ax=row[2], rot=35)
        part[["usd", "judge_usd"]].plot.bar(stacked=True, ax=row[3], rot=35)
        for ax, label in zip(row, ["Доля / ранг", "Оценка 1–5", "Миллисекунды", "USD / вопрос"]):
            ax.set_title(provider)
            ax.set_ylabel(label)
            ax.set_xlabel("")
            ax.grid(axis="y", alpha=.22)
            ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def hyperparameter_chart(grid, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for column, (name, rows) in enumerate(grid.groupby("encoder", sort=False)):
        for depth, part in rows.groupby("k"):
            part = part.sort_values("w_dense")
            axes[0, column].plot(part.w_dense, part["NDCG@5"], marker="o", label=f"k={depth}")
            axes[1, column].plot(part.w_dense, part.retrieval_ms, marker="o", label=f"k={depth}")
        axes[0, column].set_title(name.split("/")[-1])
        axes[0, column].set_ylabel("NDCG@5")
        axes[0, column].set_ylim(0, 1.02)
        axes[1, column].set_ylabel("Поиск, мс")
        axes[1, column].set_xlabel("Вес Dense (остаток — BM25)")
        for ax in axes[:, column]:
            ax.grid(alpha=.25)
            ax.legend()
    fig.suptitle("Гибридный поиск: качество и задержка")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def analysis_text(all_summary, grid, winner):
    best = select_best(grid)
    paragraphs = [
        f"Лучший гибридный вариант по NDCG@5 — {best.encoder}, веса "
        f"[{best.w_dense:.1f}, {best.w_bm25:.1f}], k={int(best.k)}. "
        f"NDCG@5={best['NDCG@5']:.3f}, Recall@5={best['Recall@5']:.3f}. "
        f"Среднее пересечение Dense/BM25 по Jaccard={best.jaccard:.3f}. "
        f"Чаще всего в top-5 попадали {best.most_frequent_docs} (число вопросов)."
    ]
    for provider, part in all_summary.groupby(level="provider", sort=False):
        part = part.droplevel("provider")
        hybrid, multi, english = (part.loc[n] for n in RERANK_NAMES)
        leader = part["NDCG@5"].idxmax()
        best_answer = part.correctness.idxmax()
        paragraphs.append(
            f"**{provider}.** Изменение NDCG@5 относительно Hybrid у mMARCO "
            f"{multi['NDCG@5']-hybrid['NDCG@5']:+.3f}, у MS MARCO "
            f"{english['NDCG@5']-hybrid['NDCG@5']:+.3f}. Задержки reranking — "
            f"{multi.rerank_ms:.1f} и {english.rerank_ms:.1f} мс. "
            f"Лидер retrieval — {leader} ({part.loc[leader, 'NDCG@5']:.3f}), "
            f"лидер Correctness — {best_answer} ({part.loc[best_answer, 'correctness']:.2f}/5). "
            f"Выбранный по retrieval reranker {winner} имеет Correctness {part.loc[winner, 'correctness']:.2f}/5."
        )
    paragraphs.append("Различия оценок описательные. Parent + Compression меняет поданный контекст при "
                      "одинаковом ранжировании. Гиперпараметры выбраны на том же наборе вопросов; "
                      "для оценки обобщения необходим независимый тестовый набор.")
    return "\n\n".join(paragraphs)


def stage_usage(retrieval, generation):
    rows = []
    for provider, group in pd.concat(retrieval.values()).groupby("provider", sort=False):
        gen = pd.concat(generation.values())
        gen = gen[gen.provider == provider]
        for stage, data, prefix in (("retrieval", group, "retrieval_"),
                                    ("answer", gen, "answer_"), ("judge", gen, "judge_")):
            rows.append({"generator": provider, "stage": stage,
                         "api_provider": gen.iloc[0].judge_provider if stage == "judge" else provider,
                         "input_tokens": int(data[prefix+"input_tokens"].sum()),
                         "output_tokens": int(data[prefix+"output_tokens"].sum()),
                         "usd": float(data[prefix+"usd"].sum())})
    return pd.DataFrame(rows)


def write_readme(root, grid, all_summary, types, winner, demo, ledger, retrieval, generation, subset, estimate):
    usage = ledger.snapshot()
    grid_display = grid.assign(encoder=grid.encoder.str.split("/").str[-1])
    retr_count = len(next(iter(retrieval.values())))
    count = len(subset)
    run_table = side_by_side(all_summary, [*METRICS, "faithfulness", "correctness"])
    time_table = side_by_side(all_summary, ["retrieval_ms", "rerank_ms", "context_ms", "generation_ms", "total_ms", "judge_ms"])
    cost_table = side_by_side(all_summary, ["input_tokens", "output_tokens", "usd", "judge_input_tokens", "judge_output_tokens", "judge_usd"])
    breakdown = pd.DataFrame(usage["breakdown"])
    body = f"""# Практика 2. Advanced RAG — ДЗ 6 (v2)

Учебный русско-английский корпус из 10 Markdown-документов (30 разделов) и 30 эталонных вопросов.
Поиск локальный (Qdrant в памяти, BM25, два энкодера), Cross-Encoder и эмбеддинги вычисляются локально.
Выполнен живой сравнительный эксперимент для всех 11 конфигураций с двумя генераторами и одним судьёй.

{table(breakdown[['provider', 'model', 'role', 'base_url', 'input_per_million', 'output_per_million']].drop_duplicates())}

Для OpenAI используется прямой API с `OPENAI_API_KEY`, `max_completion_tokens` и
`reasoning_effort="none"`. Для OpenRouter используется `OPENROUTER_API_KEY`, `max_tokens`
и `extra_body={{"reasoning": {{"enabled": False}}}}`. Температура 0 у всех вызовов.
Ключи загружаются из `.env.local` в корне репозитория, затем из `.env`.
ДЗ 7 RAGAS является отдельным LMS-заданием.

## Методика

Child-окна 500 символов, перекрытие 100, родитель — раздел. Релевантность бинарная на уровне
`doc_id/section_id`, позиции — фактические позиции child в top-5. Повтор раздела не даёт
дополнительного gain. Hit/Recall/MRR/NDCG усреднены по {retr_count} вопросам у каждого провайдера.
Генерация и судья работают на одинаковых {count} стратифицированных вопросах для обеих моделей.
ID вопросов: {", ".join(q["id"] for q in subset)}.
Преобразования Multi-Query и HyDE также выполняются соответствующим генератором.
Судья — прямой OpenAI gpt-6-luna, фиксированные промпт и шкалы 1–5.
Faithfulness проверяет обоснованность утверждений по фактическому контексту; обоснованный отказ
при недостатке данных получает 5. Answer Correctness проверяет полноту и соответствие эталону.

RRF c=60, веса в порядке Dense, BM25. Грид замеряет каждый компонент поиска один раз
для модели, глубины и вопроса; для каждого веса добавляется время слияния RRF.
Jaccard — пересечение списков child до слияния. Пул reranker — до 20 кандидатов,
итоговый top-5. Retrieval включает преобразования запроса, Total включает retrieval, rerank,
подготовку контекста и генерацию. Время judge измеряется отдельно. Генерация и judge выполняются
до десяти параллельных задач; задержки зависят от нагрузки API. Индексация и загрузка моделей вне latency.

## Задание 1. Reranker

{table(side_by_side(all_summary.loc[(slice(None), RERANK_NAMES), :], [*METRICS, "faithfulness", "correctness"]))}

[График сравнения reranker](assets/reranker_comparison.png).

## Задание 2. Гиперпараметры

{table(grid_display)}

[График гиперпараметров](assets/hybrid_hyperparams.png).

## Все 11 RAG-конфигураций — сравнение провайдеров

### Качество retrieval и ответа

{table(run_table)}

### Средние задержки, мс

{table(time_table)}

### Средние токены и USD на вопрос

USD и токены включают преобразования для оценённых вопросов; judge вынесен отдельно.

{table(cost_table)}

[График сравнения всех конфигураций](assets/advanced_rag_comparison.png).

### Метрики по типам запросов

{table(types)}

### Наблюдения

{analysis_text(all_summary, grid, winner)}

## Диалог (OpenAI)

Первый вопрос — {demo[0].query}

Первый ответ — {demo[0].answer}

Уточнение — {demo[1].query}

Самостоятельный запрос — {demo[1].search_query}

Ответ — {demo[1].answer}

Источники — {", ".join(demo[1].citations)}

## Стоимость живого прогона v2

Предварительная оценка по объёмам токенов v1 с запасом 25% и резервом на диалог — ${estimate:.6f}.
Общий лимит v2 — ${usage['budget_usd']:.6f}. Фактический USD рассчитан по usage токенам
и указанным тарифам за миллион токенов. OpenRouter использует usage.cost, когда API возвращает
это поле, иначе расчёт по тарифу. OpenAI рассчитан без скидки на кеширование.

{table(stage_usage(retrieval, generation), ".10f")}

Точный учёт всех API-вызовов, включая диалог, преобразования и судью:

{table(breakdown[['provider', 'model', 'role', 'calls', 'input_tokens', 'output_tokens', 'usd', 'reported_cost_calls']], ".10f")}

Суммарно **${usage['total_usd']:.10f}**, входных токенов {usage['input_tokens']},
выходных {usage['output_tokens']}, успешных вызовов {usage['successful_calls']}.
Резерв возможной стоимости неуспешных запросов — ${usage['reserved_usd']:.9f}.
Учёт относится к новому v2 прогону.

## Воспроизведение

Из корня репозитория, в подготовленном окружении Python:

```bash
python 3608722-advanced-rag/scripts/build_corpus.py
python -m pytest 3608722-advanced-rag/tests -q
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=900 3608722-advanced-rag/3608722_advanced_rag.ipynb
```

[Исполненный ноутбук](3608722_advanced_rag.ipynb) и [точные результаты](assets/results.json).
Повторный запуск использует живой API и может дать другие формулировки, оценки и задержки.
"""
    (root / "README.md").write_text(body, encoding="utf-8")


def save_results(root, grid, grid_details, retrieval, generation, results, winner, examples, demo, ledger, subset, estimate):
    payload = {
        "version": 2,
        "eval_question_ids": [q["id"] for q in subset],
        "projected_usd": estimate,
        "grid": grid.to_dict("records"),
        "grid_details": [{"encoder": model, "k": depth, "w_dense": weight,
                          "frequency": detail["frequency"], "rankings": detail["rankings"],
                          "by_type": detail["by_type"].reset_index().to_dict("records")}
                         for (model, depth, weight), detail in grid_details.items()],
        "summary": summary(list(retrieval.values()), list(generation.values())).reset_index().to_dict("records"),
        "by_type": by_type(list(retrieval.values())).reset_index().to_dict("records"),
        "retrieval": pd.concat(retrieval.values()).to_dict("records"),
        "generation": pd.concat(generation.values()).to_dict("records"),
        "rank_examples": examples.to_dict("records"),
        "rankings": {provider: {name: {qid: [c.id for c in row.ranked] for qid, row in items.items()}
                               for (p, name), items in results.items() if p == provider}
                     for provider in ("openai", "openrouter")},
        "query_transforms": {provider: {name: {qid: row.search_queries for qid, row in results[provider, name].items()}
                                       for name in ("Multi-Query", "HyDE")}
                             for provider in ("openai", "openrouter")},
        "winning_reranker": winner,
        "conversation": [{"question": d.query, "search_query": d.search_query, "answer": d.answer,
                          "citations": d.citations, "input_tokens": d.input_tokens,
                          "output_tokens": d.output_tokens, "usd": d.usd} for d in demo],
        "stage_usage": stage_usage(retrieval, generation).to_dict("records"),
        "api_usage": ledger.snapshot(),
    }
    (root / "assets" / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
