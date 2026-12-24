"""Воспроизводимый учебный корпус; все числа и инциденты синтетические."""

from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import pymupdf as fitz
import re
from docx import Document
from docx.shared import Pt

FONT_PATHS = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

ARCHITECTURE = [
    ("01. Архитектура RAG",
     [
         "Retrieval-Augmented Generation (RAG) добавляет к запросу контекст из "
         "проверяемых документов. Индексация выполняется отдельно от генерации.",
         "• Источник: PDF, DOCX, TXT. Хранить идентификатор файла и номер страницы.",
         "• Очистка: нормализовать Unicode, удалять колонтитулы, сохранять таблицы.",
         "• Chunking: ориентир 800 символов и overlap 100 символов.",
         "В про-\nмышленных системах каждый фрагмент связан с версией документа.",
         "Рекомендуется сохранять исходный текст, чтобы проверять цитаты."
     ]),
    ("02. Retrieval и reranking",
     [
         "E5 использует префиксы passage: и query: для документов и запросов. "
         "Векторы multilingual-e5-small имеют размерность 384.",
         "• Cosine similarity сравнивает направление нормализованных векторов.",
         "• Hybrid search объединяет BM25 и dense retrieval.",
         "• Reranker повторно оценивает кандидатов по паре query — passage.",
         "В учебном сервисе top-k равен 5, а минимальная допустимая доля "
         "релевантных кандидатов recall@5 — 0.80.",
         "Metadata filtering ограничивает поиск по языку, категории и году."
     ]),
    ("03. Генерация и качество",
     [
         "LLM получает только отобранные фрагменты. Если контекста недостаточно, "
         "ответ должен сообщать об отсутствии данных.",
         "• Проверять groundedness: каждое фактическое утверждение имеет источник.",
         "• Измерять p50 и p95 latency, число токенов, стоимость запроса.",
         "• Не передавать персональные данные внешнему API без правового основания.",
         "Для production сохраняются trace ID, версия модели, метрики ошибок "
         "и предупреждения о превышении лимита контекста.",
         "При изменении embedding model необходимо перестроить индекс."
     ]),
]


def font_path() -> str:
    for candidate in FONT_PATHS:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("Не найден шрифт Arial или DejaVu Sans с кириллицей")


def write_line(page, x, y, text, size=11):
    page.insert_text((x, y), text, fontname="CorpusFont", fontfile=font_path(),
                     fontsize=size)


def layout_page(page, number, heading):
    write_line(page, 42, 30, "RAG LAB | Учебный технический отчёт", 9)
    write_line(page, 42, 65, heading, 16)
    write_line(page, 42, 812, f"Страница {number} | RAG LAB", 9)


def architecture_pdf(path):
    import textwrap

    with fitz.open() as pdf:
        for number, (heading, paragraphs) in enumerate(ARCHITECTURE, 1):
            page = pdf.new_page()
            layout_page(page, number, heading)
            y = 102
            for paragraph in paragraphs:
                for line in paragraph.split("\n"):
                    for wrapped in textwrap.wrap(line, width=84):
                        write_line(page, 42, y, wrapped)
                        y += 16
                y += 10
        pdf.subset_fonts()
        pdf.save(path, garbage=4, deflate=True, no_new_id=True)


def benchmarks_pdf(path):
    columns = ["Сценарий", "Док.", "Размер", "p50, мс", "p95, мс", "Recall"]
    with fitz.open() as pdf:
        for number, engine in enumerate(("Qdrant", "Chroma"), 1):
            page = pdf.new_page()
            layout_page(page, number, f"Синтетический пример: {engine}")
            write_line(page, 42, 95, "Иллюстративные значения, не результаты эксперимента.", 11)
            widths = (126, 76, 80, 78, 78, 70)
            rows = [columns] + [
                (f"Тест {i+1:02d}", str(600 + i * 400), "384",
                 f"{1.5+i*.35+number:.2f}", f"{3.2+i*.61+number:.2f}",
                 f"{.99-i*.005:.3f}")
                for i in range(15)
            ]
            for index, row in enumerate(rows):
                y = 122 + index * 23
                x = 42
                for width, value in zip(widths, row):
                    page.draw_rect(fitz.Rect(x, y, x+width, y+23), color=(.7,.7,.7))
                    write_line(page, x+4, y+15, value, 10)
                    x += width
            write_line(page, 42, 520, "Параметры", 12)
            write_line(page, 42, 545, "Метрика: cosine")
            write_line(page, 315, 545, "Пакет: 256")
            write_line(page, 42, 565, "Recall@5: exact baseline")
            write_line(page, 315, 565, "Запросы: 15")
        pdf.subset_fonts()
        pdf.save(path, garbage=4, deflate=True, no_new_id=True)


def scan_pdf(path):
    with fitz.open() as source, fitz.open() as scan:
        page = source.new_page(width=420, height=300)
        write_line(page, 24, 40, "Акт проверки индекса", 16)
        write_line(page, 24, 75, "Обнаружено 12 устаревших записей.")
        write_line(page, 24, 100, "Решение: повторная индексация.")
        write_line(page, 24, 125, "Подпись: лаборатория RAG.")
        raster = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        image_page = scan.new_page(width=420, height=300)
        image_page.insert_image(image_page.rect, pixmap=raster)
        resource = scan.xref_get_key(image_page.xref, "Resources")[1]
        resource_xref = int(resource.split()[0])
        scan.update_object(resource_xref, re.sub(r"/fzImg-[^\s]+", "/ScanImage", scan.xref_object(resource_xref)))
        for xref in image_page.get_contents():
            scan.update_stream(xref, re.sub(rb"/fzImg-[^\s]+", b"/ScanImage", scan.xref_stream(xref)))
        scan.save(path, deflate=True, garbage=4, no_new_id=True)


def save_docx(doc, path):
    # ZIP timestamps change by default even when the document content is identical.
    buffer = BytesIO()
    doc.save(buffer)
    with ZipFile(buffer) as source, ZipFile(path, "w") as target:
        for name in source.namelist():
            entry = ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            target.writestr(entry, source.read(name))


def deployment_docx(path):
    doc = Document()
    doc.add_heading("Руководство по развёртыванию LLM", 0)
    doc.add_heading("Подготовка среды", 1)
    doc.add_paragraph("Предварительно проверить доступность API и объём контекста.")
    doc.add_paragraph("Создать виртуальное окружение", style="List Number")
    doc.add_paragraph("Установить зависимости", style="List Number")
    doc.add_paragraph("Секреты читать из переменных среды", style="List Bullet 2")
    doc.add_heading("Работа с индексом", 1)
    doc.add_paragraph("Нормализовать E5 embeddings.", style="List Bullet")
    doc.add_paragraph("Проверить идентичность размерности вектора.", style="List Bullet 2")
    code = doc.add_paragraph().add_run('model.encode(["query: RAG"], normalize_embeddings=True)')
    code.font.name = "Courier New"
    code.font.size = Pt(10)
    doc.add_paragraph("Важно: ").add_run("не логировать API-ключи.").bold = True
    doc.add_heading("Наблюдаемость", 1)
    doc.add_paragraph("Собирать latency, token usage и метрики качества, "
                      "проверять ошибку при смене модели. Сохранять trace ID.")
    save_docx(doc, path)


def pricing_docx(path):
    doc = Document()
    doc.add_heading("Матрица тарифов моделей", 0)
    doc.add_paragraph("Учебные числа в USD за 1 млн токенов. Не действующий прайс.")
    table = doc.add_table(rows=2, cols=5)
    table.style = "Table Grid"
    table.cell(0, 1).merge(table.cell(0, 2)).text = "Текстовые токены"
    table.cell(0, 3).merge(table.cell(0, 4)).text = "Эксплуатация"
    for cell, value in zip(table.rows[1].cells, ["Модель", "Input", "Output", "Context", "Tier"]):
        cell.text = value
    for row in [
        ("Light-A", "0.10", "0.40", "128k", "fast"),
        ("Balanced-B", "0.15", "0.60", "128k", "standard"),
        ("Strong-C", "0.40", "1.60", "256k", "analysis"),
        ("Local-D", "0", "0", "32k", "GPU cost"),
    ]:
        for cell, value in zip(table.add_row().cells, row):
            cell.text = value
    doc.add_heading("Примечания", 1)
    doc.add_paragraph("Сравнивать стоимость с учётом входных и выходных токенов. "
                      "Фактические тарифы зависят от поставщика и даты.")
    save_docx(doc, path)


GLOSSARY = """# Глоссарий RAG

Embedding     — векторное представление текста.
Cosine similarity  — сходство направлений векторов.

## Поиск
Recall@k — доля эталонных релевантных документов, найденных в top-k.
Jaccard — размер пересечения множеств, делённый на размер объединения.
HNSW — графовый алгоритм приближённого поиска соседей.
Metadata filter — предикат по атрибутам документа.

## Генерация
Groundedness  — опора ответа на предоставленный контекст.
Hallucination — утверждение без подтверждения.
Context window — предел числа токенов входа и выхода.

Примечание:   multilingual E5 требует query: и passage:.
"""

RUNBOOK = """# Runbook: сбой retrieval

## Диагностика
1. Зафиксировать trace ID и версию модели.
2. Сравнить размерность индекса с embedding model.
3. Проверить фильтры и наличие документов.

```python
assert len(query_vector) == 384
assert collection.count() > 0
```

## Восстановление
1. Отключить устаревшую коллекцию от маршрутизации.
2. Создать новую коллекцию и загрузить эмбеддинги.
3. Проверить recall@5 на контрольных запросах.
4. Переключить alias после успешной проверки.

## Эскалация
Если p95 выше 200 мс в течение 5 минут, передать инцидент дежурному.
Сохранить логи без конфиденциальных данных.
"""


def build_corpus(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    generators = {
        "01_rag_architecture.pdf": architecture_pdf,
        "02_vector_db_benchmarks.pdf": benchmarks_pdf,
        "03_scanned_report.pdf": scan_pdf,
        "04_llm_deployment_guide.docx": deployment_docx,
        "05_model_pricing_matrix.docx": pricing_docx,
        "06_rag_glossary.txt": lambda path: path.write_text(GLOSSARY, encoding="utf-8"),
        "07_incident_runbook.txt": lambda path: path.write_text(RUNBOOK, encoding="utf-8"),
    }
    for filename, generate in generators.items():
        generate(directory / filename)
    return [directory / filename for filename in generators]
