"""Извлечение текста без внешних API."""

from dataclasses import dataclass
from pathlib import Path
import re
import time
from collections import Counter

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


@dataclass(frozen=True)
class ParsedDocument:
    path: Path
    text: str
    backend: str
    elapsed_ms: float
    issues: tuple[str, ...] = ()

    @property
    def char_count(self):
        return len(self.text)

    @property
    def word_count(self):
        return len(self.text.split())


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufffd", "")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad]", "", text)
    text = re.sub(r"(?<=[А-Яа-яЁёA-Za-z])-[ \t]*\n[ \t]*(?=[а-яёa-z])", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def remove_page_artifacts(pages: list[str]) -> str:
    lines = [[line.strip() for line in page.splitlines() if line.strip()] for page in pages]
    boundaries = Counter(line for page in lines for line in set(page[:1] + page[-1:]))
    cleaned = []
    for page in lines:
        for index, line in enumerate(page):
            if re.fullmatch(r"(?:Страница|Page)\s+\d+(?:\s*\|.*)?", line, re.I):
                continue
            if index in (0, len(page)-1) and boundaries[line] > 1:
                continue
            cleaned.append(line)
        cleaned.append("")
    return "\n".join(cleaned)


def parse_pdf(path: Path, backend: str):
    if backend == "pypdf":
        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
    elif backend == "pymupdf":
        import pymupdf as fitz

        with fitz.open(path) as pdf:
            pages = [page.get_text() for page in pdf]
    else:
        raise ValueError(f"Неизвестный PDF backend: {backend}")
    text = remove_page_artifacts(pages).replace("\u00ad", "-")
    issues = []
    if not text.strip():
        issues.append("Нет текстового слоя: требуется OCR")
    else:
        issues.append("Геометрия, шрифты и исходные стили потеряны")
        if len(re.findall(r"\b\d+\.\d+\b", text)) >= 6:
            issues.append("Числовые таблицы: порядок ячеек и колонки требуют проверки")
        if "•" in text:
            issues.append("Маркеры сохранены, уровни списка не восстановлены")
    return text, tuple(issues)


def markdown_table(table: Table) -> list[str]:
    rows = []
    for row in table.rows:
        values = [cell.text.replace("\n", " ").replace("|", "\\|") for cell in row.cells]
        rows.append("| " + " | ".join(values) + " |")
    if rows:
        rows.insert(1, "| " + " | ".join("---" for _ in table.columns) + " |")
    return rows


def parse_docx(path: Path):
    doc = Document(path)
    blocks = []
    issues = ["Шрифты, выделение и оформление не сохранены"]
    for element in doc.element.body.iterchildren():
        if element.tag.endswith("}p"):
            paragraph = Paragraph(element, doc)
            style = paragraph.style.name
            if style.startswith("Heading"):
                suffix = style.split()[-1]
                level = int(suffix) if suffix.isdecimal() else 1
                blocks.append("#" * level + " " + paragraph.text)
            elif style == "Title":
                blocks.append("# " + paragraph.text)
            elif style.startswith("List"):
                blocks.append(("- " if "Bullet" in style else "1. ") + paragraph.text)
                note = "Маркеры списков сохранены, вложенность и нумерация упрощены"
                if note not in issues:
                    issues.append(note)
            else:
                blocks.append(paragraph.text)
        elif element.tag.endswith("}tbl"):
            blocks.append("\n".join(markdown_table(Table(element, doc))))
            issues.append("Таблица в Markdown; объединённые ячейки повторяются")
    return "\n\n".join(blocks), tuple(issues)


def load_document(path: str | Path, pdf_backend: str = "pypdf") -> ParsedDocument:
    path = Path(path)
    started = time.perf_counter()
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        backend = pdf_backend
        raw, issues = parse_pdf(path, backend)
    elif suffix == ".docx":
        backend = "python-docx"
        raw, issues = parse_docx(path)
    elif suffix == ".txt":
        backend = "stdlib"
        raw, issues = path.read_text(encoding="utf-8-sig"), ()
    else:
        raise ValueError(f"Неподдерживаемый формат: {suffix}")
    text = clean_text(raw)
    return ParsedDocument(path, text, backend, (time.perf_counter()-started)*1000, issues)


def benchmark_parsing(directory: Path):
    import pandas as pd

    documents = [load_document(path) for path in sorted(directory.iterdir()) if path.suffix in
                 {".pdf", ".docx", ".txt"}]
    comparisons = [load_document(doc.path, "pymupdf") for doc in documents if doc.path.suffix == ".pdf"]
    table = pd.DataFrame([{
        "file": doc.path.name, "backend": doc.backend, "ms": doc.elapsed_ms,
        "chars": doc.char_count, "words": doc.word_count, "issues": "; ".join(doc.issues)
    } for doc in documents + comparisons])
    return documents, table
