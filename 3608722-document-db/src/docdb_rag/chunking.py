"""Сравнение разбиений по размеру, рекурсивно и по структуре."""

import re
import time

from langchain_text_splitters import RecursiveCharacterTextSplitter


def validate_size(size, overlap):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Требуется chunk_size > overlap >= 0")


def fixed_chunks(text: str, size=800, overlap=100) -> list[str]:
    validate_size(size, overlap)
    if not text:
        return []
    chunks = []
    for start in range(0, len(text), size-overlap):
        chunks.append(text[start:start+size])
        if start+size >= len(text):
            break
    return chunks


def recursive_chunks(text: str, size=800, overlap=100) -> list[str]:
    validate_size(size, overlap)
    return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                          separators=["\n\n", "\n", " ", ""]).split_text(text)


def structure_chunks(text: str, size=800, overlap=100) -> list[str]:
    """Не разрывает Markdown-таблицы; длинные секции делит рекурсивно."""
    validate_size(size, overlap)
    sections = re.split(r"(?m)(?=^(?:#{1,6} |\d{2}\. [А-ЯA-Z]))", text)
    chunks = []
    for section in sections:
        if not section.strip():
            continue
        header = section.splitlines()[0] if re.match(r"^(?:#|\d{2}\. )", section) else ""
        body = section[len(header):].strip()
        blocks = re.split(r"(?m)(^\|[^\n]*(?:\n\|[^\n]*)*)", body)
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            prefix = header + "\n" if header else ""
            if block.startswith("|"):
                chunks.append(prefix + block)
            else:
                available = max(1, size - len(prefix))
                chunks.extend(prefix + piece for piece in recursive_chunks(
                    block, available, min(overlap, available-1)))
        if not body and header:
            chunks.append(header)
    return chunks


def benchmark_chunks(documents):
    import pandas as pd

    strategies = {"fixed": fixed_chunks, "recursive": recursive_chunks, "structure": structure_chunks}
    rows = []
    for name, strategy in strategies.items():
        for size in (500, 800, 1000):
            for overlap in (0, 100, 200):
                start = time.perf_counter()
                chunks = [chunk for doc in documents for chunk in strategy(doc.text, size, overlap)]
                rows.append({
                    "strategy": name, "size": size, "overlap": overlap, "chunks": len(chunks),
                    "mean_chars": sum(map(len, chunks))/max(len(chunks), 1),
                    "max_chars": max(map(len, chunks), default=0),
                    "total_chars": sum(map(len, chunks)), "ms": (time.perf_counter()-start)*1000,
                })
    return pd.DataFrame(rows)


def plot_chunks(table, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    for name, group in table.groupby("strategy"):
        selected = group[group.overlap == 100]
        ax.plot(selected["size"], selected.chunks, marker="o", label=name)
    ax.set(xlabel="Размер чанка, символы", ylabel="Число чанков", title="Overlap = 100 символов")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
