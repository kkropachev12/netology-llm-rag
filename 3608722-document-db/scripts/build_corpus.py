"""Генерация учебного корпуса."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docdb_rag.corpus_gen import build_corpus

if __name__ == "__main__":
    for path in build_corpus(ROOT / "data"):
        print(f"{path.name}: {path.stat().st_size:,} bytes")
