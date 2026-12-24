from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    from docdb_rag.corpus_gen import build_corpus

    directory = tmp_path_factory.mktemp("corpus")
    build_corpus(directory)
    return directory
