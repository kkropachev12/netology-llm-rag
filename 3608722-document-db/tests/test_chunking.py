import pytest

from docdb_rag.chunking import fixed_chunks, recursive_chunks, structure_chunks


@pytest.mark.parametrize("split", [fixed_chunks, recursive_chunks, structure_chunks])
def test_empty_and_invalid(split):
    assert split("") == []
    with pytest.raises(ValueError):
        split("text", 10, 10)
    with pytest.raises(ValueError):
        split("text", 0, 0)


@pytest.mark.parametrize("size", [500, 800, 1000])
@pytest.mark.parametrize("overlap", [0, 100, 200])
def test_fixed_sweep(size, overlap):
    text = "0123456789" * 205
    chunks = fixed_chunks(text, size, overlap)
    assert all(len(chunk) <= size for chunk in chunks)
    assert chunks[0] + "".join(chunk[overlap:] for chunk in chunks[1:]) == text


def test_recursive_length():
    chunks = recursive_chunks("Абзац о RAG. " * 250, 500, 100)
    assert len(chunks) > 1
    assert all(len(chunk) <= 500 for chunk in chunks)


def test_structure_table_and_headers():
    text = "# Глава\n" + "Описание. " * 100 + "\n| A | B |\n| --- | --- |\n| 1 | 2 |\n# Вывод\nТекст"
    chunks = structure_chunks(text, 150, 20)
    assert all(chunk.startswith("# Глава") for chunk in chunks[:-1])
    assert any("| A | B |\n| --- | --- |\n| 1 | 2 |" in chunk for chunk in chunks)
    assert chunks[-1] == "# Вывод\nТекст"


def test_structure_preserves_plain_text():
    assert structure_chunks("Обычная строка.") == ["Обычная строка."]
