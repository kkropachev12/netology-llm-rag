import pytest
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from pypdf import PdfReader

from docdb_rag.parsers import clean_text, load_document


@pytest.mark.parametrize("backend", ["pypdf", "pymupdf"])
def test_pdf_cyrillic_and_artifacts(corpus, backend):
    doc = load_document(corpus / "01_rag_architecture.pdf", backend)
    assert doc.backend == backend
    assert "Архитектура RAG" in doc.text
    assert "промышленных" in doc.text
    assert "multilingual-e5-small" in doc.text
    assert "RAG LAB" not in doc.text
    assert "Страница" not in doc.text
    assert doc.char_count > 1000
    assert doc.elapsed_ms >= 0


@pytest.mark.parametrize("backend", ["pypdf", "pymupdf"])
def test_scan_has_no_text_layer(corpus, backend):
    doc = load_document(corpus / "03_scanned_report.pdf", backend)
    assert doc.char_count == doc.word_count == 0
    assert "OCR" in doc.issues[0]
    assert len(PdfReader(doc.path).pages[0].images) > 0


def test_pdf_tables(corpus):
    doc = load_document(corpus / "02_vector_db_benchmarks.pdf")
    assert "Recall" in doc.text
    assert "0.990" in doc.text
    assert any("таблицы" in issue for issue in doc.issues)


def test_docx_paragraphs_and_lists(corpus):
    doc = load_document(corpus / "04_llm_deployment_guide.docx")
    assert "# Подготовка среды" in doc.text
    assert "- Секреты читать" in doc.text
    assert "1. Создать виртуальное окружение" in doc.text
    assert "model.encode" in doc.text


def test_docx_custom_heading(tmp_path):
    document = Document()
    document.styles.add_style("Heading Custom", WD_STYLE_TYPE.PARAGRAPH)
    document.add_paragraph("Custom heading", style="Heading Custom")
    document.add_heading("Second level", level=2)
    path = tmp_path / "custom.docx"
    document.save(path)

    assert load_document(path).text == "# Custom heading\n\n## Second level"


def test_docx_table_and_notes(corpus):
    doc = load_document(corpus / "05_model_pricing_matrix.docx")
    assert "| Light-A | 0.10 | 0.40 | 128k | fast |" in doc.text
    assert "| --- |" in doc.text
    assert doc.text.index("| Light-A") < doc.text.index("# Примечания")
    assert any("объединённые" in issue for issue in doc.issues)


def test_txt_and_cleaning(corpus):
    doc = load_document(corpus / "06_rag_glossary.txt")
    assert "Embedding — векторное" in doc.text
    assert "  " not in doc.text
    assert clean_text("  Сло-\r\nво\x00\ufffd  \t test\r\n\n\n Строка ") == "Слово test\n\nСтрока"


def test_corpus_count_and_size(corpus):
    files = list(corpus.iterdir())
    assert len(files) == 7
    assert sum(file.stat().st_size for file in files) < 500_000


def test_unsupported_format(tmp_path):
    with pytest.raises(ValueError, match="Неподдерживаемый"):
        load_document(tmp_path / "file.xlsx")
