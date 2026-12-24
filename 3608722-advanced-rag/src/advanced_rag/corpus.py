"""Markdown sections, child windows and source provenance."""
from dataclasses import dataclass, replace
from pathlib import Path
import re


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    section_id: str
    filename: str
    title: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.filename} / {self.section_id.split('/')[-1]} — {self.title}"


def load_sections(data_dir: Path) -> list[Chunk]:
    sections = []
    for path in sorted(Path(data_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        doc_id = re.search(r"^Doc ID: (\S+)$", text, re.M).group(1)
        parts = re.split(r"^## (\S+) — (.+)$", text, flags=re.M)
        for offset in range(1, len(parts), 3):
            sid, title, body = parts[offset:offset + 3]
            section_id = f"{doc_id}/{sid}"
            sections.append(Chunk(section_id, doc_id, section_id, path.name, title, body.strip()))
    if len({s.id for s in sections}) != len(sections):
        raise ValueError("Duplicate section identifiers")
    return sections


def chunk_sections(sections: list[Chunk], chunk_size: int = 500, overlap: int = 100) -> list[Chunk]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("Require 0 <= overlap < chunk_size")
    children = []
    for section in sections:
        for index, start in enumerate(range(0, len(section.text), chunk_size - overlap)):
            end = start + chunk_size
            children.append(replace(section, id=f"{section.id}/{index}", text=section.text[start:end]))
            if end >= len(section.text):
                break
    return children


def parent_sections(children: list[Chunk], parents: dict[str, Chunk]) -> list[Chunk]:
    return [parents[sid] for sid in dict.fromkeys(c.section_id for c in children)]


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.citation}]\n{c.text}" for c in chunks)
