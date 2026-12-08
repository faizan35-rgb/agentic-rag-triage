"""Structure-aware document ingestion pipeline for clinical and regulatory triage.

Reads documents from ``data/raw`` (.md, .markdown, .html, .htm, .pdf, .txt),
preserves tables as Markdown, splits prose into overlapping chunks without
breaking table structures, and attaches metadata (doc_id, section_header,
effective_date, authority_level) to every output chunk.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".html", ".htm", ".pdf", ".txt"}

AUTHORITY_LEVELS = {
    "regulatory",
    "federal_advisory",
    "fda_advisory",
    "policy",
    "clinical_guideline",
    "internal_sop",
    "sop",
    "unspecified",
}

DATE_PATTERN = re.compile(r"\b(20\d{2}|19\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
HEADER_KV_PATTERN = re.compile(
    r"^(doc_id|title|section_header|section|effective_date|authority_level)\s*:\s*(.+)$",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section_header: str
    effective_date: str
    authority_level: str
    content: str
    chunk_type: str  # "text" | "table"
    chunk_index: int
    source_file: str
    title: str = ""
    extra_metadata: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["char_count"] = len(self.content)
        return data


def _normalize_authority(value: Optional[str], text_hint: str = "") -> str:
    if value:
        cleaned = value.strip().lower().replace(" ", "_")
        return cleaned
    hint = text_hint.lower()
    if any(k in hint for k in ("fda", "federal", "regulatory update", "regulatory advisory")):
        return "regulatory"
    if "guideline" in hint:
        return "clinical_guideline"
    if "policy" in hint:
        return "policy"
    if "sop" in hint or "standard operating procedure" in hint:
        return "internal_sop"
    return "unspecified"


def _extract_date(value: Optional[str], text_hint: str = "") -> str:
    if value:
        m = DATE_PATTERN.search(value)
        if m:
            return m.group(0)
        if value.strip():
            return value.strip()
    m = DATE_PATTERN.search(text_hint[:1500])
    return m.group(0) if m else "unknown"


def _parse_frontmatter(text: str) -> Tuple[Dict[str, str], str]:
    meta: Dict[str, str] = {}
    stripped = text.lstrip("\ufeff")
    if stripped.startswith("---"):
        parts = stripped.split("---", 2)
        if len(parts) >= 3:
            fm = parts[1].strip()
            body = parts[2].lstrip("\r\n")
            for line in fm.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip().strip('"').strip("'")
            return meta, body
    return meta, stripped


def _parse_leading_kv_headers(text: str) -> Tuple[Dict[str, str], str]:
    """Extract optional Key: Value metadata lines at the top of .txt/.pdf text."""
    meta: Dict[str, str] = {}
    lines = text.splitlines()
    consumed = 0
    for line in lines[:12]:
        s = line.strip()
        if not s:
            if consumed > 0:
                consumed += 1
                continue
            consumed += 1
            continue
        m = HEADER_KV_PATTERN.match(s)
        if m:
            meta[m.group(1).lower()] = m.group(2).strip()
            consumed += 1
        else:
            break
    body = "\n".join(lines[consumed:]).strip() if meta else text
    return meta, body


def _split_text_with_overlap(text: str, max_chars: int = 1000, overlap_chars: int = 150) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            # Flush existing buffer first
            if current:
                chunks.append(current.strip())
                current = ""
            # Split oversized paragraph at whitespace boundaries
            start = 0
            while start < len(para):
                end = min(len(para), start + max_chars)
                if end < len(para):
                    space_idx = para.rfind(" ", start + max_chars // 2, end)
                    if space_idx > start:
                        end = space_idx
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(para):
                    break
                start = max(end - overlap_chars, start + 1)
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
                tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
                # Snap overlap tail to a word boundary
                if tail and " " in tail:
                    tail = tail[tail.find(" ") + 1 :].strip()
                current = f"{tail}\n\n{para}".strip() if tail and len(tail) + len(para) + 2 <= max_chars else para
            else:
                current = para

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _extract_markdown_blocks(section_text: str) -> List[Tuple[str, str]]:
    """Split a Markdown section into ordered ('text'|'table', content) blocks."""
    lines = section_text.splitlines()
    blocks: List[Tuple[str, str]] = []
    text_buf: List[str] = []
    i = 0

    def flush_text() -> None:
        joined = "\n".join(text_buf).strip()
        text_buf.clear()
        if joined:
            blocks.append(("text", joined))

    while i < len(lines):
        line = lines[i]
        is_table_header = (
            "|" in line
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$", lines[i + 1])
        )
        if is_table_header:
            flush_text()
            table_lines = [line.strip(), lines[i + 1].strip()]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                table_lines.append(lines[i].strip())
                i += 1
            blocks.append(("table", "\n".join(table_lines)))
        else:
            text_buf.append(line)
            i += 1

    flush_text()
    return blocks


def _split_markdown_sections(body: str, default_section: str = "Document") -> List[Tuple[str, str]]:
    lines = body.splitlines()
    sections: List[Tuple[str, List[str]]] = []
    current_header = default_section
    buf: List[str] = []

    for line in lines:
        m = re.match(r"^(#{1,4})\s+(.+?)\s*#*$", line)
        if m:
            if "\n".join(buf).strip():
                sections.append((current_header, buf))
            current_header = m.group(2).strip()
            buf = []
        else:
            buf.append(line)

    if "\n".join(buf).strip():
        sections.append((current_header, buf))

    return [(hdr, "\n".join(lines_buf).strip()) for hdr, lines_buf in sections]


def _rows_to_markdown_table(rows: List[List[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    normalized = [r + [""] * (width - len(r)) for r in rows]
    header = normalized[0]
    escaped = [[cell.replace("|", "\\|").replace("\n", " ").strip() for cell in row] for row in normalized]
    lines = [
        "| " + " | ".join(escaped[0]) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in escaped[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


class _HTMLStructureParser(HTMLParser):
    def __init__(self, default_section: str = "Document") -> None:
        super().__init__()
        self.meta: Dict[str, str] = {}
        self.title: str = ""
        self._current_section: str = default_section
        self._tag_stack: List[str] = []
        self._heading_buf: List[str] = []
        self._text_buf: List[str] = []
        self._in_heading: Optional[str] = None
        self._in_table: bool = False
        self._in_cell: bool = False
        self._table_rows: List[List[str]] = []
        self._current_row: List[str] = []
        self._current_cell: List[str] = []
        self.blocks: List[Tuple[str, str, str]] = []  # (section_header, chunk_type, content)

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        self._tag_stack.append(tag)
        attrs_dict = dict(attrs)
        if tag == "meta":
            name = (attrs_dict.get("name") or "").strip().lower()
            content = (attrs_dict.get("content") or "").strip()
            if name and content:
                self.meta[name] = content
        elif tag in ("h1", "h2", "h3", "h4"):
            self._flush_text()
            self._in_heading = tag
            self._heading_buf = []
        elif tag == "table":
            self._flush_text()
            self._in_table = True
            self._table_rows = []
        elif tag == "tr" and self._in_table:
            self._current_row = []
        elif tag in ("th", "td") and self._in_table:
            self._in_cell = True
            self._current_cell = []
        elif tag == "li" and not self._in_table:
            self._text_buf.append("\n- ")
        elif tag in ("p", "br", "div") and not self._in_table:
            if self._text_buf and not self._text_buf[-1].endswith("\n"):
                self._text_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("h1", "h2", "h3", "h4") and self._in_heading == tag:
            heading = " ".join("".join(self._heading_buf).split()).strip()
            if heading:
                if tag == "h1" and not self.title:
                    self.title = heading
                self._current_section = heading
            self._in_heading = None
            self._heading_buf = []
        elif tag in ("th", "td") and self._in_table:
            cell_text = " ".join("".join(self._current_cell).split()).strip()
            self._current_row.append(cell_text)
            self._in_cell = False
            self._current_cell = []
        elif tag == "tr" and self._in_table:
            if any(c for c in self._current_row):
                self._table_rows.append(self._current_row)
            self._current_row = []
        elif tag == "table" and self._in_table:
            self._in_table = False
            md_table = _rows_to_markdown_table(self._table_rows)
            if md_table:
                self.blocks.append((self._current_section, "table", md_table))
            self._table_rows = []
        elif tag in ("p", "ul", "ol") and not self._in_table:
            self._flush_text()

        if self._tag_stack:
            self._tag_stack.pop()

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._in_heading:
            self._heading_buf.append(data)
        elif self._in_table and self._in_cell:
            self._current_cell.append(data)
        elif not self._in_table and not any(t in ("script", "style", "head") for t in self._tag_stack):
            self._text_buf.append(data)

    def _flush_text(self) -> None:
        raw = "".join(self._text_buf)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        cleaned = "\n".join(line for line in lines if line).strip()
        self._text_buf = []
        if cleaned:
            self.blocks.append((self._current_section, "text", cleaned))

    def close(self) -> None:
        super().close()
        self._flush_text()


def _build_chunks_from_blocks(
    blocks: List[Tuple[str, str, str]],
    doc_id: str,
    title: str,
    effective_date: str,
    authority_level: str,
    source_file: str,
    extra_metadata: Dict[str, str],
    max_chars: int,
    overlap_chars: int,
) -> List[Chunk]:
    chunks: List[Chunk] = []
    chunk_idx = 0
    for section_header, block_type, content in blocks:
        if block_type == "table":
            chunk_idx += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::chunk_{chunk_idx:04d}",
                    doc_id=doc_id,
                    section_header=section_header,
                    effective_date=effective_date,
                    authority_level=authority_level,
                    content=content,
                    chunk_type="table",
                    chunk_index=chunk_idx,
                    source_file=source_file,
                    title=title,
                    extra_metadata=extra_metadata,
                )
            )
        else:
            for piece in _split_text_with_overlap(content, max_chars=max_chars, overlap_chars=overlap_chars):
                chunk_idx += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}::chunk_{chunk_idx:04d}",
                        doc_id=doc_id,
                        section_header=section_header,
                        effective_date=effective_date,
                        authority_level=authority_level,
                        content=piece,
                        chunk_type="text",
                        chunk_index=chunk_idx,
                        source_file=source_file,
                        title=title,
                        extra_metadata=extra_metadata,
                    )
                )
    return chunks


def parse_markdown_file(path: Path, max_chars: int = 1000, overlap_chars: int = 150) -> List[Chunk]:
    raw = path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw)
    doc_id = meta.get("doc_id") or path.stem
    title = meta.get("title") or doc_id
    default_section = meta.get("section_header") or meta.get("section") or "Document"
    effective_date = _extract_date(meta.get("effective_date"), raw)
    authority_level = _normalize_authority(meta.get("authority_level"), raw)
    extra = {k: v for k, v in meta.items() if k not in {"doc_id", "title", "section", "section_header", "effective_date", "authority_level"}}

    blocks: List[Tuple[str, str, str]] = []
    for section_header, section_body in _split_markdown_sections(body, default_section=default_section):
        for btype, bcontent in _extract_markdown_blocks(section_body):
            blocks.append((section_header, btype, bcontent))

    return _build_chunks_from_blocks(
        blocks=blocks,
        doc_id=doc_id,
        title=title,
        effective_date=effective_date,
        authority_level=authority_level,
        source_file=path.name,
        extra_metadata=extra,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )


def parse_html_file(path: Path, max_chars: int = 1000, overlap_chars: int = 150) -> List[Chunk]:
    raw = path.read_text(encoding="utf-8")
    parser = _HTMLStructureParser()
    parser.feed(raw)
    parser.close()

    meta = parser.meta
    doc_id = meta.get("doc_id") or path.stem
    title = meta.get("title") or parser.title or doc_id
    effective_date = _extract_date(meta.get("effective_date"), raw)
    authority_level = _normalize_authority(meta.get("authority_level"), raw)
    extra = {k: v for k, v in meta.items() if k not in {"doc_id", "title", "section", "section_header", "effective_date", "authority_level"}}

    return _build_chunks_from_blocks(
        blocks=parser.blocks,
        doc_id=doc_id,
        title=title,
        effective_date=effective_date,
        authority_level=authority_level,
        source_file=path.name,
        extra_metadata=extra,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )


def _split_plain_sections(text: str, default_section: str = "Document") -> List[Tuple[str, str]]:
    """Detect numbered or uppercase section headings in plain/PDF text."""
    lines = text.splitlines()
    sections: List[Tuple[str, List[str]]] = []
    current_header = default_section
    buf: List[str] = []

    heading_re = re.compile(r"^(\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}|[A-Z][A-Z0-9\s,&/-]{4,60})$")
    for line in lines:
        stripped = line.strip()
        if stripped and heading_re.match(stripped) and not stripped.endswith("."):
            if "\n".join(buf).strip():
                sections.append((current_header, buf))
            current_header = stripped
            buf = []
        else:
            buf.append(line)

    if "\n".join(buf).strip():
        sections.append((current_header, buf))
    return [(hdr, "\n".join(b).strip()) for hdr, b in sections]


def parse_text_file(path: Path, max_chars: int = 1000, overlap_chars: int = 150) -> List[Chunk]:
    raw = path.read_text(encoding="utf-8")
    meta, body = _parse_leading_kv_headers(raw)
    doc_id = meta.get("doc_id") or path.stem
    title = meta.get("title") or doc_id
    default_section = meta.get("section_header") or meta.get("section") or "Document"
    effective_date = _extract_date(meta.get("effective_date"), raw)
    authority_level = _normalize_authority(meta.get("authority_level"), raw)

    blocks: List[Tuple[str, str, str]] = []
    for section_header, section_body in _split_plain_sections(body, default_section=default_section):
        for btype, bcontent in _extract_markdown_blocks(section_body):
            blocks.append((section_header, btype, bcontent))

    return _build_chunks_from_blocks(
        blocks=blocks,
        doc_id=doc_id,
        title=title,
        effective_date=effective_date,
        authority_level=authority_level,
        source_file=path.name,
        extra_metadata={},
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )


def parse_pdf_file(path: Path, max_chars: int = 1000, overlap_chars: int = 150) -> List[Chunk]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pdf_meta = reader.metadata or {}
    pages_text: List[Tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages_text.append((page_num, txt))

    full_text = "\n\n".join(t for _, t in pages_text)
    kv_meta, _ = _parse_leading_kv_headers(full_text)
    doc_id = kv_meta.get("doc_id") or path.stem
    title = kv_meta.get("title") or str(pdf_meta.get("/Title") or doc_id)
    effective_date = _extract_date(kv_meta.get("effective_date"), full_text)
    authority_level = _normalize_authority(kv_meta.get("authority_level"), full_text)

    blocks: List[Tuple[str, str, str]] = []
    for page_num, page_txt in pages_text:
        default_section = f"Page {page_num}"
        for section_header, section_body in _split_plain_sections(page_txt, default_section=default_section):
            for btype, bcontent in _extract_markdown_blocks(section_body):
                blocks.append((section_header, btype, bcontent))

    return _build_chunks_from_blocks(
        blocks=blocks,
        doc_id=doc_id,
        title=title,
        effective_date=effective_date,
        authority_level=authority_level,
        source_file=path.name,
        extra_metadata={"page_count": str(len(reader.pages))},
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )


def parse_document(path: Path, max_chars: int = 1000, overlap_chars: int = 150) -> List[Chunk]:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return parse_markdown_file(path, max_chars=max_chars, overlap_chars=overlap_chars)
    if suffix in {".html", ".htm"}:
        return parse_html_file(path, max_chars=max_chars, overlap_chars=overlap_chars)
    if suffix == ".pdf":
        return parse_pdf_file(path, max_chars=max_chars, overlap_chars=overlap_chars)
    if suffix == ".txt":
        return parse_text_file(path, max_chars=max_chars, overlap_chars=overlap_chars)
    raise ValueError(f"Unsupported file format: {path.suffix}")


def ingest_directory(
    input_dir: Path,
    max_chars: int = 1000,
    overlap_chars: int = 150,
) -> Tuple[List[Dict], int]:
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    chunks: List[Dict] = []
    for file_path in files:
        for chunk in parse_document(file_path, max_chars=max_chars, overlap_chars=overlap_chars):
            chunks.append(chunk.to_dict())
    return chunks, len(files)


def write_chunks_jsonl(chunks: List[Dict], output_file: Path) -> None:
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Structure-aware ingestion pipeline for clinical/regulatory docs.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"), help="Directory containing raw source files.")
    parser.add_argument("--output-file", type=Path, default=Path("data/processed/chunks.jsonl"), help="Output JSONL path.")
    parser.add_argument("--max-chars", type=int, default=1000, help="Maximum characters per prose chunk.")
    parser.add_argument("--overlap-chars", type=int, default=150, help="Character overlap between consecutive prose chunks.")
    args = parser.parse_args()

    chunks, file_count = ingest_directory(args.input_dir, max_chars=args.max_chars, overlap_chars=args.overlap_chars)
    write_chunks_jsonl(chunks, args.output_file)
    table_count = sum(1 for c in chunks if c.get("chunk_type") == "table")
    if file_count == 0:
        print(f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {args.input_dir}.")
        print(f"Wrote empty output file: {args.output_file}")
    else:
        print(
            f"Ingested {file_count} document(s) -> {len(chunks)} chunk(s) "
            f"({table_count} Markdown table chunk(s)) saved to {args.output_file}"
        )


if __name__ == "__main__":
    main()
