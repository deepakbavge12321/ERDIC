import re
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from erdic.core.config import Settings
from erdic.core.errors import ErdicError


@dataclass(frozen=True)
class Span:
    text: str
    page: int | None = None
    section: str | None = None


def clean(text: str, *, unwrap: bool) -> str:
    text = unicodedata.normalize("NFKC", re.sub(r"[\u200b-\u200d\ufeff]", "", text))
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if unwrap:
        text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
        text = "\n\n".join(" ".join(part.split()) for part in re.split(r"\n\s*\n", text))
    return text.strip()


def markdown_spans(text: str) -> Iterator[Span]:
    headings: list[tuple[int, str]] = []
    lines: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence is not None:
            lines.append(line)
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = None
            continue
        if marker:
            fence = marker[1]
            lines.append(line)
            continue
        heading = re.match(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading:
            if any(item.strip() for item in lines):
                yield Span("\n".join(lines).strip(), section=" > ".join(name for _, name in headings) or None)
            level = len(heading[1])
            headings = [item for item in headings if item[0] < level]
            headings.append((level, clean(heading[2], unwrap=False)))
            lines = []
        else:
            lines.append(clean(line, unwrap=False) if line.strip() and not line.startswith((" ", "\t")) else line)
    if any(item.strip() for item in lines):
        yield Span("\n".join(lines).strip(), section=" > ".join(name for _, name in headings) or None)


def parse_file(path: Path, media_type: str) -> tuple[list[Span], int | None, dict[str, Any]]:
    try:
        if media_type == "application/pdf":
            with path.open("rb") as stream:
                reader = PdfReader(stream)
                spans = [Span(clean(page.extract_text() or "", unwrap=True), i)
                         for i, page in enumerate(reader.pages, 1)]
                metadata = {str(k).lstrip("/").lower(): str(v) for k, v in (reader.metadata or {}).items()}
            if not any(span.text for span in spans):
                raise ErdicError("empty_document", "PDF has no extractable text and needs OCR", 422)
            return spans, len(spans), {"pdf": metadata}
        text = path.read_text(encoding="utf-8")
        if media_type == "text/markdown":
            return list(markdown_spans(text)), None, {}
        return [Span(clean(text, unwrap=True))], None, {}
    except (PyPdfError, UnicodeError, ValueError, RecursionError) as exc:
        raise ErdicError("parse_failed", "could not parse this document", 422) from exc


def token_counter(settings: Settings) -> Callable[[str], int]:
    if settings.tokenizer == "tiktoken":
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(encoding.encode_ordinary(text))
    return lambda text: sum(max(1, (len(word) + 3) // 4) for word in re.findall(r"\w+|[^\w\s]", text))


def chunk_spans(spans: list[Span], settings: Settings) -> list[dict[str, Any]]:
    count = token_counter(settings)
    budget = settings.chunk_size_tokens
    overlap = settings.chunk_overlap_tokens
    chunks: list[dict[str, Any]] = []
    offset = 0
    for span in spans:
        boundaries = [0, *(match.end() for match in re.finditer(r"(?<=[.!?])\s+|\n{2,}", span.text)), len(span.text)]
        pieces: list[tuple[int, int]] = []
        for start, end in zip(boundaries, boundaries[1:]):
            while count(span.text[start:end]) > budget:
                # Find a fitting character window, then prefer a word boundary.
                low, high = start + 1, end
                while low < high:
                    middle = (low + high + 1) // 2
                    if count(span.text[start:middle]) <= budget:
                        low = middle
                    else:
                        high = middle - 1
                word_end = span.text.rfind(" ", start, low)
                split = word_end + 1 if word_end > start else low
                pieces.append((start, split))
                start = split
            if span.text[start:end].strip():
                pieces.append((start, end))
        first = 0
        for last in range(len(pieces)):
            start, end = pieces[first][0], pieces[last][1]
            if last and count(span.text[start:end]) > budget:
                first = last
                while first > 0 and count(span.text[pieces[first - 1][0]:pieces[last - 1][1]]) <= overlap:
                    if count(span.text[pieces[first - 1][0]:end]) > budget:
                        break
                    first -= 1
            if last + 1 < len(pieces) and count(span.text[pieces[first][0]:pieces[last + 1][1]]) <= budget:
                continue
            start = pieces[first][0]
            raw = span.text[start:end]
            content = raw.strip()
            chunks.append({
                "position": len(chunks), "content": content, "page_number": span.page, "section": span.section,
                "start_char": offset + start + len(raw) - len(raw.lstrip()),
                "end_char": offset + start + len(raw.rstrip()), "token_count": count(content),
            })
        offset += len(span.text) + 2
    if not chunks:
        raise ErdicError("empty_document", "document has no extractable text", 422)
    return chunks
