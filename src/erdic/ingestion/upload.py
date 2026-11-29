import codecs
import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import IO
from uuid import UUID, uuid4

from fastapi import Request
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from sqlalchemy import Engine
from sqlalchemy.exc import IntegrityError

from erdic.core.config import Settings
from erdic.core.errors import ErdicError
from erdic.db.session import session_scope
from erdic.repositories.base import DocumentRepository
from erdic.schemas.research import DocumentView

SUPPORTED = {
    ".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown", ".markdown": "text/markdown",
}


@dataclass
class StoredFile:
    id: UUID
    path: Path
    storage_key: str
    title: str
    media_type: str
    content_hash: str
    byte_size: int


class Upload:
    def __init__(self, output: IO[bytes], limit: int) -> None:
        self.output, self.limit = output, limit
        self.field = bytearray()
        self.value = bytearray()
        self.headers: dict[bytes, bytes] = {}
        self.title = ""
        self.suffix = ""
        self.media_type = ""
        self.pdf_expected = False
        self.prefix = bytearray()
        self.digest = hashlib.sha256()
        self.decoder = codecs.getincrementaldecoder("utf-8")()
        self.size = 0
        self.complete = False
        self.ended = False

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self.field.extend(data[start:end])

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self.value.extend(data[start:end])

    def on_header_end(self) -> None:
        self.headers[bytes(self.field).lower()] = bytes(self.value)
        self.field.clear()
        self.value.clear()

    def on_part_begin(self) -> None:
        if self.title:
            raise ErdicError("invalid_upload", "send one file part", 422)
        self.headers.clear()

    def on_headers_finished(self) -> None:
        _, options = parse_options_header(self.headers.get(b"content-disposition"))
        filename = options.get(b"filename", b"").decode("utf-8", errors="replace")
        filename = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
        self.title = "".join(char for char in filename if char.isprintable())[:255]
        self.suffix = Path(filename).suffix.lower()
        media, _ = parse_options_header(self.headers.get(b"content-type"))
        self.pdf_expected = self.suffix == ".pdf" or media == b"application/pdf"
        if options.get(b"name") != b"file" or not self.title:
            raise ErdicError("invalid_upload", "multipart form requires a file field named file", 422)
        if self.suffix and self.suffix not in SUPPORTED:
            raise ErdicError("unsupported_format", "upload a PDF, text, or Markdown file", 415)

    def validate_text(self, data: bytes, *, final: bool = False) -> None:
        try:
            if b"\x00" in data:
                raise ValueError("NUL byte")
            self.decoder.decode(data, final=final)
        except (UnicodeError, ValueError) as exc:
            raise ErdicError("invalid_upload", "text files must contain UTF-8 without NUL bytes", 422) from exc

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        part = data[start:end]
        self.size += len(part)
        if self.size > self.limit:
            raise ErdicError("upload_too_large", "file exceeds the configured byte limit", 413)
        if not self.media_type:
            needed = 5 - len(self.prefix)
            self.prefix.extend(part[:needed])
            if len(self.prefix) == 5:
                self.detect_type()
                if self.media_type != "application/pdf":
                    self.validate_text(bytes(self.prefix))
                    self.validate_text(part[needed:])
        elif self.media_type != "application/pdf":
            self.validate_text(part)
        self.digest.update(part)
        self.output.write(part)

    def detect_type(self) -> None:
        if self.prefix == b"%PDF-":
            self.media_type, self.suffix = "application/pdf", ".pdf"
        elif self.pdf_expected:
            raise ErdicError("invalid_upload", "file lacks the PDF signature", 422)
        else:
            self.media_type = SUPPORTED.get(self.suffix, "text/plain")
            self.suffix = self.suffix or ".txt"

    def on_part_end(self) -> None:
        if not self.size:
            raise ErdicError("invalid_upload", "file is empty", 422)
        if not self.media_type:
            self.detect_type()
            self.validate_text(bytes(self.prefix))
        if self.media_type != "application/pdf":
            self.validate_text(b"", final=True)
        self.complete = True

    def on_end(self) -> None:
        self.ended = True


async def store_request(request: Request, settings: Settings) -> StoredFile:
    media, options = parse_options_header(request.headers.get("content-type"))
    boundary = options.get(b"boundary", b"")
    if media != b"multipart/form-data" or not 1 <= len(boundary) <= 70:
        raise ErdicError("invalid_upload", "expected multipart/form-data with a boundary", 415)
    root = settings.upload_dir
    id = uuid4()
    shard = root / id.hex[:2] / id.hex[2:4]
    shard.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=shard, delete=False) as output:
        temporary = Path(output.name)
        upload = Upload(output.file, settings.max_upload_bytes)
        callbacks = {
            name: getattr(upload, name) for name in dir(upload) if name.startswith("on_")
        }
        parser = MultipartParser(boundary, callbacks)
        try:
            total = 0
            async for part in request.stream():
                total += len(part)
                if total > settings.max_upload_bytes + 65536 or (not upload.title and total - len(part) > 65536):
                    raise ErdicError("upload_too_large", "multipart upload exceeds the configured limit", 413)
                parser.write(part)
            parser.finalize()
            if not upload.complete or not upload.ended:
                raise ErdicError("invalid_upload", "incomplete multipart upload", 422)
            output.close()
            path = shard / f"{id}{upload.suffix}"
            os.replace(temporary, path)
        except MultipartParseError as exc:
            raise ErdicError("invalid_upload", "invalid multipart upload", 422) from exc
        finally:
            output.close()
            temporary.unlink(missing_ok=True)
    return StoredFile(id, path, path.relative_to(root).as_posix(), upload.title, upload.media_type,
                      upload.digest.hexdigest(), upload.size)


def register_upload(engine: Engine, stored: StoredFile) -> tuple[DocumentView, bool]:
    committed = False
    try:
        try:
            with session_scope(engine) as session:
                row = DocumentRepository(session).create(
                    id=stored.id, title=stored.title, content_hash=stored.content_hash,
                    storage_key=stored.storage_key, media_type=stored.media_type, byte_size=stored.byte_size,
                )
                view = DocumentView.model_validate(row)
            committed = True
            return view, False
        except IntegrityError:
            with session_scope(engine) as session:
                winner = DocumentRepository(session).by_hash(stored.content_hash)
                if winner is None:
                    raise
                return DocumentView.model_validate(winner), True
    finally:
        if not committed:
            stored.path.unlink(missing_ok=True)
