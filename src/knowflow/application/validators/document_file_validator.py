from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import magic


@dataclass(frozen=True, slots=True)
class ValidatedDocumentFile:
    content_type: str


class DocumentFileValidator:
    _SUPPORTED_TYPES = {
        ".pdf": "application/pdf",
        ".txt": "text/plain",
        ".docx": (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
    }

    _DOCX_MIME_TYPES = {
        "application/zip",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }

    def __init__(self, *, max_size_bytes: int) -> None:
        if max_size_bytes <= 0:
            raise ValueError("Maximum file size must be greater than zero")

        self._max_size_bytes = max_size_bytes

    def validate(
        self,
        *,
        filename: str,
        content: bytes,
    ) -> ValidatedDocumentFile:
        if not content:
            raise ValueError("Document cannot be empty")

        if len(content) > self._max_size_bytes:
            raise ValueError("Document exceeds maximum allowed size")

        extension = Path(filename).suffix.lower()
        expected_content_type = self._SUPPORTED_TYPES.get(extension)

        if expected_content_type is None:
            raise ValueError("Unsupported document extension")

        detected_type = magic.from_buffer(content, mime=True)

        if extension == ".pdf":
            self._validate_pdf(content, detected_type)
        elif extension == ".txt":
            self._validate_txt(content, detected_type)
        elif extension == ".docx":
            self._validate_docx(content, detected_type)

        return ValidatedDocumentFile(
            content_type=expected_content_type,
        )

    @staticmethod
    def _validate_pdf(content: bytes, detected_type: str) -> None:
        if detected_type != "application/pdf":
            raise ValueError("Invalid PDF content")

        if not content.startswith(b"%PDF-"):
            raise ValueError("Invalid PDF signature")

    @staticmethod
    def _validate_txt(content: bytes, detected_type: str) -> None:
        if b"\x00" in content:
            raise ValueError("Invalid text file content: null bytes")

        try:
            content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(
                "Invalid text file content: encoding must be UTF-8"
            ) from exc

        if detected_type != "text/plain":
            raise ValueError("Invalid text file content")

    def _validate_docx(self, content: bytes, detected_type: str) -> None:
        if detected_type not in self._DOCX_MIME_TYPES:
            raise ValueError("Invalid DOCX content")

        try:
            with ZipFile(BytesIO(content)) as archive:
                names = set(archive.namelist())

                if (
                    "[Content_Types].xml" not in names
                    or "word/document.xml" not in names
                ):
                    raise ValueError("Invalid DOCX structure")

        except BadZipFile as exc:
            raise ValueError("Invalid DOCX archive") from exc
