from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from knowflow.domain.value_objects.extracted_page import ExtractedPage


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    text: str
    pages: tuple[ExtractedPage, ...]
    source_filename: str
    content_type: str
    extraction_method: Literal["pymupdf", "python-docx", "utf-8"]
    extracted_at: datetime
    character_count: int

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("Extracted text cannot be empty")

        if not self.source_filename.strip():
            raise ValueError("Source filename cannot be empty")

        if not self.content_type.strip():
            raise ValueError("Content type cannot be empty")

        if self.extracted_at.tzinfo is None:
            raise ValueError("Extracted timestamp must be timezone-aware")

        if self.character_count != len(self.text):
            raise ValueError("Character count does not match extracted text")

        if self.character_count <= 0:
            raise ValueError("Character count must be greater than zero")
