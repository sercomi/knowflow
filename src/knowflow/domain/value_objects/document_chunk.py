from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    content: str
    chunk_index: int
    start_char: int
    end_char: int
    page_numbers: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError("Chunk content cannot be empty")

        if self.chunk_index < 0:
            raise ValueError("Chunk index cannot be negative")

        if self.start_char < 0:
            raise ValueError("Start character cannot be negative")

        if self.end_char <= self.start_char:
            raise ValueError("End character must be greater than start character")

        if len(self.content) != self.end_char - self.start_char:
            raise ValueError("Chunk content length does not match character positions")

        if any(page_number < 1 for page_number in self.page_numbers):
            raise ValueError("Page numbers must be greater than zero")

        if tuple(sorted(set(self.page_numbers))) != self.page_numbers:
            raise ValueError("Page numbers must be unique and ordered")
