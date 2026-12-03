from typing import Protocol


class DocumentTextNormalizer(Protocol):
    def normalize(self, text: str) -> str: ...
