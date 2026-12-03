import re
import unicodedata


class DefaultDocumentTextNormalizer:
    _CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
    _EXCESSIVE_SPACES = re.compile(r"[^\S\n]+")
    _EXCESSIVE_NEWLINES = re.compile(r"\n{3,}")

    def normalize(self, text: str) -> str:
        normalized = unicodedata.normalize("NFC", text)

        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        normalized = self._CONTROL_CHARACTERS.sub("", normalized)
        normalized = self._EXCESSIVE_SPACES.sub(" ", normalized)
        normalized = self._EXCESSIVE_NEWLINES.sub("\n\n", normalized)

        return normalized.strip()
