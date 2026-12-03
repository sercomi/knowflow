from knowflow.application.ports.document_chunk_repository import (
    DocumentChunkRepository,
)


def test_repository_protocol_defines_expected_methods() -> None:
    expected_methods = {
        "create_many",
        "list_by_version",
        "delete_by_version",
    }

    assert expected_methods.issubset(DocumentChunkRepository.__dict__.keys())


def test_repository_protocol_cannot_be_instantiated() -> None:
    import pytest

    with pytest.raises(TypeError):
        DocumentChunkRepository()  # type: ignore[abstract]
