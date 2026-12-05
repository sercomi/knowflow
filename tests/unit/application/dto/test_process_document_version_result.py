from uuid import uuid4

import pytest

from knowflow.application.dto.process_document_version_result import (
    ProcessDocumentVersionResult,
)


def test_create_process_document_version_result() -> None:
    document_id = uuid4()
    document_version_id = uuid4()

    result = ProcessDocumentVersionResult(
        document_id=document_id,
        document_version_id=document_version_id,
        chunks_created=5,
    )

    assert result.document_id == document_id
    assert result.document_version_id == document_version_id
    assert result.chunks_created == 5


def test_create_result_with_zero_chunks() -> None:
    result = ProcessDocumentVersionResult(
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunks_created=0,
    )

    assert result.chunks_created == 0


def test_reject_negative_chunks_created() -> None:
    with pytest.raises(
        ValueError,
        match="chunks_created must be greater than or equal to 0",
    ):
        ProcessDocumentVersionResult(
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunks_created=-1,
        )
