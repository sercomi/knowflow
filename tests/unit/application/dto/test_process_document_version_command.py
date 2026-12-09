from uuid import uuid4

from knowflow.application.dto.process_document_version_command import (
    ProcessDocumentVersionCommand,
)


def test_create_process_document_version_command() -> None:
    organization_id = uuid4()
    document_id = uuid4()
    document_version_id = uuid4()

    command = ProcessDocumentVersionCommand(
        organization_id=organization_id,
        document_id=document_id,
        document_version_id=document_version_id,
    )

    assert command.organization_id == organization_id
    assert command.document_id == document_id
    assert command.document_version_id == document_version_id


def test_process_document_version_command_is_immutable() -> None:
    command = ProcessDocumentVersionCommand(
        organization_id=uuid4(),
        document_id=uuid4(),
        document_version_id=uuid4(),
    )

    try:
        command.document_id = uuid4()  # type: ignore[misc]
    except AttributeError:
        pass
    else:
        raise AssertionError("Command must be immutable")
