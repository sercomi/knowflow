import pytest

from knowflow.domain.entities.organization import Organization


def test_organization_normalizes_name() -> None:
    organization = Organization(name="  Acme Inc.  ")

    assert organization.name == "Acme Inc."


def test_organization_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="Organization name"):
        Organization(name="  ")
