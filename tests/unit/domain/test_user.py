import pytest

from knowflow.domain.entities.user import User


def test_user_normalizes_email() -> None:
    user = User(
        email="  USER@Example.COM ",
        hashed_password="hashed-password",
    )

    assert user.email == "user@example.com"


def test_user_generates_uuid() -> None:
    user = User(
        email="user@example.com",
        hashed_password="hashed-password",
    )

    assert user.id is not None


def test_user_rejects_empty_email() -> None:
    with pytest.raises(ValueError, match="Email cannot be empty"):
        User(email="  ", hashed_password="hashed-password")


def test_user_rejects_empty_password_hash() -> None:
    with pytest.raises(ValueError, match="Hashed password"):
        User(email="user@example.com", hashed_password="")
