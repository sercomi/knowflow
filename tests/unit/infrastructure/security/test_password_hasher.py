import pytest

from knowflow.infrastructure.security.password_hasher import (
    Argon2PasswordHasher,
)


@pytest.fixture
def hasher() -> Argon2PasswordHasher:
    return Argon2PasswordHasher()


def test_hash_password(hasher: Argon2PasswordHasher) -> None:
    hashed = hasher.hash("correct-password")

    assert hashed != "correct-password"
    assert hashed.startswith("$argon2id$")


def test_verify_correct_password(hasher: Argon2PasswordHasher) -> None:
    hashed = hasher.hash("correct-password")

    assert hasher.verify("correct-password", hashed) is True


def test_verify_incorrect_password(hasher: Argon2PasswordHasher) -> None:
    hashed = hasher.hash("correct-password")

    assert hasher.verify("wrong-password", hashed) is False


def test_verify_invalid_hash(hasher: Argon2PasswordHasher) -> None:
    assert hasher.verify("password", "invalid-hash") is False


def test_hash_empty_password_raises(
    hasher: Argon2PasswordHasher,
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        hasher.hash("")


def test_verify_empty_password_returns_false(
    hasher: Argon2PasswordHasher,
) -> None:
    assert hasher.verify("", "some-hash") is False
