from argon2 import PasswordHasher as Argon2Hasher
from argon2.exceptions import (
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)


class Argon2PasswordHasher:
    def __init__(self) -> None:
        self._hasher = Argon2Hasher()

    def hash(self, password: str) -> str:
        if not password:
            raise ValueError("Password cannot be empty")

        return self._hasher.hash(password)

    def verify(self, password: str, hashed_password: str) -> bool:
        if not password:
            return False

        try:
            return self._hasher.verify(hashed_password, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False
