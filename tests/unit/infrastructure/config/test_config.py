import pytest

from knowflow.config import Settings


def test_default_openai_model() -> None:
    settings = Settings()

    assert settings.openai_model == "gpt-4.1-mini"


def test_default_openai_timeout() -> None:
    settings = Settings()

    assert settings.openai_timeout == 30.0


def test_default_openai_max_retries() -> None:
    settings = Settings()

    assert settings.openai_max_retries == 2


def test_openai_timeout_must_be_positive() -> None:
    with pytest.raises(ValueError):
        Settings(openai_timeout=0)


def test_openai_max_retries_cannot_be_negative() -> None:
    with pytest.raises(ValueError):
        Settings(openai_max_retries=-1)
