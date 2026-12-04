import pytest
import tiktoken

from knowflow.infrastructure.llm.tiktoken_token_counter import (
    TiktokenTokenCounter,
)


@pytest.fixture
def token_counter() -> TiktokenTokenCounter:
    return TiktokenTokenCounter()


def test_count_tokens_with_known_model(
    token_counter: TiktokenTokenCounter,
) -> None:
    text = "Hello, world!"
    encoding = tiktoken.encoding_for_model("gpt-4o")

    assert token_counter.count_tokens(text, "gpt-4o") == len(encoding.encode(text))


def test_count_tokens_with_unknown_model_uses_fallback(
    token_counter: TiktokenTokenCounter,
) -> None:
    text = "Hello, world!"
    encoding = tiktoken.get_encoding("cl100k_base")

    assert token_counter.count_tokens(text, "unknown-model") == len(
        encoding.encode(text)
    )


def test_count_tokens_with_empty_text(
    token_counter: TiktokenTokenCounter,
) -> None:
    assert token_counter.count_tokens("", "gpt-4o") == 0


def test_count_tokens_with_unicode_text(
    token_counter: TiktokenTokenCounter,
) -> None:
    text = "KnowFlow: gestión documental e inteligencia artificial."
    encoding = tiktoken.encoding_for_model("gpt-4o")

    assert token_counter.count_tokens(text, "gpt-4o") == len(encoding.encode(text))


def test_count_tokens_with_fallback_model(
    token_counter: TiktokenTokenCounter,
) -> None:
    text = "Testing fallback encoding."
    encoding = tiktoken.get_encoding("cl100k_base")

    assert token_counter.count_tokens(text, "unsupported-model") == len(
        encoding.encode(text)
    )
