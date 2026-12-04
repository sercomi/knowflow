import pytest

from knowflow.application.dto.llm_request import LLMRequest


def create_llm_request(**overrides: object) -> LLMRequest:
    values: dict[str, object] = {
        "system_prompt": "You are a helpful assistant.",
        "user_prompt": "What is Python?",
        "model": "test-model",
        "temperature": 0.0,
        "max_tokens": 2000,
    }
    values.update(overrides)
    return LLMRequest(**values)  # type: ignore[arg-type]


def test_create_llm_request() -> None:
    request = create_llm_request()

    assert request.system_prompt == "You are a helpful assistant."
    assert request.user_prompt == "What is Python?"
    assert request.model == "test-model"
    assert request.temperature == 0.0
    assert request.max_tokens == 2000


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("system_prompt", ""),
        ("system_prompt", " "),
        ("user_prompt", ""),
        ("user_prompt", " "),
        ("model", ""),
        ("model", " "),
    ],
)
def test_llm_request_rejects_empty_required_fields(
    field: str,
    value: str,
) -> None:
    with pytest.raises(ValueError):
        create_llm_request(**{field: value})


@pytest.mark.parametrize("temperature", [-0.1, 2.1, -1.0, 3.0])
def test_llm_request_rejects_invalid_temperature(
    temperature: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="temperature must be between 0.0 and 2.0",
    ):
        create_llm_request(temperature=temperature)


@pytest.mark.parametrize("max_tokens", [0, -1, -100])
def test_llm_request_rejects_invalid_max_tokens(
    max_tokens: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="max_tokens must be greater than or equal to 1",
    ):
        create_llm_request(max_tokens=max_tokens)


@pytest.mark.parametrize("temperature", [0.0, 1.0, 2.0])
def test_llm_request_accepts_temperature_boundaries(
    temperature: float,
) -> None:
    request = create_llm_request(temperature=temperature)

    assert request.temperature == temperature


def test_llm_request_is_immutable() -> None:
    request = create_llm_request()

    with pytest.raises(AttributeError):
        request.model = "another-model"  # type: ignore[misc]
