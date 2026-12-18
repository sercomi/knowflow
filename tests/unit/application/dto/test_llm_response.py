import pytest

from knowflow.application.dto.llm_response import LLMResponse


def create_llm_response(**overrides: object) -> LLMResponse:
    values: dict[str, object] = {
        "provider": "fake",
        "content": "Python is a programming language.",
        "evidence_ids": ("E1", "E2"),
        "abstained": False,
        "model": "test-model",
        "input_tokens": 150,
        "output_tokens": 80,
        "latency_ms": 1200,
    }
    values.update(overrides)
    return LLMResponse(**values)  # type: ignore[arg-type]


def test_create_llm_response() -> None:
    response = create_llm_response()

    assert response.content == "Python is a programming language."
    assert response.evidence_ids == ("E1", "E2")
    assert response.abstained is False
    assert response.model == "test-model"
    assert response.input_tokens == 150
    assert response.output_tokens == 80
    assert response.latency_ms == 1200


@pytest.mark.parametrize("abstained", [True, False])
def test_llm_response_accepts_abstained_values(abstained: bool) -> None:
    response = create_llm_response(abstained=abstained)

    assert response.abstained is abstained


@pytest.mark.parametrize("abstained", [None, 0, 1, "true", "false"])
def test_llm_response_rejects_non_boolean_abstained(abstained: object) -> None:
    with pytest.raises(TypeError, match="abstained must be a boolean"):
        create_llm_response(abstained=abstained)


@pytest.mark.parametrize("content", ["", " ", "   "])
def test_llm_response_rejects_empty_content(content: str) -> None:
    with pytest.raises(ValueError, match="content must not be empty"):
        create_llm_response(content=content)


@pytest.mark.parametrize("model", ["", " ", "   "])
def test_llm_response_rejects_empty_model(model: str) -> None:
    with pytest.raises(ValueError, match="model must not be empty"):
        create_llm_response(model=model)


@pytest.mark.parametrize(
    "evidence_ids",
    [
        ("E1", ""),
        ("E1", " "),
        ("",),
    ],
)
def test_llm_response_rejects_empty_evidence_ids(
    evidence_ids: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError, match="evidence_ids must not contain empty"):
        create_llm_response(evidence_ids=evidence_ids)


def test_llm_response_rejects_duplicate_evidence_ids() -> None:
    with pytest.raises(
        ValueError,
        match="evidence_ids must not contain duplicates",
    ):
        create_llm_response(evidence_ids=("E1", "E1"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input_tokens", -1),
        ("output_tokens", -1),
        ("latency_ms", -1),
    ],
)
def test_llm_response_rejects_negative_metrics(
    field: str,
    value: int,
) -> None:
    with pytest.raises(ValueError):
        create_llm_response(**{field: value})


def test_llm_response_accepts_zero_metrics() -> None:
    response = create_llm_response(
        input_tokens=0,
        output_tokens=0,
        latency_ms=0,
        evidence_ids=(),
    )

    assert response.input_tokens == 0
    assert response.output_tokens == 0
    assert response.latency_ms == 0
    assert response.evidence_ids == ()


def test_llm_response_is_immutable() -> None:
    response = create_llm_response()

    with pytest.raises(AttributeError):
        response.content = "Another answer"  # type: ignore[misc]
