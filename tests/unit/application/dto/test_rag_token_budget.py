import pytest

from knowflow.application.dto.rag_token_budget import RAGTokenBudget


def test_create_rag_token_budget() -> None:
    budget = RAGTokenBudget(
        max_context_tokens=6000,
        max_output_tokens=2000,
        safety_margin_tokens=256,
    )

    assert budget.max_context_tokens == 6000
    assert budget.max_output_tokens == 2000
    assert budget.safety_margin_tokens == 256


def test_create_rag_token_budget_uses_default_safety_margin() -> None:
    budget = RAGTokenBudget(
        max_context_tokens=6000,
        max_output_tokens=2000,
    )

    assert budget.safety_margin_tokens == 256


@pytest.mark.parametrize("value", [0, -1])
def test_rejects_invalid_max_context_tokens(value: int) -> None:
    with pytest.raises(
        ValueError,
        match="max_context_tokens must be greater than or equal to 1",
    ):
        RAGTokenBudget(
            max_context_tokens=value,
            max_output_tokens=2000,
        )


@pytest.mark.parametrize("value", [0, -1])
def test_rejects_invalid_max_output_tokens(value: int) -> None:
    with pytest.raises(
        ValueError,
        match="max_output_tokens must be greater than or equal to 1",
    ):
        RAGTokenBudget(
            max_context_tokens=6000,
            max_output_tokens=value,
        )


@pytest.mark.parametrize("value", [-1, -100])
def test_rejects_invalid_safety_margin_tokens(value: int) -> None:
    with pytest.raises(
        ValueError,
        match="safety_margin_tokens must be greater than or equal to 0",
    ):
        RAGTokenBudget(
            max_context_tokens=6000,
            max_output_tokens=2000,
            safety_margin_tokens=value,
        )


def test_rag_token_budget_is_immutable() -> None:
    budget = RAGTokenBudget(
        max_context_tokens=6000,
        max_output_tokens=2000,
    )

    with pytest.raises(AttributeError):
        budget.max_context_tokens = 3000  # type: ignore[misc]
