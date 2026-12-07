from unittest.mock import Mock

import pytest

from knowflow.application.dto.rag_token_budget import RAGTokenBudget
from knowflow.application.services.rag_token_budget_calculator import (
    RAGTokenBudgetCalculator,
)


@pytest.fixture
def token_counter() -> Mock:
    counter = Mock()
    counter.count_tokens.return_value = 100
    return counter


@pytest.fixture
def calculator(token_counter: Mock) -> RAGTokenBudgetCalculator:
    return RAGTokenBudgetCalculator(token_counter=token_counter)


@pytest.fixture
def budget() -> RAGTokenBudget:
    return RAGTokenBudget(
        max_context_tokens=6000,
        max_output_tokens=2000,
        safety_margin_tokens=256,
    )


@pytest.fixture
def calculation_params(budget: RAGTokenBudget) -> dict:
    return {
        "system_prompt": "System instructions",
        "user_prompt_template": (
            "## Question\n{query}\n\n"
            "## Evidence\n{context}\n\n"
            "## Allowed evidence IDs\n{evidence_ids}"
        ),
        "query": "What is KnowFlow?",
        "evidence_ids": "ev_001, ev_002",
        "model": "gpt-4.1-mini",
        "budget": budget,
        "model_context_window": 128000,
    }


def test_calculate_returns_configured_context_budget(
    calculator: RAGTokenBudgetCalculator,
    calculation_params: dict,
) -> None:
    result = calculator.calculate(**calculation_params)

    assert result == 6000


def test_calculate_respects_model_context_window(
    calculator: RAGTokenBudgetCalculator,
    calculation_params: dict,
    token_counter: Mock,
) -> None:
    token_counter.count_tokens.return_value = 1000
    calculation_params["model_context_window"] = 4000

    result = calculator.calculate(**calculation_params)

    assert result == 744


def test_calculate_uses_lower_context_limit(
    calculator: RAGTokenBudgetCalculator,
    calculation_params: dict,
) -> None:
    result = calculator.calculate(**calculation_params)

    assert result == calculation_params["budget"].max_context_tokens


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("system_prompt", "", "system_prompt must not be empty"),
        ("user_prompt_template", "", "user_prompt_template must not be empty"),
        ("query", "", "query must not be empty"),
        ("model", "", "model must not be empty"),
    ],
)
def test_calculate_rejects_empty_inputs(
    calculator: RAGTokenBudgetCalculator,
    calculation_params: dict,
    field: str,
    value: str,
    message: str,
) -> None:
    calculation_params[field] = value

    with pytest.raises(ValueError, match=message):
        calculator.calculate(**calculation_params)


@pytest.mark.parametrize("value", [0, -1])
def test_calculate_rejects_invalid_model_context_window(
    calculator: RAGTokenBudgetCalculator,
    calculation_params: dict,
    value: int,
) -> None:
    calculation_params["model_context_window"] = value

    with pytest.raises(
        ValueError,
        match="model_context_window must be greater than or equal to 1",
    ):
        calculator.calculate(**calculation_params)


def test_calculate_rejects_insufficient_token_budget(
    calculator: RAGTokenBudgetCalculator,
    calculation_params: dict,
    token_counter: Mock,
) -> None:
    token_counter.count_tokens.return_value = 1000
    calculation_params["model_context_window"] = 3000

    with pytest.raises(
        ValueError,
        match="Insufficient token budget for context",
    ):
        calculator.calculate(**calculation_params)


def test_calculate_counts_rendered_prompt(
    calculator: RAGTokenBudgetCalculator,
    calculation_params: dict,
    token_counter: Mock,
) -> None:
    calculator.calculate(**calculation_params)

    token_counter.count_tokens.assert_called_once_with(
        (
            "System instructions\n"
            "## Question\nWhat is KnowFlow?\n\n"
            "## Evidence\n\n\n"
            "## Allowed evidence IDs\nev_001, ev_002"
        ),
        "gpt-4.1-mini",
    )
