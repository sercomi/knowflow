from knowflow.application.dto.rag_token_budget import RAGTokenBudget
from knowflow.application.ports.token_counter import TokenCounter


class RAGTokenBudgetCalculator:
    def __init__(
        self,
        *,
        token_counter: TokenCounter,
    ) -> None:
        self._token_counter = token_counter

    def calculate(
        self,
        *,
        system_prompt: str,
        user_prompt_template: str,
        query: str,
        evidence_ids: str,
        model: str,
        budget: RAGTokenBudget,
        model_context_window: int,
    ) -> int:
        if not system_prompt.strip():
            raise ValueError("system_prompt must not be empty")

        if not user_prompt_template.strip():
            raise ValueError("user_prompt_template must not be empty")

        if not query.strip():
            raise ValueError("query must not be empty")

        if not model.strip():
            raise ValueError("model must not be empty")

        if model_context_window < 1:
            raise ValueError("model_context_window must be greater than or equal to 1")

        user_prompt = user_prompt_template.format(
            query=query.strip(),
            context="",
            evidence_ids=evidence_ids,
        )

        prompt_tokens = self._token_counter.count_tokens(
            f"{system_prompt}\n{user_prompt}",
            model,
        )

        available_tokens = (
            model_context_window
            - prompt_tokens
            - budget.max_output_tokens
            - budget.safety_margin_tokens
        )

        context_budget = min(
            budget.max_context_tokens,
            available_tokens,
        )

        if context_budget < 1:
            raise ValueError("Insufficient token budget for context")

        return context_budget
