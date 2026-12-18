import math
from collections.abc import Mapping
from typing import Any

from knowflow.application.dto.rag_config import RAGConfig
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)


class RAGConfigMapper:
    _ROOT_KEYS = frozenset({"retrieval", "generation"})
    _RETRIEVAL_KEYS = frozenset({"top_k"})
    _GENERATION_KEYS = frozenset(
        {
            "model",
            "model_context_window",
            "max_context_tokens",
            "max_output_tokens",
            "temperature",
        }
    )

    def map(self, config: EvaluationRunConfig) -> RAGConfig:
        snapshot = config.snapshot

        self._validate_keys(snapshot, self._ROOT_KEYS, "snapshot")

        retrieval = snapshot["retrieval"]
        generation = snapshot["generation"]

        if not isinstance(retrieval, Mapping):
            raise ValueError("retrieval configuration must be a mapping")

        if not isinstance(generation, Mapping):
            raise ValueError("generation configuration must be a mapping")

        self._validate_keys(
            retrieval,
            self._RETRIEVAL_KEYS,
            "retrieval",
        )
        self._validate_keys(
            generation,
            self._GENERATION_KEYS,
            "generation",
        )

        top_k = retrieval["top_k"]
        model = generation["model"]
        model_context_window = generation["model_context_window"]
        max_context_tokens = generation["max_context_tokens"]
        max_output_tokens = generation["max_output_tokens"]
        temperature = generation["temperature"]

        if type(top_k) is not int:
            raise ValueError("retrieval.top_k must be an integer")

        if top_k <= 0:
            raise ValueError("retrieval_limit must be positive")

        if not isinstance(model, str) or not model.strip():
            raise ValueError("generation.model must be a non-empty string")

        for key, value in (
            ("model_context_window", model_context_window),
            ("max_context_tokens", max_context_tokens),
            ("max_output_tokens", max_output_tokens),
        ):
            if type(value) is not int:
                raise ValueError(f"generation.{key} must be an integer")

            if value <= 0:
                raise ValueError(f"generation.{key} must be positive")

        if type(temperature) not in (int, float):
            raise ValueError("generation.temperature must be a number")

        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("generation.temperature must be between 0 and 2")

        return RAGConfig(
            model=model,
            model_context_window=model_context_window,
            max_context_tokens=max_context_tokens,
            max_output_tokens=max_output_tokens,
            temperature=float(temperature),
            retrieval_limit=top_k,
        )

    @staticmethod
    def _validate_keys(
        values: Mapping[str, Any],
        expected: frozenset[str],
        location: str,
    ) -> None:
        missing = expected - values.keys()
        unexpected = values.keys() - expected

        if missing:
            raise ValueError(
                f"Missing configuration keys in {location}: {sorted(missing)}"
            )

        if unexpected:
            raise ValueError(
                f"Unexpected configuration keys in {location}: {sorted(unexpected)}"
            )
