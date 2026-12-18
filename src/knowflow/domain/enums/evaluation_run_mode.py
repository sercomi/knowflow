from enum import StrEnum


class EvaluationRunMode(StrEnum):
    FULL = "full"
    RETRIEVAL_ONLY = "retrieval_only"
    ANSWER_ONLY = "answer_only"
