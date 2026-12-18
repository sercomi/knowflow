from enum import StrEnum


class EvaluationComparisonStatus(StrEnum):
    IMPROVED = "improved"
    REGRESSION_DETECTED = "regression_detected"
    UNCHANGED = "unchanged"
    PARTIALLY_COMPARABLE = "partially_comparable"
