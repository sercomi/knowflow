from enum import StrEnum


class MetricComparisonStatus(StrEnum):
    IMPROVED = "improved"
    REGRESSION = "regression"
    UNCHANGED = "unchanged"
    NOT_COMPARABLE = "not_comparable"
