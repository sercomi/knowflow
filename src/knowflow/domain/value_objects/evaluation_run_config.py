import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})

    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)

    return value


def _has_string_keys(value: Any) -> bool:
    if isinstance(value, Mapping):
        return all(
            isinstance(key, str) and _has_string_keys(item)
            for key, item in value.items()
        )

    if isinstance(value, list):
        return all(_has_string_keys(item) for item in value)

    return True


@dataclass(frozen=True, slots=True)
class EvaluationRunConfig:
    snapshot: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, Mapping):
            raise ValueError("Configuration snapshot must be a mapping")

        if not self.snapshot:
            raise ValueError("Configuration snapshot cannot be empty")

        if not _has_string_keys(self.snapshot):
            raise ValueError("Configuration snapshot keys must be strings")

        try:
            serialized = json.dumps(
                dict(self.snapshot),
                allow_nan=False,
            )
            copied_snapshot = json.loads(serialized)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Configuration snapshot must contain valid JSON data"
            ) from exc

        object.__setattr__(
            self,
            "snapshot",
            _freeze(copied_snapshot),
        )
