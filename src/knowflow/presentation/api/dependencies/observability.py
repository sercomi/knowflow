from fastapi import Request

from knowflow.application.ports.metrics_recorder import MetricsRecorder
from knowflow.infrastructure.observability.safe_metrics_recorder import (
    SafeMetricsRecorder,
)
from knowflow.infrastructure.observability.sqlalchemy_metrics_recorder import (
    SqlAlchemyMetricsRecorder,
)


def get_metrics_recorder(request: Request) -> MetricsRecorder:
    recorder = SqlAlchemyMetricsRecorder(
        session_factory=request.app.state.session_factory,
    )

    return SafeMetricsRecorder(recorder)
