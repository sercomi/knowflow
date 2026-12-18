"""add operation metric constraints

Revision ID: 4852cf9f08a1
Revises: 4a49c547b9ef
Create Date: 2026-12-10 12:28:51.776035

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "4852cf9f08a1"
down_revision: str | Sequence[str] | None = "4a49c547b9ef"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_check_constraint(
        "ck_operation_metrics_latency_non_negative",
        "operation_metrics",
        "latency_ms >= 0",
    )
    op.create_check_constraint(
        "ck_operation_metrics_input_tokens_non_negative",
        "operation_metrics",
        "input_tokens >= 0",
    )
    op.create_check_constraint(
        "ck_operation_metrics_output_tokens_non_negative",
        "operation_metrics",
        "output_tokens >= 0",
    )
    op.create_check_constraint(
        "ck_operation_metrics_cost_non_negative",
        "operation_metrics",
        "estimated_cost IS NULL OR estimated_cost >= 0",
    )
    op.create_check_constraint(
        "ck_operation_metrics_status_valid",
        "operation_metrics",
        "status IN ('success', 'error')",
    )
    op.create_check_constraint(
        "ck_operation_metrics_error_consistency",
        "operation_metrics",
        "(status = 'success' AND error_type IS NULL) OR "
        "(status = 'error' AND error_type IS NOT NULL AND error_type <> '')",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_operation_metrics_error_consistency",
        "operation_metrics",
        type_="check",
    )
    op.drop_constraint(
        "ck_operation_metrics_status_valid",
        "operation_metrics",
        type_="check",
    )
    op.drop_constraint(
        "ck_operation_metrics_cost_non_negative",
        "operation_metrics",
        type_="check",
    )
    op.drop_constraint(
        "ck_operation_metrics_output_tokens_non_negative",
        "operation_metrics",
        type_="check",
    )
    op.drop_constraint(
        "ck_operation_metrics_input_tokens_non_negative",
        "operation_metrics",
        type_="check",
    )
    op.drop_constraint(
        "ck_operation_metrics_latency_non_negative",
        "operation_metrics",
        type_="check",
    )
