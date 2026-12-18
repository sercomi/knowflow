"""allow cancelled evaluation runs

Revision ID: 325361018920
Revises: d1d7de6a5926
Create Date: 2026-12-17 19:57:24.462064

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "325361018920"
down_revision: str | Sequence[str] | None = "d1d7de6a5926"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint(
        "ck_evaluation_runs_status",
        "evaluation_runs",
        type_="check",
    )
    op.create_check_constraint(
        "ck_evaluation_runs_status",
        "evaluation_runs",
        "status IN ("
        "'running', 'completed', 'completed_with_errors', "
        "'failed', 'cancelled'"
        ")",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_evaluation_runs_status",
        "evaluation_runs",
        type_="check",
    )
    op.create_check_constraint(
        "ck_evaluation_runs_status",
        "evaluation_runs",
        "status IN ('running', 'completed', 'completed_with_errors', 'failed')",
    )
