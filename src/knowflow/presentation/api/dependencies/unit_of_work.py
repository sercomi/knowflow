from fastapi import Request

from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


def get_unit_of_work(request: Request) -> SqlAlchemyUnitOfWork:
    session_factory = request.app.state.session_factory

    return SqlAlchemyUnitOfWork(session_factory)
