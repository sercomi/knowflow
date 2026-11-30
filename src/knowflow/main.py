from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from knowflow.config import settings
from knowflow.infrastructure.database.session import (
    create_database_engine,
    create_session_factory,
)
from knowflow.presentation.api.routes.health import router as health_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = create_database_engine(settings.database_url)
    app.state.session_factory = create_session_factory(engine)

    try:
        yield
    finally:
        await engine.dispose()


app = FastAPI(
    title="KnowFlow",
    lifespan=lifespan,
)

app.include_router(health_router)
