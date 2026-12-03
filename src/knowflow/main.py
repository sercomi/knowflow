from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from knowflow.config import settings
from knowflow.infrastructure.database.session import (
    create_database_engine,
    create_session_factory,
)
from knowflow.infrastructure.storage.local_document_storage import (
    LocalDocumentStorage,
)
from knowflow.presentation.api.routes.health import router as health_router
from knowflow.presentation.api.routes.v1.auth import router as auth_router
from knowflow.presentation.api.routes.v1.documents import (
    router as documents_router,
)
from knowflow.presentation.api.routes.v1.organizations import (
    router as organizations_router,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = create_database_engine(settings.database_url)
    app.state.session_factory = create_session_factory(engine)

    app.state.document_storage = LocalDocumentStorage(
        base_path=settings.document_storage_path,
    )
    app.state.max_document_size_bytes = settings.max_document_size_bytes

    try:
        yield
    finally:
        await engine.dispose()


app = FastAPI(
    title="KnowFlow",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(auth_router)
app.include_router(organizations_router)
app.include_router(documents_router)
