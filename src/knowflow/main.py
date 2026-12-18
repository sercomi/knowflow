from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from openai import AsyncOpenAI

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
from knowflow.presentation.api.routes.v1.evaluation import router as evaluation_router
from knowflow.presentation.api.routes.v1.organizations import (
    router as organizations_router,
)
from knowflow.presentation.api.routes.v1.rag import router as rag_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = create_database_engine(settings.database_url)
    app.state.session_factory = create_session_factory(engine)

    app.state.document_storage = LocalDocumentStorage(
        base_path=settings.document_storage_path,
    )
    app.state.max_document_size_bytes = settings.max_document_size_bytes
    app.state.openai_client = None

    if settings.openai_api_key:
        app.state.openai_client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.openai_timeout,
            max_retries=settings.openai_max_retries,
        )

    try:
        yield
    finally:
        if app.state.openai_client is not None:
            await app.state.openai_client.close()

        await engine.dispose()


app = FastAPI(
    title="KnowFlow",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(auth_router)
app.include_router(organizations_router)
app.include_router(documents_router)
app.include_router(rag_router)
app.include_router(evaluation_router)
