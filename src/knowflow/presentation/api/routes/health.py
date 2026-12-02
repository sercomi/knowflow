from typing import TypedDict

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError


class HealthResponse(TypedDict):
    status: str
    service: str


router = APIRouter(tags=["health"])


@router.get("/health", response_model=None)
async def health() -> HealthResponse:
    return {
        "status": "ok",
        "service": "knowflow",
    }


@router.get("/health/ready")
async def readiness_check(request: Request) -> dict[str, str]:
    session_factory = request.app.state.session_factory

    try:
        async with session_factory() as session:
            await session.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        ) from exc

    return {"status": "ready"}
