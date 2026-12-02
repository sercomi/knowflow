from uuid import UUID

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from knowflow.application.exceptions.user_not_found import UserNotFoundError
from knowflow.application.use_cases.auth.get_current_user import GetCurrentUser
from knowflow.config import settings
from knowflow.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork
from knowflow.infrastructure.security.jwt_token_service import JwtTokenService
from knowflow.infrastructure.security.password_hasher import (
    Argon2PasswordHasher,
)

bearer_scheme = HTTPBearer(auto_error=False)


def get_token_service() -> JwtTokenService:
    secret_key = settings.jwt_secret_key

    if secret_key is None:
        raise RuntimeError("JWT_SECRET_KEY is not configured")

    return JwtTokenService(
        secret_key=secret_key,
        algorithm=settings.jwt_algorithm,
    )


bearer_credentials_dependency = Depends(bearer_scheme)
token_service_dependency = Depends(get_token_service)


def get_current_user_id(
    credentials: HTTPAuthorizationCredentials | None = bearer_credentials_dependency,
    token_service: JwtTokenService = token_service_dependency,
) -> UUID:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return token_service.decode_access_token(credentials.credentials)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


current_user_id_dependency = Depends(get_current_user_id)


async def get_active_current_user_id(
    request: Request,
    user_id: UUID = current_user_id_dependency,
) -> UUID:
    unit_of_work = SqlAlchemyUnitOfWork(
        request.app.state.session_factory,
    )

    try:
        await GetCurrentUser(
            unit_of_work=unit_of_work,
        ).execute(user_id=user_id)
    except UserNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return user_id


def get_password_hasher() -> Argon2PasswordHasher:
    return Argon2PasswordHasher()
