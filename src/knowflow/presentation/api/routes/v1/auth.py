from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from knowflow.application.exceptions.invalid_credentials import (
    InvalidCredentialsError,
)
from knowflow.application.exceptions.invalid_refresh_token import (
    InvalidRefreshTokenError,
)
from knowflow.application.exceptions.user_not_found import UserNotFoundError
from knowflow.application.use_cases.auth.get_current_user import (
    GetCurrentUser,
)
from knowflow.application.use_cases.auth.login_user import LoginUser
from knowflow.application.use_cases.auth.logout_user import LogoutUser
from knowflow.application.use_cases.auth.refresh_access_token import (
    RefreshAccessToken,
)
from knowflow.application.use_cases.auth.register_user import RegisterUser
from knowflow.domain.exceptions import EmailAlreadyRegisteredError
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)
from knowflow.infrastructure.security.jwt_token_service import (
    JwtTokenService,
)
from knowflow.infrastructure.security.password_hasher import (
    Argon2PasswordHasher,
)
from knowflow.presentation.api.dependencies.unit_of_work import (
    get_unit_of_work,
)
from knowflow.presentation.api.schemas.v1.auth import (
    CurrentUserResponse,
    LoginRequest,
    LogoutRequest,
    RefreshRequest,
    RegisterRequest,
    RegisterResponse,
    TokenResponse,
)
from knowflow.presentation.dependencies.auth import (
    get_current_user_id,
    get_password_hasher,
    get_token_service,
)

router = APIRouter(
    prefix="/api/v1/auth",
    tags=["auth"],
)


@router.post(
    "/register",
    response_model=RegisterResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register(
    payload: RegisterRequest,
    unit_of_work: Annotated[
        SqlAlchemyUnitOfWork,
        Depends(get_unit_of_work),
    ],
    password_hasher: Annotated[
        Argon2PasswordHasher,
        Depends(get_password_hasher),
    ],
) -> RegisterResponse:
    use_case = RegisterUser(
        unit_of_work=unit_of_work,
        password_hasher=password_hasher,
    )

    try:
        result = await use_case.execute(
            email=str(payload.email),
            password=payload.password.get_secret_value(),
        )
    except EmailAlreadyRegisteredError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email is already registered",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return RegisterResponse(
        id=result.user_id,
        email=result.email,
    )


@router.post(
    "/login",
    response_model=TokenResponse,
)
async def login(
    payload: LoginRequest,
    unit_of_work: Annotated[
        SqlAlchemyUnitOfWork,
        Depends(get_unit_of_work),
    ],
    password_hasher: Annotated[
        Argon2PasswordHasher,
        Depends(get_password_hasher),
    ],
    token_service: Annotated[
        JwtTokenService,
        Depends(get_token_service),
    ],
) -> TokenResponse:
    use_case = LoginUser(
        unit_of_work=unit_of_work,
        password_hasher=password_hasher,
        token_service=token_service,
    )

    try:
        result = await use_case.execute(
            email=str(payload.email),
            password=payload.password.get_secret_value(),
        )
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return TokenResponse(
        access_token=result.access_token,
        refresh_token=result.refresh_token,
        token_type=result.token_type,
    )


@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
)
async def refresh(
    payload: RefreshRequest,
    unit_of_work: Annotated[
        SqlAlchemyUnitOfWork,
        Depends(get_unit_of_work),
    ],
    token_service: Annotated[
        JwtTokenService,
        Depends(get_token_service),
    ],
) -> TokenResponse:
    use_case = RefreshAccessToken(
        unit_of_work=unit_of_work,
        token_service=token_service,
    )

    try:
        result = await use_case.execute(
            refresh_token=payload.refresh_token.get_secret_value(),
        )
    except InvalidRefreshTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return TokenResponse(
        access_token=result.access_token,
        refresh_token=result.refresh_token,
        token_type=result.token_type,
    )


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def logout(
    payload: LogoutRequest,
    unit_of_work: Annotated[
        SqlAlchemyUnitOfWork,
        Depends(get_unit_of_work),
    ],
) -> None:
    use_case = LogoutUser(unit_of_work=unit_of_work)

    await use_case.execute(
        refresh_token=payload.refresh_token.get_secret_value(),
    )


@router.get(
    "/me",
    response_model=CurrentUserResponse,
    status_code=status.HTTP_200_OK,
)
async def get_me(
    current_user_id: Annotated[UUID, Depends(get_current_user_id)],
    unit_of_work: Annotated[
        SqlAlchemyUnitOfWork,
        Depends(get_unit_of_work),
    ],
) -> CurrentUserResponse:
    use_case = GetCurrentUser(unit_of_work=unit_of_work)

    try:
        result = await use_case.execute(user_id=current_user_id)
    except UserNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return CurrentUserResponse(
        id=result.id,
        email=result.email,
    )
