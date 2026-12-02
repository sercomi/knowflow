from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, SecretStr


class RegisterRequest(BaseModel):
    email: EmailStr
    password: SecretStr


class RegisterResponse(BaseModel):
    id: UUID
    email: EmailStr


class LoginRequest(BaseModel):
    email: EmailStr
    password: SecretStr


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    refresh_token: SecretStr


class LogoutRequest(BaseModel):
    refresh_token: SecretStr


class CurrentUserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: EmailStr
