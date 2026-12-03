from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from knowflow.domain.enums.membership_role import MembershipRole


class CreateOrganizationRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)


class OrganizationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    created_at: datetime
    is_active: bool


class AddMemberRequest(BaseModel):
    user_id: UUID
    role: MembershipRole


class MembershipResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    organization_id: UUID
    role: MembershipRole
    created_at: datetime
    is_active: bool
