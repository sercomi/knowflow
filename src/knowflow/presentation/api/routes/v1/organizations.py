from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from knowflow.application.use_cases.organizations import (
    AddMember,
    AddMemberCommand,
    CreateOrganization,
    CreateOrganizationCommand,
    ListOrganizationMembers,
    ListOrganizationMembersQuery,
)
from knowflow.domain.exceptions import (
    BusinessRuleViolationError,
    DuplicateEntityError,
    EntityNotFoundError,
    PermissionDeniedError,
)
from knowflow.presentation.api.dependencies.organizations import (
    get_add_member,
    get_create_organization,
    get_list_organization_members,
)
from knowflow.presentation.api.schemas.v1.organizations import (
    AddMemberRequest,
    CreateOrganizationRequest,
    MembershipResponse,
    OrganizationResponse,
)
from knowflow.presentation.dependencies.auth import get_active_current_user_id

router = APIRouter(
    prefix="/api/v1/organizations",
    tags=["organizations"],
)


@router.post(
    "",
    response_model=OrganizationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_organization(
    payload: CreateOrganizationRequest,
    user_id: Annotated[UUID, Depends(get_active_current_user_id)],
    use_case: Annotated[CreateOrganization, Depends(get_create_organization)],
) -> OrganizationResponse:
    try:
        organization = await use_case.execute(
            CreateOrganizationCommand(
                user_id=user_id,
                organization_name=payload.name,
            )
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return OrganizationResponse.model_validate(organization)


@router.post(
    "/{organization_id}/members",
    response_model=MembershipResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_member(
    organization_id: UUID,
    payload: AddMemberRequest,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    use_case: Annotated[AddMember, Depends(get_add_member)],
) -> MembershipResponse:
    try:
        membership = await use_case.execute(
            AddMemberCommand(
                organization_id=organization_id,
                requester_id=requester_id,
                user_id=payload.user_id,
                role=payload.role,
            )
        )
    except EntityNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except PermissionDeniedError as error:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(error),
        ) from error
    except DuplicateEntityError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except BusinessRuleViolationError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    return MembershipResponse.model_validate(membership)


@router.get(
    "/{organization_id}/members",
    response_model=list[MembershipResponse],
)
async def list_organization_members(
    organization_id: UUID,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    use_case: Annotated[
        ListOrganizationMembers,
        Depends(get_list_organization_members),
    ],
) -> list[MembershipResponse]:
    try:
        memberships = await use_case.execute(
            ListOrganizationMembersQuery(
                organization_id=organization_id,
                requester_id=requester_id,
            )
        )
    except EntityNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except PermissionDeniedError as error:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(error),
        ) from error

    return [MembershipResponse.model_validate(membership) for membership in memberships]
