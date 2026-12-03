from fastapi import Request

from knowflow.application.use_cases.organizations import (
    AddMember,
    CreateOrganization,
    ListOrganizationMembers,
)
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


def get_create_organization(request: Request) -> CreateOrganization:
    return CreateOrganization(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )


def get_add_member(request: Request) -> AddMember:
    return AddMember(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )


def get_list_organization_members(
    request: Request,
) -> ListOrganizationMembers:
    return ListOrganizationMembers(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )
