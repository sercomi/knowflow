from uuid import uuid4

from knowflow.domain.entities.membership import Membership
from knowflow.domain.enums.membership_role import MembershipRole


def test_membership_creation() -> None:
    user_id = uuid4()
    organization_id = uuid4()

    membership = Membership(
        user_id=user_id,
        organization_id=organization_id,
        role=MembershipRole.OWNER,
    )

    assert membership.user_id == user_id
    assert membership.organization_id == organization_id
    assert membership.role == MembershipRole.OWNER
    assert membership.is_active is True
