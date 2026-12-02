import hashlib
from datetime import UTC, datetime

from knowflow.application.ports.unit_of_work import UnitOfWork


class LogoutUser:
    def __init__(self, *, unit_of_work: UnitOfWork) -> None:
        self._unit_of_work = unit_of_work

    async def execute(self, *, refresh_token: str) -> None:
        token_hash = hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()

        async with self._unit_of_work as uow:
            stored_token = await uow.refresh_tokens.get_by_hash(token_hash)

            if stored_token is None or stored_token.is_revoked:
                return

            stored_token.revoke(now=datetime.now(UTC))

            await uow.refresh_tokens.update(stored_token)
            await uow.commit()
