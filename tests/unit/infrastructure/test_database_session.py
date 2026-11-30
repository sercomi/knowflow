from typing import cast
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.infrastructure.database.session import get_session


@pytest.mark.asyncio
async def test_get_session_closes_session() -> None:
    session = Mock(spec=AsyncSession)

    context_manager = MagicMock()
    context_manager.__aenter__ = AsyncMock(return_value=session)
    context_manager.__aexit__ = AsyncMock(return_value=None)

    factory = Mock(return_value=context_manager)

    session_factory = cast(
        async_sessionmaker[AsyncSession],
        factory,
    )

    dependency = get_session(session_factory)

    yielded_session = await anext(dependency)

    assert yielded_session is session
    context_manager.__aenter__.assert_awaited_once()

    await dependency.aclose()

    context_manager.__aexit__.assert_awaited_once()
