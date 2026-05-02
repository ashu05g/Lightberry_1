import asyncio
from unittest.mock import AsyncMock, patch

from brains_server.platforms.gcp import GcpSecretAccessor


def test_get_secret_recreates_accessor_when_previous_loop_is_closed() -> None:
    """Recreate the accessor when singleton is bound to a closed event loop."""

    async def _load_secret() -> str:
        return await GcpSecretAccessor.get_secret("dashboard-jwt-secret", "DASHBOARD_JWT_SECRET")

    with (
        patch("brains_server.platforms.gcp.SecretManagerServiceAsyncClient", return_value=object()),
        patch.object(GcpSecretAccessor, "get_secret_value", new_callable=AsyncMock, return_value="secret"),
        patch.dict("os.environ", {}, clear=True),
    ):
        GcpSecretAccessor.singleton = None

        first_secret = asyncio.run(_load_secret())
        assert first_secret == "secret"
        assert GcpSecretAccessor.singleton is not None
        first_loop = GcpSecretAccessor.singleton._loop
        assert first_loop.is_closed()

        second_secret = asyncio.run(_load_secret())
        assert second_secret == "secret"
        assert GcpSecretAccessor.singleton is not None
        second_loop = GcpSecretAccessor.singleton._loop
        assert first_loop is not second_loop
        assert second_loop.is_closed()

    GcpSecretAccessor.singleton = None
