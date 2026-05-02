"""Shared SQLAlchemy runtime for async database access."""

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from brains_server.db.urls import get_runtime_database_url


@dataclass(frozen=True)
class DatabaseRuntime:
    """Owned async database runtime."""

    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]

    @classmethod
    def from_database_url(cls, database_url: str) -> DatabaseRuntime:
        """Create a runtime from a database URL."""
        engine = create_async_engine(database_url, future=True)
        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        return cls(engine=engine, session_factory=session_factory)

    @classmethod
    async def from_runtime_environment(cls) -> DatabaseRuntime:
        """Create a runtime from the active local or production environment."""
        return cls.from_database_url(await get_runtime_database_url())

    async def aclose(self) -> None:
        """Dispose the owned engine."""
        await self.engine.dispose()
