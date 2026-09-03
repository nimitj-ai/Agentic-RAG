import logging
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from app.core.settings import Settings
from app.db.base import Base

logger = logging.getLogger(__name__)

# Create Async Engine
# Handles both PostgreSQL (postgresql+asyncpg://) and SQLite (sqlite+aiosqlite:///)
engine = create_async_engine(
    Settings.DATABASE_URL,
    echo=False,
    future=True,
)

# Async Session Factory
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency generator that yields an async database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Initialize database tables asynchronously (creates tables if they do not exist)."""
    async with engine.begin() as conn:
        # Import models to ensure they are registered with Base metadata
        import app.db.models  # noqa: F401
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables initialized successfully.")
