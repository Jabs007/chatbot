"""
Database configuration and initialization for UHC WhatsApp Bot
Includes connection setup, session management, and utility functions
"""

import os
from typing import Optional, AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import QueuePool

from .tables import Base, Role, User
from dotenv import load_dotenv


load_dotenv()

DATABASE_URL = f"{os.environ.get('DATABASE_URL', 'db')}"


class DatabaseConfig:
    """Database configuration and connection management"""

    def __init__(self):
        self.DATABASE_URL = DATABASE_URL
        self.ASYNC_DATABASE_URL = self.DATABASE_URL.replace(
            "postgresql://", "postgresql+asyncpg://"
        )

        self.POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "10"))
        self.MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW", "20"))
        self.POOL_PRE_PING = True
        self.POOL_RECYCLE = 3600  # 1 hour
        self._warmup_done = False

        self._init_engines()

    def _init_engines(self):
        """Initialize synchronous and asynchronous database engines"""
        self.sync_engine = create_engine(
            self.DATABASE_URL,
            poolclass=QueuePool,
            pool_size=self.POOL_SIZE,
            max_overflow=self.MAX_OVERFLOW,
            pool_pre_ping=self.POOL_PRE_PING,
            pool_recycle=self.POOL_RECYCLE,
            echo=os.getenv("DB_ECHO", "false").lower() == "true",
        )

        # ❌ DO NOT pass poolclass for async engine
        self.async_engine = create_async_engine(
            self.ASYNC_DATABASE_URL,
            pool_size=self.POOL_SIZE,
            max_overflow=self.MAX_OVERFLOW,
            pool_pre_ping=self.POOL_PRE_PING,
            pool_recycle=self.POOL_RECYCLE,
            echo=os.getenv("DB_ECHO", "false").lower() == "true",
        )

        self.SessionLocal = sessionmaker(bind=self.sync_engine)
        self.AsyncSessionLocal = async_sessionmaker(
            bind=self.async_engine, class_=AsyncSession, expire_on_commit=False
        )

    def create_tables(self):
        """Create all database tables (for development/testing)"""
        Base.metadata.create_all(bind=self.sync_engine)
        print("✅ Database tables created successfully")

    def drop_tables(self):
        """Drop all database tables (for development/testing)"""
        Base.metadata.drop_all(bind=self.sync_engine)
        print("⚠️  All database tables dropped")

    async def health_check(self) -> bool:
        """Check if database connection is healthy"""
        try:
            async with self.AsyncSessionLocal() as session:
                result = await session.execute(text("SELECT 1"))
                return result.scalar() == 1
        except Exception as e:
            print(f"❌ Database health check failed: {e}")
            return False

    @asynccontextmanager
    async def get_session(self) -> AsyncGenerator[AsyncSession, None]:
        """Get an async database session with automatic cleanup"""
        async with self.AsyncSessionLocal() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()

    def get_sync_session(self) -> Session:
        """Get a synchronous database session"""
        return self.SessionLocal()

    def get_db_session(self):
        """
        Dependency function to get a synchronous database session.
        Ensures the session is closed after the request is finished.
        """
        db = self.SessionLocal()  # Create a new sync session
        try:
            yield db
        finally:
            db.close()


# Lazy database configuration initialization
_db_config = None

def get_db_config():
    """Get or create the DatabaseConfig instance."""
    global _db_config
    if _db_config is None:
        _db_config = DatabaseConfig()
    return _db_config

# For backward compatibility
class _DBConfigProxy:
    def __getattr__(self, name):
        return getattr(get_db_config(), name)

db_config = _DBConfigProxy()


# Database initialization and seeding
async def init_database():
    """Initialize database with tables and seed data"""

    db_config.create_tables()

    await seed_initial_data()

    print("✅ Database initialized successfully")


async def seed_initial_data():
    """Insert initial roles and configuration data"""

    async with db_config.get_session() as session:
        existing_roles = await session.execute(text("SELECT COUNT(*) FROM roles"))
        if existing_roles.scalar() > 0:
            print("📝 Roles already exist, skipping seed data")
            return

        # Create initial roles
        roles_data = [
            {
                "name": "county_official",
                "description": "County Health Official",
                "permissions": {
                    "data_access": ["county_specific"],
                    "features": ["alerts", "reports", "dashboards"],
                },
            },
            {
                "name": "program_manager",
                "description": "UHC Program Manager",
                "permissions": {
                    "data_access": ["national", "all_counties"],
                    "features": ["alerts", "reports", "dashboards", "admin"],
                },
            },
            {
                "name": "me_officer",
                "description": "Monitoring & Evaluation Officer",
                "permissions": {
                    "data_access": ["assigned_counties"],
                    "features": ["reports", "analytics"],
                },
            },
            {
                "name": "policy_maker",
                "description": "Policy Maker",
                "permissions": {
                    "data_access": ["national", "summary"],
                    "features": ["reports", "high_level_dashboards"],
                },
            },
        ]

        for role_data in roles_data:
            role = Role(**role_data)
            session.add(role)

        await session.commit()
        print("✅ Initial roles created successfully")


# Common database utilities
class DatabaseUtils:
    """Utility functions for database operations"""

    @staticmethod
    async def get_user_by_whatsapp(whatsapp_number: str) -> Optional[User]:
        """Get user by WhatsApp number"""
        async with db_config.get_session() as session:
            result = await session.execute(
                text("SELECT * FROM users WHERE whatsapp_number = :number"),
                {"number": whatsapp_number},
            )
            return result.first()

    @staticmethod
    async def create_user(
        whatsapp_number: str,
        name: str,
        email: Optional[str] = None,
        county: Optional[str] = None,
        role_name: Optional[str] = None,
    ) -> User:
        """Create a new user"""
        async with db_config.get_session() as session:
            # Get role if specified
            role = None
            if role_name:
                result = await session.execute(
                    text("SELECT id FROM roles WHERE name = :name"), {"name": role_name}
                )
                role_id = result.scalar()
                if role_id:
                    role = role_id

            user = User(
                whatsapp_number=whatsapp_number,
                name=name,
                email=email,
                county=county,
                role_id=role,
            )

            session.add(user)
            await session.commit()
            await session.refresh(user)

            return user

    @staticmethod
    async def update_user_activity(user_id: str):
        """Update user's last activity timestamp"""
        async with db_config.get_session() as session:
            await session.execute(
                text("UPDATE users SET last_active_at = NOW() WHERE id = :user_id"),
                {"user_id": user_id},
            )
            await session.commit()

    @staticmethod
    async def get_active_sessions_count() -> int:
        """Get count of active sessions"""
        async with db_config.get_session() as session:
            result = await session.execute(
                text("SELECT COUNT(*) FROM sessions WHERE status = 'active'")
            )
            return result.scalar() or 0

    @staticmethod
    async def cleanup_old_sessions(hours: int = 24):
        """Clean up old inactive sessions"""
        async with db_config.get_session() as session:
            await session.execute(
                text(
                    """
                    UPDATE sessions 
                    SET status = 'ended', ended_at = NOW() 
                    WHERE status = 'active' 
                    AND last_activity_at < NOW() - INTERVAL ':hours hours'
                """
                ),
                {"hours": hours},
            )
            await session.commit()


# MIGRATION SUPPORT (ALEMBIC INTEGRATION)
def get_alembic_config():
    """Get Alembic configuration for migrations"""
    from alembic.config import Config
    from alembic import command

    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_config.DATABASE_URL)
    return alembic_cfg


def run_migrations():
    """Run database migrations"""
    alembic_cfg = get_alembic_config()
    command.upgrade(alembic_cfg, "head")
    print("✅ Database migrations completed")


def create_migration(message: str):
    """Create a new migration"""
    alembic_cfg = get_alembic_config()
    command.revision(alembic_cfg, message=message, autogenerate=True)
    print(f"✅ Migration created: {message}")


# Example usage and testing
async def test_database_operations():
    """Test basic database operations"""
    print("🧪 Testing database operations...")

    # Health check
    is_healthy = await db_config.health_check()
    print(f"Database health: {'✅ Healthy' if is_healthy else '❌ Unhealthy'}")

    if not is_healthy:
        return

    # Test user creation
    try:
        user = await DatabaseUtils.create_user(
            whatsapp_number="+254700123456",
            name="Test User",
            email="test@example.com",
            county="Nairobi",
            role_name="county_official",
        )
        print(f"✅ User created: {user.name} ({user.whatsapp_number})")

        # Test user retrieval
        retrieved_user = await DatabaseUtils.get_user_by_whatsapp("+254700123456")
        if retrieved_user:
            print(f"✅ User retrieved: {retrieved_user.name}")

        # Update activity
        await DatabaseUtils.update_user_activity(str(user.id))
        print("✅ User activity updated")

        # Test session count
        session_count = await DatabaseUtils.get_active_sessions_count()
        print(f"✅ Active sessions: {session_count}")

    except Exception as e:
        print(f"❌ Test failed: {e}")
