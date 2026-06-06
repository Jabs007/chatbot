"""
Database setup script for UHC WhatsApp Bot
Run this to initialize your database
"""


import os
import sys
from pathlib import Path
import asyncio
import functools

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


try:
    import asyncpg
    # Store the original connect function to be called later
    _original_asyncpg_connect = asyncpg.connect

    @functools.wraps(_original_asyncpg_connect)
    async def patched_asyncpg_connect(*args, **kwargs):
        """
        A patched version of asyncpg.connect that handles 'sslmode' and
        'channel_binding' keyword arguments before passing them to the
        original connect function.
        """
        # Map 'sslmode' from the URL to the 'ssl' parameter that asyncpg expects.
        if 'sslmode' in kwargs:
            # For 'require', 'prefer', 'allow', we can simply set ssl=True.
            # For more complex modes like 'verify-full', a full ssl.Context
            # object would be needed.
            if kwargs['sslmode'] in ['require', 'prefer', 'allow']:
                kwargs['ssl'] = True
            elif kwargs['sslmode'] == 'disable':
                kwargs['ssl'] = False
            # Remove the original, unsupported keyword argument.
            del kwargs['sslmode']

        # 'channel_binding' is another unsupported keyword found in the URL.
        # It can be safely removed before calling the original connect function.
        if 'channel_binding' in kwargs:
            del kwargs['channel_binding']

        # Call the original function with the modified, compatible arguments.
        return await _original_asyncpg_connect(*args, **kwargs)

    # Overwrite the connect function in the asyncpg module with our patched version.
    asyncpg.connect = patched_asyncpg_connect
    print("🔧 Applied monkey-patch to asyncpg.connect for compatibility.")

except ImportError:
    # If asyncpg is not installed, no patch is needed. The script can continue.
    print("ℹ️  asyncpg not found, skipping connection patch.")
    pass

from alembic.config import Config
from alembic import command
from app.models.db import init_database, db_config

ALEMBIC_DIR = project_root / "alembic"
ALEMBIC_INI = project_root / "alembic.ini"
VERSIONS_DIR = ALEMBIC_DIR / "versions"


def ensure_alembic_initialized():
    """Ensure Alembic is initialized with necessary structure"""
    if not ALEMBIC_INI.exists():
        print("⚠️  alembic.ini not found. Please create one by running:")
        print("   alembic init alembic")
        sys.exit(1)

    if not ALEMBIC_DIR.exists():
        print("⚠️  Alembic directory not found. Please run:")
        print("   alembic init alembic")
        sys.exit(1)

    if not VERSIONS_DIR.exists():
        os.makedirs(VERSIONS_DIR)


def run_alembic_upgrade():
    """Run Alembic migration upgrade to head"""
    alembic_cfg = Config(str(ALEMBIC_INI))
  
    alembic_cfg.set_main_option("sqlalchemy.url", db_config.DATABASE_URL)
    command.upgrade(alembic_cfg, "head")
    print("✅ Alembic migrations applied")


async def setup_database():
    """Complete database setup"""
    print("🚀 Setting up UHC WhatsApp Bot database...")


    # Test DB connection
    print("📡 Testing database connection...")
    is_healthy = await db_config.health_check()

    if not is_healthy:
        print("❌ Cannot connect to database. Check your DATABASE_URL and network.")
        print(f"Current URL: {db_config.DATABASE_URL}")
        sys.exit(1)

    print("✅ Database connection successful")

    # Create tables and seed data
    print("📝 Creating tables and seeding initial data...")
    await init_database()

    # Ensure Alembic setup
    print("🔧 Verifying Alembic setup...")
    ensure_alembic_initialized()

    # Apply migrations
    print("📦 Applying Alembic migrations...")
    run_alembic_upgrade()

    print("🎉 Setup complete!")


    
if __name__ == "__main__":
    asyncio.run(setup_database())
