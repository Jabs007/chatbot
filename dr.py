from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import create_async_engine

sync_url = "postgresql://user:pass@localhost/dbname"
async_url = sync_url.replace("postgresql://", "postgresql+asyncpg://")

# Sync engine
sync_engine = create_engine(sync_url)
print("SYNC:", sync_engine.url)
print("SYNC driver:", sync_engine.dialect.driver)

# Async engine
async_engine = create_async_engine(async_url)
print("ASYNC:", async_engine.url)
print("ASYNC driver:", async_engine.dialect.driver)
