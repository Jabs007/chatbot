from alembic.config import Config
from alembic import command
from alembic.script import ScriptDirectory

# Load the Alembic configuration from alembic.ini
alembic_cfg = Config("alembic.ini")

# Get the database URL
db_url = alembic_cfg.get_main_option("sqlalchemy.url")

print("\n--- Alembic Configuration Info ---")
print(f"Database URL from alembic.ini: {db_url}")
print("----------------------------------\n")

print(
    "Please verify EVERY part of this URL (user, password, host, port, dbname) matches the database you are inspecting manually."
)
