import os

SECRET_KEY = os.getenv("SUPERSET_SECRET_KEY", "change-me-to-a-random-string")

SQLALCHEMY_DATABASE_URI = os.getenv(
    "SUPERSET_DATABASE_URI",
    "postgresql://superset:superset@superset-db:5432/superset",
)

# Allow public access to the REST API (matching prod setup)
PUBLIC_ROLE_LIKE = "Gamma"
FAB_PUBLIC_ROLE = "Public"

# Enable CORS
ENABLE_CORS = True
CORS_OPTIONS = {"supports_credentials": True, "origins": ["*"]}

# Override row limit for large datasets
ROW_LIMIT = 10000

# Enable self-registration for simplicity
FAB_ALLOW_REGISTRATION = False
