#!/bin/bash
set -e

echo "=== Initializing Superset ==="

# Initialize database
echo "--- Running DB upgrade ---"
superset db upgrade

# Create admin user (skip if exists)
echo "--- Creating admin user ---"
superset fab create-admin \
  --username admin \
  --firstname Admin \
  --lastname User \
  --email admin@example.com \
  --password admin 2>/dev/null || echo "Admin user already exists"

# Initialize roles and permissions
echo "--- Initializing Superset ---"
superset init

# Grant Public role access to read dashboards, charts, and datasets
echo "--- Configuring Public role ---"
superset fab add-permission-viewer --role-name Public --resource Dashboard --perm read 2>/dev/null || true
superset fab add-permission-viewer --role-name Public --resource Chart --perm read 2>/dev/null || true
superset fab add-permission-viewer --role-name Public --resource Dataset --perm read 2>/dev/null || true
superset fab add-permission-viewer --role-name Public --resource Database --perm read 2>/dev/null || true

echo "=== Superset initialization complete ==="
