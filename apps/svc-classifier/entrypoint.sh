#!/bin/bash
# TXNomy Classifier Service Entrypoint
# Wait for postgres, run migrations, then start server

set -e

echo "Waiting for postgres..."

while ! pg_isready -h "$POSTGRES_HOST" -p "$POSTGRES_PORT" -U "$POSTGRES_USER"; do
  echo "Postgres is unavailable - sleeping"
  sleep 1
done

echo "Postgres is up - continuing..."

# Check if migrations needed (only run if DB is new)
# This avoids running migrations on every startup (saves 5-10s)
if ! python manage.py showmigrations | grep -q "\[X\]"; then
    echo "Running database migrations..."
    python manage.py migrate --noinput
else
    echo "Migrations already applied, skipping..."
fi

# Skip collectstatic if files exist (production has static files baked in)
# This avoids collecting static files on every startup (saves 5-10s)
if [ ! -d "/app/staticfiles" ] || [ -z "$(ls -A /app/staticfiles 2>/dev/null)" ]; then
    echo "Collecting static files..."
    python manage.py collectstatic --noinput --clear
else
    echo "Static files already collected, skipping..."
fi

echo "Starting server..."
exec "$@"

