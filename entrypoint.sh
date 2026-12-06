#!/usr/bin/env bash
# Verifies PostgreSQL schema connectivity, starts the daily-update scheduler
# (background), then starts gunicorn.
#
# WEB_WORKERS default is 1 on purpose: each gunicorn worker holds its own
# in-memory cache, so POST /api/reload only resets the worker that serves it.
set -e

echo "[entrypoint] verifying PostgreSQL connection & schema..."
python -c "from tools.db import init_schema; init_schema()"

if [ "${ENABLE_DAILY_UPDATE:-1}" = "1" ]; then
    echo "[entrypoint] daily update scheduler enabled (UPDATE_TIME=${UPDATE_TIME:-17:05}, UPDATE_DAYS=${UPDATE_DAYS:-mon-fri})"
    python scheduler.py &
else
    echo "[entrypoint] daily update scheduler disabled (ENABLE_DAILY_UPDATE=${ENABLE_DAILY_UPDATE})"
fi

exec gunicorn \
    --bind "0.0.0.0:${PORT:-5000}" \
    --worker-class gthread \
    --workers "${WEB_WORKERS:-1}" \
    --threads "${WEB_THREADS:-8}" \
    --timeout "${WEB_TIMEOUT:-120}" \
    --access-logfile - \
    --error-logfile - \
    "app:app"
