#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-.}"
DB_FILE="${SUSTAINABILITY_DB_PATH:-sustainability.db}"

has_required_tables() {
    python - "$DB_FILE" <<'PY'
import sqlite3
import sys

db_path = sys.argv[1]
required = {"registry_bcorp", "registry_gots", "registry_fsc", "registry_vegan", "user_watchlist"}

try:
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        existing = {row[0] for row in cur.fetchall()}
    sys.exit(0 if required.issubset(existing) else 1)
except Exception:
    sys.exit(1)
PY
}

if [ ! -f "$DB_FILE" ] || ! has_required_tables; then
    echo "[start.sh] $DB_FILE missing or incomplete; building registry database..."
    python -m src.setup_db
else
    echo "[start.sh] $DB_FILE verified; skipping build."
fi

echo "[start.sh] Launching API on port ${PORT:-8000}..."
exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}"