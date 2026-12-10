import os
from pathlib import Path
import sqlite3
from typing import Optional

import pandas as pd

from src.utils import DB_PATH

REQUIRED_BCORP_COLS = ["company_name", "current_status", "overall_score"]


def resolve_bcorp_csv_path(explicit_path: Optional[str] = None) -> Path:
    """Resolves b_corp_data.csv from env/argument, module directory, or project root."""
    if explicit_path and explicit_path.strip():
        return Path(explicit_path.strip()).expanduser()

    env_path = os.getenv("BCORP_CSV_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser()

    module_dir = Path(__file__).resolve().parent
    candidate_paths = [
        Path.cwd() / "b_corp_data.csv",
        module_dir / "b_corp_data.csv",
        module_dir.parent / "b_corp_data.csv",
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return candidate

    return module_dir / "b_corp_data.csv"


def _ensure_tables(cursor: sqlite3.Cursor) -> None:
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS registry_bcorp (
            company_name TEXT,
            current_status TEXT,
            overall_score REAL
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS registry_gots (
            license_number TEXT PRIMARY KEY,
            brand_name TEXT,
            expiry_date TEXT,
            is_fixture INTEGER DEFAULT 1
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS registry_fsc (
            license_code TEXT PRIMARY KEY,
            brand_name TEXT,
            status TEXT,
            is_fixture INTEGER DEFAULT 1
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS registry_vegan (
            brand_name TEXT PRIMARY KEY,
            status TEXT,
            cert_body TEXT,
            is_fixture INTEGER DEFAULT 1
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS user_watchlist (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            brand_name TEXT NOT NULL,
            product_url TEXT UNIQUE NOT NULL,
            last_score REAL DEFAULT 0.0,
            last_checked TEXT
        )
        """
    )


def build_federated_registry(bcorp_csv_path: str | Path) -> None:
    """
    Builds or synchronizes the SQLite registry database from CSV and fixture seed records.
    """
    resolved_csv = resolve_bcorp_csv_path(str(bcorp_csv_path) if bcorp_csv_path else None)
    db_target = Path(DB_PATH)
    if db_target.parent and str(db_target.parent) not in ("", "."):
        db_target.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(str(db_target)) as conn:
        cursor = conn.cursor()
        _ensure_tables(cursor)

        print(f"[*] Syncing B-Corp Registry from: {resolved_csv}")
        if resolved_csv.exists():
            try:
                df = pd.read_csv(resolved_csv)
                missing_cols = [col for col in REQUIRED_BCORP_COLS if col not in df.columns]
                if missing_cols:
                    print(f"❌ CSV Sync Error: Missing required columns {missing_cols}")
                else:
                    filtered_df = df[REQUIRED_BCORP_COLS].dropna(subset=["company_name"]).copy()
                    filtered_df.to_sql("registry_bcorp", conn, if_exists="replace", index=False)
                    print(f"✅ B-Corp Registry Synchronized ({len(filtered_df)} rows).")
            except Exception as exc:
                print(f"❌ CSV Sync Error: {exc}")
        else:
            print(f"⚠️ Warning: '{resolved_csv}' not found. Keeping existing/empty registry_bcorp table.")

        # Demo/fixture certification records (note expiry dates and fixture flags)
        cursor.execute(
            """
            INSERT OR REPLACE INTO registry_gots (license_number, brand_name, expiry_date, is_fixture)
            VALUES ('CU847284', 'No Nasties', '2026-06-15', 1)
            """
        )
        cursor.execute(
            """
            INSERT OR REPLACE INTO registry_fsc (license_code, brand_name, status, is_fixture)
            VALUES ('FSC-C0000', 'Patagonia', 'Valid', 1)
            """
        )
        cursor.execute(
            """
            INSERT OR REPLACE INTO registry_vegan (brand_name, status, cert_body, is_fixture)
            VALUES ('No Nasties', 'PETA-Approved Vegan', 'PETA', 1)
            """
        )

        watchlist_seeds = [
            ("No Nasties", "https://www.nonasties.in/products/mandarin-shirt-verandah"),
            ("Patagonia", "https://www.patagonia.com/product/mens-p-6-logo-responsibili-tee-t-shirt/38504.html"),
        ]
        cursor.executemany(
            "INSERT OR IGNORE INTO user_watchlist (brand_name, product_url) VALUES (?, ?)",
            watchlist_seeds,
        )
        conn.commit()

    print("✅ Federated Databases and Dynamic Watchlist Synchronized.")


if __name__ == "__main__":
    build_federated_registry(os.getenv("BCORP_CSV_PATH", ""))