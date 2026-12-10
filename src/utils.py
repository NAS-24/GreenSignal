import os
from pathlib import Path
from urllib.parse import urlsplit


def extract_brand_from_url(url: str) -> str:
    """
    Best-effort brand name extraction from a URL, used whenever scraping
    or meta-tag extraction fails.

    Order of operations matters:
    1. Parse host cleanly (ignoring scheme, path, query, fragment, and port)
    2. Strip leading "www."
    3. Take the first label before "."
    4. Capitalize

    NOTE: Stripping "www." before splitting on "." avoids returning "Www"
    for URLs starting with "www.".
    """
    if not isinstance(url, str) or not url.strip():
        return "UnknownBrand"

    raw = url.strip()
    target = raw if "://" in raw else f"https://{raw}"

    try:
        hostname = urlsplit(target).hostname
    except ValueError:
        hostname = None

    if not hostname:
        domain = raw.split("://")[-1].split("/")[0].split(":")[0]
    else:
        domain = hostname

    domain = domain.lower().removeprefix("www.")
    brand = domain.split(".")[0] if domain else ""
    return brand.capitalize() if brand else "UnknownBrand"


def _resolve_default_db_path() -> str:
    env_db = os.getenv("SUSTAINABILITY_DB_PATH", "").strip()
    if env_db:
        return str(Path(env_db).expanduser())

    module_dir = Path(__file__).resolve().parent
    # If utils.py lives inside `src/`, project root is `module_dir.parent`
    project_root = module_dir.parent if module_dir.name == "src" else module_dir
    for candidate in (project_root / "sustainability.db", module_dir / "sustainability.db"):
        if candidate.exists():
            return str(candidate)

    return str(project_root / "sustainability.db")


def _resolve_port(default: int = 8000) -> int:
    raw_port = os.getenv("PORT", "").strip()
    if not raw_port:
        return default
    try:
        port_num = int(raw_port)
        return port_num if 1 <= port_num <= 65535 else default
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Shared runtime configuration
# ---------------------------------------------------------------------------
# SQLite DB path: overridable via SUSTAINABILITY_DB_PATH so it can point at a
# persistent volume/mount in hosted environments.
DB_PATH: str = _resolve_default_db_path()

# Default port for local runs; hosted platforms should set $PORT.
DEFAULT_PORT: int = _resolve_port(8000)