import json
from typing import Any, Dict, List

# ---------------------------------------------------------
# FIXTURE-ONLY OFFLINE TEST DATA
# Do NOT wire these functions into the live LangGraph agent as
# authoritative registry or live web search results.
# ---------------------------------------------------------
SANDBOX_FIXTURES: Dict[str, Dict[str, List[str]]] = {
    "Patagonia": {
        "brand_level": ["B Corp Directory (B Lab)", "Climate Neutral Certified"],
        "product_material": ["Cradle to Cradle (C2C)", "FSC Certificate"],
        "industry_specific": ["GOTS Database", "Fairtrade International"],
    },
    "Lush Cosmetics": {
        "brand_level": [],
        "product_material": ["Cradle to Cradle (C2C)"],
        "industry_specific": ["Leaping Bunny / PETA", "EWG Verified"],
    },
    "FastFashionCo": {
        "brand_level": [],
        "product_material": [],
        "industry_specific": [],
    },
}


def check_sandbox_database(brand_name: str) -> str:
    """
    Offline fixture lookup for unit tests and dry runs without SQLite.
    Always tags responses with `is_fixture: true`.
    """
    if not isinstance(brand_name, str) or not brand_name.strip():
        return json.dumps(
            {
                "status": "NOT_FOUND",
                "is_fixture": True,
                "message": "Empty brand name provided to offline sandbox fixture.",
            }
        )

    cleaned = brand_name.strip().lower()
    brand_key = next((key for key in SANDBOX_FIXTURES if key.lower() == cleaned), None)

    if brand_key:
        record = SANDBOX_FIXTURES[brand_key]
        total_certs = sum(len(certs) for certs in record.values())
        if total_certs > 0:
            return json.dumps(
                {
                    "status": "FOUND",
                    "is_fixture": True,
                    "brand": brand_key,
                    "data": record,
                }
            )
        return json.dumps(
            {
                "status": "NO_CERTIFICATIONS_FOUND",
                "is_fixture": True,
                "brand": brand_key,
                "data": {},
            }
        )

    return json.dumps(
        {
            "status": "NOT_FOUND",
            "is_fixture": True,
            "message": f"'{brand_name.strip()}' not found in offline sandbox fixtures.",
        }
    )


def execute_web_search(query: str) -> str:
    """Offline mock web-search helper for tests without Tavily credentials."""
    cleaned_query = query.strip() if isinstance(query, str) else ""
    return json.dumps(
        {
            "status": "MOCK_RESULT",
            "is_fixture": True,
            "query": cleaned_query,
            "summary": "Offline fixture response: no live web search was executed.",
        }
    )