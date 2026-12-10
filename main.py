import json
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from src.agent_router import app as langgraph_app
from src.scoring_engine import _extract_first_json, score_audit_report
from src.scraper_module import run_extraction_pipeline, validate_target_url
from src.utils import DEFAULT_PORT, extract_brand_from_url

from pathlib import Path
from dotenv import load_dotenv

_ROOT_ENV = Path(__file__).resolve().parent.parent / ".env"
_SRC_ENV = Path(__file__).resolve().parent / ".env"
if _SRC_ENV.exists():
    load_dotenv(_SRC_ENV)
if _ROOT_ENV.exists():
    load_dotenv(_ROOT_ENV, override=False)

try:
    from src.agent_router import AuditReport
except ImportError:  # pragma: no cover
    AuditReport = None  # type: ignore[assignment]

app = FastAPI(title="Green Signal API")


class AuditRequest(BaseModel):
    url: str

    @field_validator("url")
    @classmethod
    def validate_url_field(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("URL must not be empty.")
        ok, reason = validate_target_url(cleaned)
        if not ok:
            raise ValueError(reason)
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ValueError("URL must be a valid http or https address.")
        return cleaned


@app.get("/")
async def root() -> Dict[str, str]:
    return {"message": "Green Signal Sustainability Auditor API is Online"}


def _parse_and_validate_report(raw_audit_json: str, fallback_url: str, fallback_brand: str) -> Dict[str, Any]:
    extracted_str = _extract_first_json(raw_audit_json)
    parsed = json.loads(extracted_str)
    if not isinstance(parsed, dict):
        raise ValueError("Audit output must be a JSON object.")
    if "error" in parsed and not parsed.get("scoreBreakdown") and not parsed.get("claims"):
        raise ValueError(str(parsed["error"]))

    parsed["url"] = str(parsed.get("url") or fallback_url)
    parsed["brandName"] = str(parsed.get("brandName") or fallback_brand).strip() or fallback_brand

    scored = score_audit_report(parsed)
    if AuditReport is not None:
        validated = AuditReport.model_validate(scored)
        return validated.model_dump()
    return scored


@app.post("/audit")
async def perform_audit(request: AuditRequest) -> Dict[str, Any]:
    """
    Triggers the 3-Phase Audit Pipeline via API and returns a normalized Report JSON.
    """
    url = request.url.strip()
    fallback_brand = extract_brand_from_url(url)

    try:
        # --- PHASE 1: EXTRACTION ---
        print(f"[*] Starting Phase 1 (Extraction) for: {url}")
        extracted = run_extraction_pipeline(url)

        if isinstance(extracted, dict) and "error" in extracted:
            print(f"[!] Scraper fallback for {url}: {extracted['error']}")
            brand = str(extracted.get("brand_name") or fallback_brand).strip() or fallback_brand
            claims: List[Dict[str, Any]] = []
            extraction_status = str(extracted.get("extraction_status") or "failed")
        else:
            brand = str((extracted or {}).get("brand_name") or fallback_brand).strip() or fallback_brand
            claims = list((extracted or {}).get("claims_found") or [])
            extraction_status = str((extracted or {}).get("extraction_status") or "success")

        # --- PHASE 2: AGENTIC AUDIT ---
        print(f"[*] Starting Phase 2 (Agentic Reasoning) for: {brand}")
        initial_state: Dict[str, Any] = {
            "brand_name": brand,
            "url": url,
            "claims_found": claims,
            "extraction_status": extraction_status,
            "messages": [],
            "iteration_count": 0,
            "final_audit": "",
        }
        final_state = langgraph_app.invoke(initial_state, config={"recursion_limit": 20})

        # --- PHASE 3: SCORING, VALIDATION & RESPONSE ---
        audit_json = final_state.get("final_audit", "")
        if not isinstance(audit_json, str) or not audit_json.strip():
            raise ValueError("Agent workflow produced an empty final_audit payload.")

        return _parse_and_validate_report(audit_json, fallback_url=url, fallback_brand=brand)

    except HTTPException:
        raise
    except ValueError as exc:
        print(f"Audit Validation/Parse Error: {exc}")
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        print(f"Audit Failure: {exc}")
        raise HTTPException(status_code=500, detail=f"Audit failed: {str(exc)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=DEFAULT_PORT)