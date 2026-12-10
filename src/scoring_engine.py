import json
from typing import Any, Dict, List, Literal, Optional, Tuple

VerdictType = Literal["Approved", "Conditional", "Rejected"]

DIMENSION_SPECS: List[Tuple[str, int, str]] = [
    ("Materials & Sourcing", 25, "#4CAF50"),
    ("Certifications", 20, "#2196F3"),
    ("Carbon & Energy", 20, "#FF9800"),
    ("Waste & Packaging", 15, "#9C7A4D"),
    ("Supply Chain Ethics", 10, "#E57373"),
    ("Transparency & Reporting", 10, "#7E57C2"),
]


def _extract_first_json(text: str) -> str:
    """Return the first balanced JSON object or array from text, respecting quoted strings."""
    if not text:
        raise ValueError("Empty AI output")

    start_idx = None
    for i, ch in enumerate(text):
        if ch in "{[":
            start_idx = i
            break
    if start_idx is None:
        raise ValueError("No JSON object/array found in AI output")

    pairs = {"{": "}", "[": "]"}
    stack: List[str] = []
    in_string = False
    escape_next = False

    for i in range(start_idx, len(text)):
        ch = text[i]

        if in_string:
            if escape_next:
                escape_next = False
            elif ch == "\\":
                escape_next = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack[-1] != ch:
                raise ValueError("Unbalanced JSON in AI output")
            stack.pop()
            if not stack:
                return text[start_idx : i + 1]

    raise ValueError("Unterminated JSON in AI output")


def _safe_float(val: Any, default: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, num))


def _determine_verdict(
    score: int,
    red_flags: List[Dict[str, Any]],
    claims: Optional[List[Dict[str, Any]]] = None,
) -> VerdictType:
    has_high_severity = any(
        isinstance(rf, dict) and str(rf.get("severity", "")).lower() == "high"
        for rf in red_flags
    )
    has_med_severity = any(
        isinstance(rf, dict) and str(rf.get("severity", "")).lower() == "medium"
        for rf in red_flags
    )
    if has_high_severity:
        return "Rejected"
    if not claims and not has_med_severity:
        return "Approved" if score >= 70 else "Conditional"
    if score < 40:
        return "Rejected"
    if score >= 70:
        return "Approved"
    return "Conditional"


def score_audit_report(report_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministically computes the 6-dimension breakdown, overall sustainabilityScore,
    and recommendation alignment for a frontend-compatible Report dictionary.
    """
    claims = report_data.get("claims") if isinstance(report_data.get("claims"), list) else []
    certifications = (
        report_data.get("certifications") if isinstance(report_data.get("certifications"), list) else []
    )
    red_flags = report_data.get("redFlags") if isinstance(report_data.get("redFlags"), list) else []

    verified_claims = sum(
        1 for c in claims if isinstance(c, dict) and str(c.get("status", "")).lower() == "verified"
    )
    misleading_claims = sum(
        1 for c in claims if isinstance(c, dict) and str(c.get("status", "")).lower() == "misleading"
    )
    unverified_claims = sum(
        1 for c in claims if isinstance(c, dict) and str(c.get("status", "")).lower() == "unverified"
    )
    found_certs = sum(
        1 for cert in certifications if isinstance(cert, dict) and bool(cert.get("found", False))
    )
    high_flags = sum(
        1 for rf in red_flags if isinstance(rf, dict) and str(rf.get("severity", "")).lower() == "high"
    )
    med_flags = sum(
        1 for rf in red_flags if isinstance(rf, dict) and str(rf.get("severity", "")).lower() == "medium"
    )

    raw_dim_scores = {
        "Materials & Sourcing": (
            10 + verified_claims * 5 + found_certs * 3 - misleading_claims * 6 - high_flags * 4
        ),
        "Certifications": (
            found_certs * 7 + verified_claims * 3 - high_flags * 4
        ),
        "Carbon & Energy": (
            9 + verified_claims * 4 + found_certs * 2 - misleading_claims * 5 - high_flags * 3
        ),
        "Waste & Packaging": (
            7 + verified_claims * 3 + found_certs * 2 - med_flags * 2 - high_flags * 3
        ),
        "Supply Chain Ethics": (
            5 + found_certs * 2 + verified_claims * 2 - high_flags * 3
        ),
        "Transparency & Reporting": (
            5
            + (3 if claims else 0)
            + (2 if found_certs > 0 else 0)
            + min(2, verified_claims)
            - misleading_claims * 3
            - med_flags
            - (1 if unverified_claims > 4 else 0)
        ),
    }

    breakdown: List[Dict[str, Any]] = []
    total_score = 0
    for param, max_score, color in DIMENSION_SPECS:
        clamped = max(0, min(max_score, int(raw_dim_scores.get(param, 0))))
        breakdown.append(
            {
                "parameter": param,
                "score": clamped,
                "maxScore": max_score,
                "color": color,
            }
        )
        total_score += clamped

    sustainability_score = max(0, min(100, total_score))
    verdict = _determine_verdict(sustainability_score, red_flags, claims)

    existing_rec = report_data.get("recommendation") if isinstance(report_data.get("recommendation"), dict) else {}
    reasons = existing_rec.get("reasons") if isinstance(existing_rec.get("reasons"), list) and existing_rec.get("reasons") else [
        f"Deterministic score {sustainability_score}/100 across six sustainability dimensions.",
        f"Verified claims: {verified_claims}, Misleading claims: {misleading_claims}, Verified certifications: {found_certs}.",
    ]
    summary = str(existing_rec.get("summary") or "").strip() or (
        f"Audit completed with deterministic sustainability score {sustainability_score}/100 ({verdict})."
    )

    updated = dict(report_data)
    updated["sustainabilityScore"] = sustainability_score
    updated["scoreBreakdown"] = breakdown
    updated["recommendation"] = {
        "verdict": verdict,
        "score": sustainability_score,
        "reasons": [str(r) for r in reasons],
        "summary": summary,
    }
    return updated


def calculate_trust_score(ai_json_output: str) -> dict:
    """
    Legacy/CLI trust score helper. If given a full Report object, delegates to
    score_audit_report(); otherwise scores legacy claim/verdict payloads safely.
    """
    try:
        clean_json = _extract_first_json(ai_json_output)
        data = json.loads(clean_json)

        if isinstance(data, list):
            data = data[0] if len(data) > 0 and isinstance(data[0], dict) else {}

        if not isinstance(data, dict):
            raise ValueError("Parsed JSON root is not an object")

        if "scoreBreakdown" in data or "claims" in data:
            scored_report = score_audit_report(data)
            score_val = float(scored_report["sustainabilityScore"])
            level = (
                "Certified Excellence 🏆" if score_val >= 85
                else "High Trust ✅" if score_val >= 70
                else "Medium Trust ⚠️" if score_val >= 45
                else "Greenwashing Detected 🚨"
            )
            return {
                "final_score": round(score_val, 1),
                "level": level,
                "details": scored_report,
            }

        confidence = _safe_float(data.get("confidence"), 0.9, 0.0, 1.0)
        category = str(data.get("category") or "vague").lower()
        verdict = str(data.get("verdict") or "UNCERTAIN").upper()
        reasoning = str(data.get("reasoning") or "").lower()

        if verdict == "VERIFIED":
            base_score = 80.0
        elif verdict == "FLAGGED":
            base_score = 20.0
        else:
            base_score = 50.0

        weights = {
            "brand_level": 10.0,
            "product_material": 10.0,
            "industry_specific": 15.0,
            "vague": -20.0,
        }
        category_weight = weights.get(category, 5.0)

        adjustment = (
            category_weight * confidence
            if verdict == "VERIFIED"
            else -(abs(category_weight) * confidence)
        )

        bonus = 0.0
        if verdict == "VERIFIED":
            registries = ["b-corp", "gots", "fsc", "peta", "match found"]
            for reg in registries:
                if reg in reasoning:
                    bonus += 3.0

        final_score = max(0.0, min(100.0, base_score + adjustment + bonus))

        if final_score >= 85:
            level = "Certified Excellence 🏆"
        elif final_score >= 70:
            level = "High Trust ✅"
        elif final_score >= 45:
            level = "Medium Trust ⚠️"
        else:
            level = "Greenwashing Detected 🚨"

        return {
            "final_score": round(final_score, 1),
            "level": level,
            "details": data,
        }

    except Exception as e:
        print(f"Scoring Error: {e}")
        return {
            "final_score": 0,
            "level": "Error",
            "details": {"reasoning": f"Failed to parse AI output: {str(e)}"},
        }