import json
from typing import Any, Dict

from src.scoring_engine import calculate_trust_score

CASES: list[tuple[str, str]] = [
    (
        "trailing_chatter",
        '{"confidence":0.8,"category":"brand_level","verdict":"VERIFIED","reasoning":"b-corp found"} some trailing chatter',
    ),
    (
        "concatenated_json",
        '{"confidence":0.7,"category":"product_material","verdict":"FLAGGED","reasoning":""}{"confidence":0.9}',
    ),
    (
        "wrapped_with_preamble",
        'Response:\nHere is the result:\n{"confidence":0.95,"category":"brand_level","verdict":"VERIFIED","reasoning":"match found in gots"}\nThanks',
    ),
    (
        "json_array",
        '[{"confidence":0.6,"category":"industry_specific","verdict":"UNCERTAIN","reasoning":"no matches"}]\nMore text',
    ),
]


def _run_case(name: str, payload: str) -> Dict[str, Any]:
    try:
        result = calculate_trust_score(payload)
        assert isinstance(result, dict), "Expected dict result from calculate_trust_score"
        return {"status": "ok", "result": result}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def test_scoring_edge_cases() -> None:
    for name, payload in CASES:
        outcome = _run_case(name, payload)
        assert outcome["status"] == "ok", f"Case '{name}' failed unexpectedly: {outcome}"


if __name__ == "__main__":
    for idx, (name, payload) in enumerate(CASES, start=1):
        print(f"--- Case {idx}: {name} ---")
        outcome = _run_case(name, payload)
        print(json.dumps(outcome, indent=2, default=str))
    print("Done")