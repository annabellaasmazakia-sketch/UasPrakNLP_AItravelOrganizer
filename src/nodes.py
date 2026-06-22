import json  # <-- Ini yang tadi kurang!

from src.state import TravelState
from src.chains import (
    parse_input_chain,
    generate_itinerary_chain,
    format_output_chain,
    safe_json_parse,
)
from src.tools import search_places

MAX_REVISIONS = 2
BUDGET_TOLERANCE = 1.10

from src.state import TravelState
from src.chains import (
    parse_input_chain,
    generate_itinerary_chain,
    format_output_chain,
    safe_json_parse,
)
from src.tools import search_places

MAX_REVISIONS = 2
BUDGET_TOLERANCE = 1.10

def parse_user_input(state: TravelState) -> dict:
    raw = parse_input_chain.invoke({"user_input": state["user_input"]})
    result = safe_json_parse(raw.content if hasattr(raw, 'content') else raw)
    return {
        "destination": result.get("destination", state.get("destination", "")),
        "duration_days": int(result.get("duration_days", state.get("duration_days", 1))),
        "budget_total": float(result.get("budget_total", state.get("budget_total", 5000000))),
        "interests": result.get("interests", state.get("interests", [])),
        "revision_count": 0,
    }

def search_places_node(state: TravelState) -> dict:
    results = search_places.invoke({
        "destination": state["destination"],
        "interests": state["interests"],
    })
    return {"search_results": results}

def generate_itinerary(state: TravelState) -> dict:
    raw = generate_itinerary_chain.invoke({
        "destination": state["destination"],
        "duration_days": state["duration_days"],
        "budget_total": state["budget_total"],
        "interests": ", ".join(state["interests"]),
        "search_results": state.get("search_results", []),
        "revision_notes": state.get("revision_notes") or "Tidak ada, ini percobaan pertama.",
    })
    result = safe_json_parse(raw.content if hasattr(raw, 'content') else raw)
    return {
        "itinerary": result,
        "estimated_cost": float(result.get("total_estimated_cost", 0)),
    }

def validate_budget(state: TravelState) -> dict:
    budget = state["budget_total"]
    estimated = state["estimated_cost"]
    revision_count = state.get("revision_count", 0)

    if estimated <= budget * BUDGET_TOLERANCE or revision_count >= MAX_REVISIONS:
        return {"budget_status": "ok"}

    selisih = estimated - budget
    return {
        "budget_status": "over_budget",
        "revision_count": revision_count + 1,
        "revision_notes": (
            f"Itinerary sebelumnya melebihi budget sebesar Rp {selisih:,.0f}. "
            f"Kurangi biaya dengan mengganti aktivitas/tempat makan yang lebih murah."
        ),
    }

def route_after_validation(state: TravelState) -> str:
    if state.get("budget_status") == "over_budget":
        return "generate_itinerary"
    return "format_output"

def format_output(state: TravelState) -> dict:
    res = format_output_chain.invoke({"itinerary_json": json.dumps(state["itinerary"])})
    text = res.content if hasattr(res, 'content') else res
    return {"final_output": text}