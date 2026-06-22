from typing import TypedDict, List, Optional

class TravelState(TypedDict):
    user_input: str
    destination: str
    duration_days: int
    budget_total: float
    interests: List[str]
    search_results: List[dict]
    itinerary: Optional[dict]
    estimated_cost: Optional[float]
    budget_status: Optional[str]
    revision_count: Optional[int]
    revision_notes: Optional[str]
    final_output: Optional[str]