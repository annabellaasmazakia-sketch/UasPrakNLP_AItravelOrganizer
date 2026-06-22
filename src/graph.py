from langgraph.graph import StateGraph, END
from src.state import TravelState
from src.nodes import (
    parse_user_input, 
    search_places_node, 
    generate_itinerary, 
    validate_budget, 
    route_after_validation, 
    format_output
)

def create_travel_graph():
    # Initialize Graph dengan State yang sudah dibuat
    workflow = StateGraph(TravelState)
    
    # Tambahkan Node
    workflow.add_node("parse_input", parse_user_input)
    workflow.add_node("fetch_places", search_places_node)
    workflow.add_node("generate_itinerary", generate_itinerary)
    workflow.add_node("validate_budget", validate_budget)
    workflow.add_node("format_output", format_output)
    
    # Atur Alur Berurutan (Edges)
    workflow.set_entry_point("parse_input")
    workflow.add_edge("parse_input", "fetch_places")
    workflow.add_edge("fetch_places", "generate_itinerary")
    workflow.add_edge("generate_itinerary", "validate_budget")
    
    # Atur Alur Percabangan Kondisional (Conditional Edges)
    workflow.add_conditional_edges(
        "validate_budget",
        route_after_validation,
        {
            "generate_itinerary": "generate_itinerary", # Balik ke atas kalau over-budget
            "format_output": "format_output"            # Lanjut ke cetak laporan kalau aman
        }
    )
    
    workflow.add_edge("format_output", END)
    
    # Compile Graph
    return workflow.compile()