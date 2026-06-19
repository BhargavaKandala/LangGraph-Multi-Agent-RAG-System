from langgraph.graph import StateGraph, START, END
from state import AgentState
from agents import researcher_node, writer_node

def build_graph():
    # Initialize the graph using our strict type definition
    workflow = StateGraph(AgentState)
    
    # Register the nodes (our workers)
    workflow.add_node("Researcher", researcher_node)
    workflow.add_node("Writer", writer_node)
    
    # Define the execution pipeline
    workflow.add_edge(START, "Researcher")
    workflow.add_edge("Researcher", "Writer")
    workflow.add_edge("Writer", END)
    
    # Compile into an executable application
    return workflow.compile()