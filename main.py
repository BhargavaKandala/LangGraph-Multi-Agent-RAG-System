from graph import build_graph

if __name__ == "__main__":
    print("Initializing Multi-Agent Pipeline...\n")
    
    app = build_graph()
    
    # The initial payload matching our AgentState TypedDict
    inputs = {
        "topic": "The future of AI Agents in 2026",
        "research_data": [],
        "blog_post": "",
    }
    
    # Fire the graph
    result = app.invoke(inputs)
    
    print("\n" + "="*50)
    print("FINAL OUTPUT")
    print("="*50 + "\n")
    print(result["blog_post"])
    