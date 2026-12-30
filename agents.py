from langchain_core.prompts import ChatPromptTemplate
from state import AgentState
from llm import invoke_with_fallback
from tools import perform_search

def researcher_node(state: AgentState):
    topic = state["topic"]
    print(f"-> Researcher is gathering intelligence on: '{topic}'...")
    
    # Execute our defensive search tool
    results = perform_search(f"key facts and latest news about {topic}")
    
    print("-> Research complete.")
    
    # Because we used Annotated[..., operator.add] in state.py, 
    # LangGraph knows to append this to the list, not overwrite it.
    return {"research_data": [results]}

def writer_node(state: AgentState):
    print("-> Writer is synthesizing the data and drafting...")
    topic = state["topic"]
    
    # Extract the most recent research payload
    data = state["research_data"][-1] if state["research_data"] else ""
    if not data.strip():
        return {"blog_post": "No sources could be retrieved, so nothing was written."}

    prompt = ChatPromptTemplate.from_template(
        """You are a senior technical writer. 
Write a concise, engaging blog post about "{topic}" 
based ONLY on the following research data:

{data}

Return just the blog post content in Markdown format."""
    )
    
    response = invoke_with_fallback(prompt.format_messages(topic=topic, data=data))
    
    print("-> Writing complete.")
    return {"blog_post": response.content}
