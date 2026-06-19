from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from state import AgentState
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
    data = state["research_data"][-1] if state["research_data"] else "No data found."
    
    # Connect to the local Ollama instance you are setting up
# Connect to local Ollama, explicitly forcing 0 GPU layers (CPU only) to bypass the CUDA crash
    llm = ChatOllama(model="llama3", temperature=0.7, num_gpu=0)
    
    prompt = ChatPromptTemplate.from_template(
        """You are a senior technical writer. 
Write a concise, engaging blog post about "{topic}" 
based ONLY on the following research data:

{data}

Return just the blog post content in Markdown format."""
    )
    
    chain = prompt | llm
    response = chain.invoke({"topic": topic, "data": data})
    
    print("-> Writing complete.")
    return {"blog_post": response.content}