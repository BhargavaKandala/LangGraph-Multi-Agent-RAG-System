from typing import TypedDict, List, Annotated
import operator

# The state dictionary that gets passed between our agents.
class AgentState(TypedDict):
    topic: str
    # Annotated with operator.add tells LangGraph to append to this list, not overwrite it.
    research_data: Annotated[List[str], operator.add]
    blog_post: str