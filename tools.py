import logging
from langchain_community.tools.ddg_search import DuckDuckGoSearchRun

# Set up basic logging so we can see what's happening under the hood
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def perform_search(query: str, max_retries: int = 3) -> str:
    """
    Executes a DuckDuckGo search with built-in retry logic.
    """
    search = DuckDuckGoSearchRun()
    
    for attempt in range(max_retries):
        try:
            logger.info(f"Search attempt {attempt + 1} for: '{query}'")
            results = search.run(query)
            return results
        except Exception as e:
            logger.warning(f"Search failed on attempt {attempt + 1}: {e}")
            if attempt == max_retries - 1:
                # Fallback: Instead of crashing, we return a string telling the LLM the search failed.
                return f"Error: Could not retrieve real-time data for '{query}'. Rely on general knowledge."