from langchain_core.tools import tool
from langchain_tavily import TavilySearch

@tool
def web_search(topic: str) -> str:
    """Search the web for information about a topic."""

    search = TavilySearch(
        max_results=5,
        topic="general",
        search_depth="advanced"
    )

    results = search.invoke({"query": topic})
    return str(results)