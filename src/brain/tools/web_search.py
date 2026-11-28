from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from src.config import settings

@tool
def web_search(topic: str) -> str:
    """Search the web for current information about a topic."""

    search = TavilySearch(
        max_results=3,
        topic="general",
        search_depth="basic",
        tavily_api_key=settings.tavily_api_key,
    )

    response = search.invoke({"query": topic})

    if not isinstance(response, dict):
        return str(response)[:500]

    results = response.get("results", [])
    if not results:
        return "No results found."

    return "\n".join(
        f"- {r.get('title', '')}: {r.get('content', '')[:300]}"
        for r in results
    )