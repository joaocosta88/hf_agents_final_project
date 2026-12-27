import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "gaia-course-agent/1.0 (educational project)"}


@tool
def wikipedia_search(query: str) -> str:
    """Search English Wikipedia and return matching page titles with a short snippet.

    Use it to find the exact title to pass to wikipedia_page.
    """
    params = {"action": "query", "list": "search", "srsearch": query, "srlimit": 8, "format": "json"}
    results = requests.get(API_URL, params=params, headers=HEADERS, timeout=30).json()["query"]["search"]
    if not results:
        return "No results."

    lines = []
    for result in results:
        snippet = BeautifulSoup(result["snippet"], "html.parser").get_text()
        lines.append(f"- {result['title']}: {snippet}")
    return "\n".join(lines)
