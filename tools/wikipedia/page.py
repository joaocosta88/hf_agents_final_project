import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool
from markdownify import markdownify

API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "gaia-course-agent/1.0 (educational project)"}
MAX_CHARS = 60_000  # ~15k tokens


@tool
def wikipedia_page(title: str, as_of_date: str = "") -> str:
    """Read an English Wikipedia page as markdown, tables included.

    Args:
        title: The exact page title (use wikipedia_search to find it).
        as_of_date: Optional date such as "2022-12-31". When the question names a
            version of Wikipedia ("the 2022 version"), pass it to read the page
            as it was on that date instead of today.
    """
    if as_of_date:
        params = {"action": "parse", "oldid": revision_on(title, as_of_date)}
    else:
        params = {"action": "parse", "page": title, "redirects": 1}
    params |= {"prop": "text", "format": "json", "formatversion": 2}
    data = requests.get(API_URL, params=params, headers=HEADERS, timeout=30).json()
    if "error" in data:
        return f"Wikipedia error: {data['error']['info']}"

    soup = BeautifulSoup(data["parse"]["text"], "html.parser")
    for element in soup.select("sup.reference, .mw-editsection, .navbox, .reflist, style"):
        element.decompose()

    # markdown is a lot shorter than html and tables survive
    text = markdownify(str(soup), heading_style="ATX", strip=["a", "img"])
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + "\n\n[Page cut here: it is longer than this.]"
    return text


def revision_on(title, date):
    # last revision on or before date (YYYY-MM-DD)
    params = {
        "action": "query", "prop": "revisions", "titles": title, "redirects": 1,
        "rvlimit": 1, "rvdir": "older", "rvstart": f"{date}T23:59:59Z", "rvprop": "ids",
        "format": "json", "formatversion": 2,
    }
    page = requests.get(API_URL, params=params, headers=HEADERS, timeout=30).json()["query"]["pages"][0]
    if "revisions" not in page:
        raise ValueError(f"No version of '{title}' exists from on or before {date}.")
    return page["revisions"][0]["revid"]
