
from ddgs import DDGS
from langchain_core.tools import tool


@tool
def web_search(query: str) -> str:
    """Search the internet for current information,
    news, facts, and research topics."""

    try:
        results = list(
            DDGS().text(query, max_results=5)
        )

        if not results:
            return "No search results found."

        formatted_results = []

        for index, result in enumerate(results, start=1):

            title = result.get("title", "")
            url = result.get("href", "")
            body = result.get("body", "")

            formatted_results.append(
                f"Result {index}\n"
                f"Title: {title}\n"
                f"URL: {url}\n"
                f"Content: {body}"
            )

        return "\n\n".join(formatted_results)

    except Exception as e:
        return f"Web search failed: {str(e)}"