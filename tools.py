from langchain_community.tools.tavily_search import TavilySearchResults

def get_search_tool(max_results: int = 3):
    """
    Returns a Tavily web search tool.

    Requires TAVILY_API_KEY in your environment.
    Free tier: https://app.tavily.com  (1000 searches/month)

    max_results: how many results to return per search query.
    Keep this low (2-3) to stay within context limits early on.
    """
    return TavilySearchResults(max_results=max_results)