from dotenv import load_dotenv
import os
from tavily import TavilyClient
from langchain.tools import tool
import requests
from bs4 import BeautifulSoup

from rich import print

load_dotenv()
tavily=TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query:str)->str:
    """Search the web for reliable and recent information on a topic. Returns titles, URLs and Content snippets."""
    results=tavily.search(query=query,max_results=3)
    return "\n\n".join([f"URL: {result["url"]}\nTitle: {result["title"]}\nContent: {result["content"]}" for result in results["results"]])

# print(web_search.invoke("What's the recent news in AI"))

@tool
def scrape_url(url: str) -> str:
    """Visit a webpage URL and deeply extract its readable text content."""

    try:
        headers = {
            "User-Agent": "MyResearchAgent/1.0",
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9"
        }
        response = requests.get(
            url,
            headers=headers,
            timeout=15
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)[:2000]
        if text:
            return text
    except requests.RequestException as e:
        pass

    # Fallback to Tavily Extract
    try:
        response = tavily.extract(
            urls=[url],
            extract_depth="basic"
        )
        if response["results"]:
            return response["results"][0]["raw_content"][:5000]
        return f"Extraction failed for {url}"
    except Exception as e:
        return f"Tavily extraction failed: {e}"

# print(scrape_url.invoke("https://timesofindia.indiatimes.com/"))