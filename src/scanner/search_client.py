from __future__ import annotations

import requests
from bs4 import BeautifulSoup


def search_web(query: str, max_results: int = 5) -> list[str]:
    response = requests.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers={"User-Agent": "Mozilla/5.0 (reddit-opportunity-scanner)"},
        timeout=10,
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    snippets = [el.get_text(strip=True) for el in soup.select(".result__snippet")]
    return snippets[:max_results]
