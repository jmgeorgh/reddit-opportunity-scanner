from __future__ import annotations

import argparse

import anthropic
import voyageai

from scanner.clusterer import cluster_pain_points
from scanner.config import ScanConfig
from scanner.embedding_client import embed_texts
from scanner.extractor import extract_pain_points
from scanner.fetcher import build_reddit_client, fetch_posts
from scanner.recommender import recommend_top
from scanner.reporter import render_report, write_report
from scanner.scorer import score_clusters
from scanner.search_client import search_web
from scanner.solution_generator import generate_solutions

EXTRACTION_MODEL = "claude-haiku-4-5-20251001"
JUDGMENT_MODEL = "claude-sonnet-5"

DEFAULT_SEARCH_TERMS = "wish there was,does anyone know a tool,so frustrated with,would pay for"


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def run(subreddits: list[str], search_terms: list[str], limit: int, output_path: str) -> None:
    config = ScanConfig.from_env(subreddits=subreddits, search_terms=search_terms, limit=limit)

    reddit_client = build_reddit_client(config)
    llm_client = anthropic.Anthropic(api_key=config.anthropic_api_key)
    voyage_client = voyageai.Client(api_key=config.voyage_api_key)

    posts = fetch_posts(reddit_client, config.subreddits, config.search_terms, config.limit)
    candidates = extract_pain_points(llm_client, EXTRACTION_MODEL, posts)

    def embed_fn(texts: list[str]) -> list[list[float]]:
        return embed_texts(voyage_client, texts)

    clusters = cluster_pain_points(candidates, embed_fn)
    clusters = score_clusters(llm_client, JUDGMENT_MODEL, clusters)
    clusters = generate_solutions(llm_client, JUDGMENT_MODEL, clusters, top_n=10)
    recommendations = recommend_top(llm_client, JUDGMENT_MODEL, search_web, clusters, top_n=3)

    report = render_report(clusters, recommendations)
    write_report(report, output_path)
    print(f"Report written to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan Reddit for solo-founder SaaS opportunities.")
    parser.add_argument("--subreddits", required=True, help="Comma-separated subreddit names")
    parser.add_argument("--search-terms", default=DEFAULT_SEARCH_TERMS, help="Comma-separated search terms")
    parser.add_argument("--limit", type=int, default=100, help="Max posts per subreddit per search term")
    parser.add_argument("--output", default="reports/scan-report.md", help="Output markdown file path")
    args = parser.parse_args()

    run(
        subreddits=_parse_csv(args.subreddits),
        search_terms=_parse_csv(args.search_terms),
        limit=args.limit,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
