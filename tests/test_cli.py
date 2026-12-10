import json

from scanner.cli import DEFAULT_SUBREDDITS, _parse_csv, build_parser, run_pipeline
from scanner.clusterer import SPLIT_SYSTEM_PROMPT
from scanner.extractor import EXTRACTION_SYSTEM_PROMPT
from scanner.models import TIER_STRONG
from scanner.recommender import RECOMMENDATION_SYSTEM_PROMPT
from scanner.scorer import FEASIBILITY_SYSTEM_PROMPT, EvidenceThresholds
from scanner.solution_generator import SOLUTION_SYSTEM_PROMPT
from scanner.store import Store
from scanner.triage import TRIAGE_SYSTEM_PROMPT
from tests.fakes import RoutingAnthropicClient

DAY = 86400
NOW = 20_100 * DAY


def test_parse_csv_splits_and_strips():
    assert _parse_csv(" saas, smallbusiness ,sysadmin") == ["saas", "smallbusiness", "sysadmin"]


def test_parse_csv_ignores_empty_segments():
    assert _parse_csv("saas,,smallbusiness") == ["saas", "smallbusiness"]


def test_parser_defaults_cover_all_four_audiences():
    args = build_parser().parse_args([])

    subs = _parse_csv(args.subreddits)
    assert subs == DEFAULT_SUBREDDITS
    for expected in ("smallbusiness", "dentistry", "HVAC", "msp"):
        assert expected in subs
    assert args.days == 30
    assert args.db == "data/scanner.db"


class _Archive:
    def __init__(self, posts_by_sub):
        self.posts_by_sub = posts_by_sub

    def list_posts(self, subreddit, after, before, limit):
        posts = [p for p in self.posts_by_sub.get(subreddit, []) if after < p["created_utc"] < before]
        return sorted(posts, key=lambda p: -p["created_utc"])[:limit]

    def comment_tree(self, post_id):
        return [{"kind": "t1", "data": {"author": f"fan_{post_id}", "body": "same here", "replies": ""}}]


def _post(id, sub_day, author, title="Scheduling techs is chaos"):
    return {"id": id, "author": author, "title": title, "selftext": "help",
            "score": 5, "num_comments": 4, "created_utc": NOW - sub_day * DAY}


def _route(kwargs):
    system = kwargs["system"]
    content = kwargs["messages"][0]["content"]
    if system == TRIAGE_SYSTEM_PROMPT:
        lines = content.splitlines()
        return json.dumps({"problem_ids": [i for i, line in enumerate(lines) if "noise" not in line]})
    if system == EXTRACTION_SYSTEM_PROMPT:
        return json.dumps({
            "is_pain_point": True, "problem_statement": "Owners struggle to schedule technicians",
            "canonical_problem": "trades owner: scheduling technicians", "author_role": "sufferer",
            "is_small_business": True, "software_addressable": True, "intensity": 4,
            "wtp_level": 1, "wtp_quote": "we pay a dispatcher", "evidence_quote": "chaos",
            "corroborating_comment_ids": [0], "tools_mentioned": ["ServiceTitan"],
        })
    if system == SPLIT_SYSTEM_PROMPT:
        return json.dumps({"groups": [list(range(len(content.splitlines())))]})
    if system == FEASIBILITY_SYSTEM_PROMPT:
        return '{"feasibility": 4}'
    if system == SOLUTION_SYSTEM_PROMPT:
        return json.dumps({"solutions": [{"description": "Tech dispatch board", "build_approach": "web app",
                                          "feasibility_note": "ok", "search_query": "tech dispatch app"}]})
    if system == RECOMMENDATION_SYSTEM_PROMPT:
        return json.dumps({"picks": [{"candidate_id": "candidate-0", "rationale": "shared pain",
                                      "competition_note": "ServiceTitan is pricey"}]})
    raise AssertionError(f"unexpected prompt: {system[:40]}")


def test_run_pipeline_end_to_end_with_fakes(tmp_path):
    archive = _Archive({
        "hvac": [_post(f"h{i}", 3 + 7 * i, f"owner{i}") for i in range(3)] + [_post("noise1", 2, "x", title="noise: my new truck")],
        "plumbing": [_post("p0", 5, "plumber0")],
    })
    store = Store(tmp_path / "s.db")
    llm = RoutingAnthropicClient(_route)

    report, stats, recommendations = run_pipeline(
        subreddits=["hvac", "plumbing"], days=30, store=store, archive_client=archive,
        llm_client=llm, embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        search_fn=lambda q: ["ServiceTitan: field service software"],
        thresholds=EvidenceThresholds(), max_extract=100, workers=1, now_utc=NOW,
    )

    assert stats.posts_in_window == 5
    assert stats.problem_posts == 4
    assert stats.pain_points == 4
    assert stats.clusters_by_tier == {TIER_STRONG: 1}  # 4 posters + 4 commenters = 8 people
    assert [r.tier for r in recommendations] == [TIER_STRONG]
    assert "Tech dispatch board" in report and "8 people" in report

    # Second run: nothing new to fetch, triage, or extract.
    llm.requests.clear()
    _, stats2, _ = run_pipeline(
        subreddits=["hvac", "plumbing"], days=30, store=store, archive_client=archive,
        llm_client=llm, embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        search_fn=lambda q: ["x"], thresholds=EvidenceThresholds(), max_extract=100, workers=1,
        now_utc=NOW + 3600,
    )
    assert stats2.posts_triaged_now == 0 and stats2.extracted_now == 0
    assert not any(r["system"] in (TRIAGE_SYSTEM_PROMPT, EXTRACTION_SYSTEM_PROMPT) for r in llm.requests)
