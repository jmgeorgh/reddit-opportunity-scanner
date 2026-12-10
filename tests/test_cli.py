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


def _run(store, archive, **window):
    return run_pipeline(
        subreddits=["hvac"], days=30, store=store, archive_client=archive,
        llm_client=RoutingAnthropicClient(_route), embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        search_fn=lambda q: ["x"], thresholds=EvidenceThresholds(), max_extract=100, workers=1,
        now_utc=NOW, **window,
    )


def test_since_and_until_limit_the_window_and_the_report_says_so(tmp_path):
    archive = _Archive({"hvac": [_post("old", 60, "a"), _post("mid", 40, "b"), _post("new", 5, "c")]})
    store = Store(tmp_path / "s.db")

    report, stats, _ = _run(store, archive, since_utc=NOW - 50 * DAY, until_utc=NOW - 30 * DAY)

    assert stats.posts_in_window == 1
    assert stats.problem_posts == 1
    assert stats.window_days == 20
    assert "- Window: " in report and " to " in report and "(20 days)" in report


def test_until_alone_counts_days_back_from_until(tmp_path):
    archive = _Archive({"hvac": [_post("old", 60, "a"), _post("mid", 40, "b"), _post("new", 5, "c")]})

    _, stats, _ = _run(Store(tmp_path / "s.db"), archive, until_utc=NOW - 30 * DAY)

    assert stats.posts_in_window == 1  # only "mid" falls in the 30 days before until
    assert stats.since_utc == NOW - 60 * DAY


def test_until_in_the_future_is_clamped_to_now(tmp_path):
    _, stats, _ = _run(Store(tmp_path / "s.db"), _Archive({}), until_utc=NOW + 10 * DAY)

    assert stats.until_utc == NOW


def test_empty_window_is_rejected(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="empty"):
        _run(Store(tmp_path / "s.db"), _Archive({}), since_utc=NOW - DAY, until_utc=NOW - 2 * DAY)


def test_window_bounds_are_inclusive_utc_days():
    import datetime as dt

    from scanner.cli import window_bounds

    since, until = window_bounds(dt.date(2026, 11, 1), dt.date(2026, 11, 1))

    assert until - since == DAY - 1
    assert dt.datetime.fromtimestamp(since, dt.UTC).isoformat() == "2026-11-01T00:00:00+00:00"
    assert window_bounds(None, None) == (None, None)


def test_parser_reads_dates_and_rejects_bad_ones():
    import pytest

    args = build_parser().parse_args(["--since", "2026-10-01", "--until", "2026-11-15"])
    assert (args.since.isoformat(), args.until.isoformat()) == ("2026-10-01", "2026-11-15")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--since", "Oct 1"])
