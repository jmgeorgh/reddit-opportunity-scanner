from scanner.models import (
    TIER_EMERGING,
    TIER_LEAD,
    TIER_STRONG,
    CandidatePainPoint,
    OpportunityCluster,
    Recommendation,
    RunStats,
    SolutionAngle,
    SubredditCoverage,
)
from scanner.reporter import render_report
from scanner.scorer import EvidenceThresholds

DAY = 86400


def _candidate(post_id: str, **extra) -> CandidatePainPoint:
    return CandidatePainPoint(
        post_id=post_id, subreddit="saas", problem_statement="x",
        evidence_quote=f"quote {post_id}", intensity=4,
        source_url=f"https://www.reddit.com/r/saas/comments/{post_id}/",
        created_utc=extra.get("created_utc", 20_000 * DAY),
        wtp_level=extra.get("wtp_level", 0), wtp_quote=extra.get("wtp_quote", ""),
        tools_mentioned=extra.get("tools", []),
    )


def _cluster(cluster_id: str, tier: str, people: int = 9) -> OpportunityCluster:
    return OpportunityCluster(
        cluster_id=cluster_id, problem_statement=f"Problem {cluster_id}",
        candidates=[_candidate(f"{cluster_id}a", wtp_level=2, wtp_quote="I'd pay $30", tools=["ToolX"]),
                    _candidate(f"{cluster_id}b")],
        frequency=2, avg_intensity=4.0, people=people, subreddits=["saas", "hvac"], weeks=3,
        money_signals=1, first_utc=20_000 * DAY, last_utc=20_020 * DAY, tier=tier,
        feasibility=4, composite_score=3.5,
        solutions=[SolutionAngle(description=f"Solution {cluster_id}", build_approach="b",
                                 feasibility_note="f")],
    )


def _stats() -> RunStats:
    return RunStats(
        window_days=30, since_utc=20_000 * DAY,
        subreddits={
            "saas": SubredditCoverage(posts_in_window=1200, new_posts=300),
            "hvac": SubredditCoverage(posts_in_window=0, new_posts=0, error="Timeout"),
        },
        problem_posts=140, pain_points=60, filtered_out={"builder or promoter": 12},
        extraction_backlog=25, triage_batches_failed=1, clusters_by_tier={"strong": 1, "lead": 1},
        llm_failures=2, empty_competition_searches=3,
    )


def test_report_opens_with_hypothesis_caveat_and_coverage():
    report = render_report([], [], _stats(), EvidenceThresholds())

    assert "hypothesis" in report.lower()
    assert "## Coverage" in report
    assert "1,200 posts" in report and "2 subreddits" in report
    assert "140" in report and "60" in report
    assert "builder or promoter: 12" in report
    assert "r/hvac" in report and "Timeout" in report
    assert "25 problem posts still waiting" in report
    assert "≥8 people" in report


def test_report_shows_evidence_under_each_recommendation():
    cluster = _cluster("c1", TIER_STRONG)
    rec = Recommendation(cluster_id="c1", solution=cluster.solutions[0], rationale="why",
                         competition_note="crowded", tier=TIER_STRONG)

    report = render_report([cluster], [rec], _stats(), EvidenceThresholds())

    assert "### 1. Solution c1" in report
    assert "9 people" in report and "r/hvac, r/saas" in report
    assert "2024-10-04" in report  # first sighting date
    assert "I'd pay $30" in report
    assert "https://www.reddit.com/r/saas/comments/c1a/" in report
    assert "ToolX" in report


def test_report_says_plainly_when_nothing_qualifies():
    report = render_report([_cluster("c1", TIER_LEAD, people=1)], [], _stats(), EvidenceThresholds())

    assert "No problem met the evidence bar" in report
    assert "## Leads" in report


def test_report_flags_emerging_recommendations_as_needing_validation():
    cluster = _cluster("c1", TIER_EMERGING, people=4)
    rec = Recommendation(cluster_id="c1", solution=cluster.solutions[0], rationale="why",
                         competition_note="n", tier=TIER_EMERGING)

    report = render_report([cluster], [rec], _stats(), EvidenceThresholds())

    assert "No problem reached Strong" in report
    assert "## Emerging patterns (needs validation)" in report


def test_report_pluralises_counts():
    cluster = _cluster("c1", TIER_STRONG, people=1)
    cluster.frequency, cluster.weeks, cluster.money_signals = 1, 1, 1

    report = render_report([cluster], [], _stats(), EvidenceThresholds())

    assert "1 person · 1 post · " in report and "1 week (" in report and "1 money signal ·" in report


def test_report_distinguishes_failed_recommendation_step_from_no_evidence():
    stats = _stats()
    stats.recommendation_failed = True

    report = render_report([_cluster("c1", TIER_STRONG)], [], stats, EvidenceThresholds())

    assert "recommendation step failed" in report
    assert "No problem met the evidence bar" not in report
