from scanner.models import CandidatePainPoint, OpportunityCluster, Recommendation, SolutionAngle
from scanner.reporter import render_report, write_report


def _cluster() -> OpportunityCluster:
    return OpportunityCluster(
        cluster_id="cluster-0",
        problem_statement="Expense tracking is painful",
        candidates=[
            CandidatePainPoint(
                post_id="p1", subreddit="saas", problem_statement="x",
                evidence_quote="so annoying to track expenses", intensity=4,
                willingness_to_pay=True, source_url="https://reddit.com/p1",
            )
        ],
        frequency=12,
        avg_intensity=4.0,
        feasibility=4,
        composite_score=8.4,
        solutions=[SolutionAngle(description="A tiny expense tracker", build_approach="Next.js + Stripe", feasibility_note="easy")],
    )


def _recommendation() -> Recommendation:
    return Recommendation(
        cluster_id="cluster-0",
        solution=SolutionAngle(description="A tiny expense tracker", build_approach="Next.js + Stripe", feasibility_note="easy"),
        rationale="High frequency, low competition",
        competition_note="No dominant existing player found",
    )


def test_render_report_includes_all_sections():
    report = render_report([_cluster()], [_recommendation()])

    assert "# Reddit Opportunity Scan Report" in report
    assert "## Recommended: Top 3" in report
    assert "A tiny expense tracker" in report
    assert "## Top 10 Pain Points" in report
    assert "Expense tracking is painful" in report
    assert "so annoying to track expenses" in report
    assert "## Full Ranked List" in report


def test_render_report_handles_no_recommendations():
    report = render_report([_cluster()], [])

    assert "_No recommendations generated._" in report


def test_write_report_writes_file(tmp_path):
    output_path = tmp_path / "report.md"

    write_report("hello", str(output_path))

    assert output_path.read_text(encoding="utf-8") == "hello"
