from scanner.models import CandidatePainPoint, OpportunityCluster
from scanner.solution_generator import generate_solutions
from tests.fakes import make_fake_anthropic_client


def _cluster(cluster_id: str) -> OpportunityCluster:
    return OpportunityCluster(
        cluster_id=cluster_id,
        problem_statement=f"Problem {cluster_id}",
        candidates=[
            CandidatePainPoint(
                post_id="p1", subreddit="saas", problem_statement="x", evidence_quote="y",
                intensity=4, willingness_to_pay=True, source_url="https://reddit.com/x",
            )
        ],
        frequency=1,
        avg_intensity=4.0,
    )


def test_generate_solutions_populates_top_n_only():
    clusters = [_cluster("a"), _cluster("b")]
    response = (
        '{"solutions": [{"description": "A dashboard", "build_approach": "Next.js app", '
        '"feasibility_note": "easy"}]}'
    )
    client = make_fake_anthropic_client([response])

    result = generate_solutions(client, model="m", clusters=clusters, top_n=1)

    assert len(result[0].solutions) == 1
    assert result[0].solutions[0].description == "A dashboard"
    assert result[1].solutions == []


def test_generate_solutions_skips_failed_calls_without_crashing():
    clusters = [_cluster("a")]
    client = make_fake_anthropic_client([None, None, None])

    result = generate_solutions(client, model="m", clusters=clusters, top_n=10)

    assert result[0].solutions == []


def test_generate_solutions_skips_malformed_response_without_crashing():
    clusters = [_cluster("a"), _cluster("b")]
    client = make_fake_anthropic_client(
        ['{"solutions": [{"description": "no other keys"}]}',
         '{"solutions": [{"description": "A dashboard", "build_approach": "Next.js app", '
         '"feasibility_note": "easy"}]}']
    )

    result = generate_solutions(client, model="m", clusters=clusters, top_n=10)

    assert result[0].solutions == []
    assert len(result[1].solutions) == 1
