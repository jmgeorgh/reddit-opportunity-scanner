from scanner.models import CandidatePainPoint, OpportunityCluster
from scanner.scorer import score_clusters
from tests.fakes import make_fake_anthropic_client


def _cluster(cluster_id: str, frequency: int, avg_intensity: float) -> OpportunityCluster:
    candidates = [
        CandidatePainPoint(
            post_id=f"p{i}",
            subreddit="saas",
            problem_statement="X is broken",
            evidence_quote="ugh",
            intensity=int(avg_intensity),
            willingness_to_pay=True,
            source_url="https://reddit.com/x",
        )
        for i in range(frequency)
    ]
    return OpportunityCluster(
        cluster_id=cluster_id,
        problem_statement="X is broken",
        candidates=candidates,
        frequency=frequency,
        avg_intensity=avg_intensity,
    )


def test_score_clusters_ranks_higher_frequency_first():
    clusters = [_cluster("a", frequency=2, avg_intensity=3.0), _cluster("b", frequency=10, avg_intensity=3.0)]
    client = make_fake_anthropic_client(['{"feasibility": 4}', '{"feasibility": 4}'])

    result = score_clusters(client, model="m", clusters=clusters)

    assert result[0].cluster_id == "b"
    assert result[1].cluster_id == "a"


def test_score_clusters_defaults_feasibility_when_llm_fails():
    clusters = [_cluster("a", frequency=1, avg_intensity=3.0)]
    client = make_fake_anthropic_client([None, None, None])

    result = score_clusters(client, model="m", clusters=clusters)

    assert result[0].feasibility == 3


def test_score_clusters_defaults_feasibility_on_malformed_response():
    clusters = [_cluster("a", frequency=1, avg_intensity=3.0)]
    client = make_fake_anthropic_client(['{"not_feasibility": 4}'])

    result = score_clusters(client, model="m", clusters=clusters)

    assert result[0].feasibility == 3


def test_score_clusters_feasibility_can_outweigh_small_frequency_gap():
    clusters = [_cluster("a", frequency=5, avg_intensity=3.0), _cluster("b", frequency=6, avg_intensity=3.0)]
    client = make_fake_anthropic_client(['{"feasibility": 5}', '{"feasibility": 1}'])

    result = score_clusters(client, model="m", clusters=clusters)

    assert result[0].cluster_id == "a"
    assert result[1].cluster_id == "b"
