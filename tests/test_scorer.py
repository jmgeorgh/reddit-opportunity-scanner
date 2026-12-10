from scanner.models import TIER_EMERGING, TIER_LEAD, TIER_STRONG, OpportunityCluster, RunStats
from scanner.scorer import EvidenceThresholds, assign_tier, score_clusters
from tests.fakes import make_fake_anthropic_client


def _cluster(cluster_id: str, people: int, subreddits: int = 2, weeks: int = 3, money: int = 1,
             intensity: float = 3.0) -> OpportunityCluster:
    return OpportunityCluster(
        cluster_id=cluster_id,
        problem_statement=f"problem {cluster_id}",
        candidates=[],
        frequency=people,
        avg_intensity=intensity,
        people=people,
        subreddits=[f"s{i}" for i in range(subreddits)],
        weeks=weeks,
        money_signals=money,
    )


def test_assign_tier_requires_every_strong_condition():
    t = EvidenceThresholds()
    assert assign_tier(_cluster("a", people=8), t) == TIER_STRONG
    assert assign_tier(_cluster("a", people=8, subreddits=1), t) == TIER_EMERGING
    assert assign_tier(_cluster("a", people=8, weeks=2), t) == TIER_EMERGING
    assert assign_tier(_cluster("a", people=8, money=0), t) == TIER_EMERGING
    assert assign_tier(_cluster("a", people=3), t) == TIER_EMERGING
    assert assign_tier(_cluster("a", people=2), t) == TIER_LEAD


def test_thresholds_are_configurable():
    t = EvidenceThresholds(strong_people=4, emerging_people=2)
    assert assign_tier(_cluster("a", people=4), t) == TIER_STRONG
    assert assign_tier(_cluster("a", people=2), t) == TIER_EMERGING


def test_tier_outranks_score_and_leads_skip_feasibility():
    lead = _cluster("lead", people=1, intensity=5.0, money=3)
    emerging = _cluster("emerging", people=4, intensity=2.0, money=0)
    strong = _cluster("strong", people=9, intensity=2.0)
    client = make_fake_anthropic_client(['{"feasibility": 3}', '{"feasibility": 3}'])
    stats = RunStats()

    result = score_clusters(client, "m", [lead, emerging, strong], EvidenceThresholds(), stats,
                            workers=1)

    assert [c.cluster_id for c in result] == ["strong", "emerging", "lead"]
    assert client.calls == 2
    assert result[2].feasibility == 0
    assert stats.clusters_by_tier == {"strong": 1, "emerging": 1, "lead": 1}


def test_more_people_beats_more_anger_within_a_tier():
    loud = _cluster("loud", people=3, intensity=5.0)
    common = _cluster("common", people=7, intensity=3.0)
    client = make_fake_anthropic_client(['{"feasibility": 3}', '{"feasibility": 3}'])

    result = score_clusters(client, "m", [loud, common], EvidenceThresholds(), RunStats(), workers=1)

    assert [c.cluster_id for c in result] == ["common", "loud"]


def test_feasibility_failure_defaults_and_is_counted():
    client = make_fake_anthropic_client([None, None, None])
    stats = RunStats()

    [cluster] = score_clusters(client, "m", [_cluster("a", people=5)], EvidenceThresholds(), stats,
                               workers=1)

    assert cluster.feasibility == 3
    assert stats.llm_failures == 1


def test_emerging_needs_more_than_one_thread():
    one_thread = _cluster("a", people=6)
    one_thread.frequency = 1

    assert assign_tier(one_thread, EvidenceThresholds()) == TIER_LEAD
