import pytest

from scanner.clusterer import cluster_pain_points
from scanner.models import CandidatePainPoint


def _candidate(
    post_id: str, problem_statement: str, intensity: int, willingness_to_pay: bool = True
) -> CandidatePainPoint:
    return CandidatePainPoint(
        post_id=post_id,
        subreddit="saas",
        problem_statement=problem_statement,
        evidence_quote="quote",
        intensity=intensity,
        willingness_to_pay=willingness_to_pay,
        source_url=f"https://reddit.com/{post_id}",
    )


def _fake_embed(texts: list[str]) -> list[list[float]]:
    # Two orthogonal directions: "expense" texts embed near [1, 0], "hiring" near [0, 1]
    return [[1.0, 0.0] if "expense" in t else [0.0, 1.0] for t in texts]


def test_cluster_pain_points_groups_similar_and_separates_dissimilar():
    candidates = [
        _candidate("p1", "expense tracking is a pain", intensity=3),
        _candidate("p2", "expense tracking is confusing", intensity=5),
        _candidate("p3", "hiring contractors is a pain", intensity=4),
    ]

    clusters = cluster_pain_points(candidates, embed_fn=_fake_embed, similarity_threshold=0.9)

    assert len(clusters) == 2
    frequencies = sorted(c.frequency for c in clusters)
    assert frequencies == [1, 2]
    expense_cluster = next(c for c in clusters if c.frequency == 2)
    # avg frustration (3, 5) -> 4.0, blended with wtp_rate=1.0 (both True) at WTP_WEIGHT=0.3:
    # 4.0*0.7 + 5*0.3 = 4.3
    assert expense_cluster.avg_intensity == pytest.approx(4.3)


def test_cluster_pain_points_folds_willingness_to_pay_into_intensity():
    candidates = [
        _candidate("p1", "expense tracking is a pain", intensity=3, willingness_to_pay=True),
        _candidate("p2", "expense tracking is confusing", intensity=3, willingness_to_pay=True),
        _candidate("p3", "hiring contractors is a pain", intensity=3, willingness_to_pay=False),
        _candidate("p4", "hiring contractors is confusing", intensity=3, willingness_to_pay=False),
    ]

    clusters = cluster_pain_points(candidates, embed_fn=_fake_embed, similarity_threshold=0.9)

    expense_cluster = next(c for c in clusters if "expense" in c.problem_statement)
    hiring_cluster = next(c for c in clusters if "hiring" in c.problem_statement)
    # Same raw frustration (3.0) for both, but expense candidates all signal
    # willingness-to-pay (wtp_rate=1.0) and hiring candidates don't (wtp_rate=0.0):
    # expense: 3.0*0.7 + 5*0.3 = 3.6, hiring: 3.0*0.7 + 0*0.3 = 2.1
    assert expense_cluster.avg_intensity == pytest.approx(3.6)
    assert hiring_cluster.avg_intensity == pytest.approx(2.1)


def test_cluster_pain_points_empty_input_returns_empty_list():
    assert cluster_pain_points([], embed_fn=_fake_embed) == []
