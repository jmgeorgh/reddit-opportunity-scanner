import pytest

from scanner.clusterer import cluster_pain_points
from scanner.models import CandidatePainPoint

WEEK = 7 * 86400


def _candidate(post_id: str, text: str, intensity: int = 3, **extra) -> CandidatePainPoint:
    return CandidatePainPoint(
        post_id=post_id,
        subreddit=extra.get("subreddit", "saas"),
        problem_statement=f"long statement about {text}",
        canonical_problem=extra.get("canonical", text),
        evidence_quote="quote",
        intensity=intensity,
        source_url=f"https://reddit.com/{post_id}",
        author=extra.get("author", f"op_{post_id}"),
        created_utc=extra.get("created_utc", 10 * WEEK),
        wtp_level=extra.get("wtp_level", 0),
        corroborating_authors=extra.get("corroborating", []),
        has_body=extra.get("has_body", True),
    )


def _fake_embed(texts: list[str]) -> list[list[float]]:
    # "expense" texts embed near [1, 0], everything else near [0, 1].
    return [[1.0, 0.0] if "expense" in t else [0.0, 1.0] for t in texts]


def test_clusters_on_canonical_problem_and_averages_raw_intensity():
    candidates = [
        _candidate("p1", "expense tracking", intensity=3),
        _candidate("p2", "expense approvals", intensity=5),
        _candidate("p3", "hiring contractors", intensity=4),
    ]

    clusters = cluster_pain_points(candidates, embed_fn=_fake_embed, similarity_threshold=0.9)

    assert sorted(c.frequency for c in clusters) == [1, 2]
    expense = next(c for c in clusters if c.frequency == 2)
    assert expense.avg_intensity == pytest.approx(4.0)


def test_embeds_canonical_problem_not_long_statement():
    seen: list[str] = []

    def recording_embed(texts):
        seen.extend(texts)
        return _fake_embed(texts)

    cluster_pain_points([_candidate("p1", "expense tracking")], embed_fn=recording_embed)

    assert seen == ["expense tracking"]


def test_counts_distinct_people_subreddits_weeks_and_money():
    candidates = [
        _candidate("p1", "expense a", author="alice", subreddit="saas", created_utc=10 * WEEK,
                   corroborating=["bob", "carol"], wtp_level=0),
        _candidate("p2", "expense b", author="alice", subreddit="smallbusiness",
                   created_utc=12 * WEEK, corroborating=["bob"], wtp_level=2),
        _candidate("p3", "expense c", author="[deleted]", subreddit="saas",
                   created_utc=12 * WEEK + 3600, wtp_level=1),
    ]

    [cluster] = cluster_pain_points(candidates, embed_fn=_fake_embed)

    assert cluster.frequency == 3
    assert cluster.people == 4  # alice, bob, carol, and one deleted author counted once per post
    assert cluster.subreddits == ["saas", "smallbusiness"]
    assert cluster.weeks == 2
    assert cluster.money_signals == 2
    assert (cluster.first_utc, cluster.last_utc) == (10 * WEEK, 12 * WEEK + 3600)


def test_compares_against_centroid_not_first_member():
    vectors = {"a": [1.0, 0.0], "b": [0.8, 0.6], "c": [0.6428, 0.7660]}

    def embed(texts):
        return [vectors[t] for t in texts]

    candidates = [_candidate("p1", "a"), _candidate("p2", "b"), _candidate("p3", "c")]

    clusters = cluster_pain_points(candidates, embed_fn=embed, similarity_threshold=0.75)

    # c (50 degrees) is 0.64 similar to a but 0.85 similar to the a+b centroid.
    assert [c.frequency for c in clusters] == [3]


def test_empty_input_returns_empty_list():
    assert cluster_pain_points([], embed_fn=_fake_embed) == []


def test_embeds_problem_part_without_who_prefix():
    seen: list[str] = []

    def recording_embed(texts):
        seen.extend(texts)
        return _fake_embed(texts)

    cluster_pain_points(
        [_candidate("p1", "x", canonical="Dental practice owner: expense approvals")],
        embed_fn=recording_embed,
    )

    assert seen == ["expense approvals"]


def test_split_fn_divides_embedding_groups_into_same_problem_sets():
    candidates = [
        _candidate("p1", "expense a", canonical="owner: expense a"),
        _candidate("p2", "expense b", canonical="owner: expense b"),
        _candidate("p3", "expense c", canonical="owner: expense c"),
        _candidate("p4", "hiring", canonical="owner: hiring"),
    ]
    calls: list[list[str]] = []

    def split(texts):
        calls.append(texts)
        return [[0, 2], [1]]

    clusters = cluster_pain_points(candidates, embed_fn=_fake_embed, split_fn=split)

    assert calls == [["owner: expense a", "owner: expense b", "owner: expense c"]]  # singletons skip
    assert sorted(c.frequency for c in clusters) == [1, 1, 2]
    pair = next(c for c in clusters if c.frequency == 2)
    assert {m.post_id for m in pair.candidates} == {"p1", "p3"}


def test_split_fn_output_is_sanitised():
    candidates = [_candidate(f"p{i}", f"expense {i}") for i in range(4)]

    def sloppy_split(texts):
        return [[0, 1, 1, 99], [1, "x"], [2]]  # duplicate, out of range, junk; 3 missing

    clusters = cluster_pain_points(candidates, embed_fn=_fake_embed, split_fn=sloppy_split)

    groups = sorted(sorted(m.post_id for m in c.candidates) for c in clusters)
    assert groups == [["p0", "p1"], ["p2"], ["p3"]]


def test_split_failure_falls_back_to_strict_embedding_threshold():
    vectors = {"a": [1.0, 0.0], "b": [0.95, 0.312], "c": [0.6, 0.8]}
    candidates = [_candidate("p1", "a"), _candidate("p2", "b"), _candidate("p3", "c")]

    def failing_split(texts):
        return None

    clusters = cluster_pain_points(
        candidates, embed_fn=lambda ts: [vectors[t] for t in ts], split_fn=failing_split,
        similarity_threshold=0.65,
    )

    assert sorted(c.frequency for c in clusters) == [1, 2]


def test_llm_split_fn_parses_groups_and_reports_failure():
    from scanner.clusterer import SPLIT_SYSTEM_PROMPT, make_llm_split_fn
    from tests.fakes import make_fake_anthropic_client

    client = make_fake_anthropic_client(['{"groups": [[0, 2], [1]]}', None, None, None])
    split = make_llm_split_fn(client, "m")

    assert split(["a: x", "b: y", "c: x"]) == [[0, 2], [1]]
    assert client.last_kwargs["system"] == SPLIT_SYSTEM_PROMPT
    assert "[0] a: x" in client.last_kwargs["messages"][0]["content"]
    assert split(["a", "b"]) is None


def test_failed_split_is_counted_by_the_caller():
    from scanner.models import RunStats

    stats = RunStats()
    candidates = [_candidate("p1", "expense a"), _candidate("p2", "expense b")]

    cluster_pain_points(candidates, embed_fn=_fake_embed, split_fn=lambda texts: None, stats=stats)

    assert stats.llm_failures == 1


def test_empty_problem_part_falls_back_to_full_text():
    seen: list[str] = []

    def recording_embed(texts):
        seen.extend(texts)
        return _fake_embed(texts)

    cluster_pain_points([_candidate("p1", "x", canonical="owner:")], embed_fn=recording_embed)

    assert seen == ["owner:"]


def test_clusters_a_few_thousand_candidates_quickly():
    import random
    import time

    rng = random.Random(0)
    centres = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(300)]
    vectors = {}
    candidates = []
    for i in range(3000):
        centre = centres[i % 300]
        vectors[f"t{i}"] = [c + rng.gauss(0, 0.05) for c in centre]
        candidates.append(_candidate(f"p{i}", f"t{i}"))

    start = time.monotonic()
    clusters = cluster_pain_points(candidates, embed_fn=lambda ts: [vectors[t] for t in ts])

    assert time.monotonic() - start < 5
    assert 250 <= len(clusters) <= 350


def test_label_prefers_members_whose_post_has_a_body():
    vectors = {"expense central": [1.0, 0.0], "expense left": [0.8, 0.6], "expense right": [0.8, -0.6]}

    candidates = [
        _candidate("p1", "expense central", has_body=False),
        _candidate("p2", "expense left"),
        _candidate("p3", "expense right"),
    ]

    [cluster] = cluster_pain_points(
        candidates, embed_fn=lambda texts: [vectors[t] for t in texts], similarity_threshold=0.5
    )

    assert cluster.problem_statement == "long statement about expense left"
