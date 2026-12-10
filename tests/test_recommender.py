from scanner.models import (
    TIER_EMERGING,
    TIER_LEAD,
    TIER_STRONG,
    CandidatePainPoint,
    OpportunityCluster,
    RunStats,
    SolutionAngle,
)
from scanner.recommender import recommend_top
from tests.fakes import make_fake_anthropic_client


def _cluster_with_solution(
    cluster_id: str, description: str, tier: str = TIER_STRONG
) -> OpportunityCluster:
    return OpportunityCluster(
        cluster_id=cluster_id,
        problem_statement=f"Problem for {cluster_id}",
        candidates=[
            CandidatePainPoint(
                post_id="p1", subreddit="saas", problem_statement="x", evidence_quote="y",
                intensity=4, wtp_level=2, source_url="https://reddit.com/x",
            )
        ],
        frequency=5,
        avg_intensity=4.0,
        feasibility=4,
        tier=tier,
        people=9,
        solutions=[SolutionAngle(description=description, build_approach="build it", feasibility_note="easy")],
    )


def test_recommend_top_picks_from_llm_synthesis():
    clusters = [_cluster_with_solution("cluster-0", "A dashboard"), _cluster_with_solution("cluster-1", "A Slack bot")]
    client = make_fake_anthropic_client(
        ['{"picks": [{"candidate_id": "candidate-1", "rationale": "less competition", '
         '"competition_note": "none found"}]}']
    )

    def fake_search(query: str) -> list[str]:
        return ["existing competitor X"] if "dashboard" in query else []

    result = recommend_top(client, model="m", search_fn=fake_search, clusters=clusters, top_n=3)

    assert len(result) == 1
    assert result[0].cluster_id == "cluster-1"
    assert result[0].rationale == "less competition"


def test_recommend_top_returns_empty_without_calling_llm_when_no_candidates():
    client = make_fake_anthropic_client([])

    result = recommend_top(client, model="m", search_fn=lambda q: [], clusters=[], top_n=3)

    assert result == []
    assert client.last_kwargs is None


def test_recommend_top_returns_empty_when_llm_fails():
    clusters = [_cluster_with_solution("cluster-0", "A dashboard")]
    client = make_fake_anthropic_client([None, None, None])

    result = recommend_top(client, model="m", search_fn=lambda q: [], clusters=clusters, top_n=3)

    assert result == []


def test_recommend_top_retries_search_then_succeeds():
    clusters = [_cluster_with_solution("cluster-0", "A dashboard")]
    client = make_fake_anthropic_client(
        ['{"picks": [{"candidate_id": "candidate-0", "rationale": "ok", "competition_note": "noted"}]}']
    )
    calls = []

    def flaky_search(query: str) -> list[str]:
        calls.append(query)
        if len(calls) == 1:
            raise RuntimeError("simulated search failure")
        return ["a competitor"]

    result = recommend_top(client, model="m", search_fn=flaky_search, clusters=clusters, top_n=3)

    assert len(calls) == 2
    assert len(result) == 1


def test_recommend_top_logs_and_continues_when_search_exhausts_retries(caplog):
    clusters = [_cluster_with_solution("cluster-0", "A dashboard")]
    client = make_fake_anthropic_client(
        ['{"picks": [{"candidate_id": "candidate-0", "rationale": "ok", "competition_note": "noted"}]}']
    )

    def always_fails(query: str) -> list[str]:
        raise RuntimeError("simulated search failure")

    with caplog.at_level("WARNING"):
        result = recommend_top(client, model="m", search_fn=always_fails, clusters=clusters, top_n=3)

    assert len(result) == 1
    assert "simulated search failure" in caplog.text


def test_recommend_top_skips_malformed_pick_without_crashing(caplog):
    clusters = [
        _cluster_with_solution("cluster-0", "A dashboard"),
        _cluster_with_solution("cluster-1", "A Slack bot"),
    ]
    client = make_fake_anthropic_client(
        ['{"picks": [{"no_candidate_id": true}, '
         '{"candidate_id": "candidate-1", "rationale": "ok", "competition_note": "noted"}]}']
    )

    with caplog.at_level("WARNING"):
        result = recommend_top(client, model="m", search_fn=lambda q: [], clusters=clusters, top_n=3)

    assert len(result) == 1
    assert result[0].cluster_id == "cluster-1"
    assert "malformed recommendation pick" in caplog.text


def test_recommend_top_includes_intensity_in_candidate_summary():
    clusters = [_cluster_with_solution("cluster-0", "A dashboard")]
    client = make_fake_anthropic_client(
        ['{"picks": [{"candidate_id": "candidate-0", "rationale": "ok", "competition_note": "noted"}]}']
    )

    recommend_top(client, model="m", search_fn=lambda q: [], clusters=clusters, top_n=3)

    prompt_content = client.last_kwargs["messages"][0]["content"]
    assert "Intensity: 4.0" in prompt_content


def test_recommend_top_keeps_looking_past_malformed_picks_to_fill_top_n():
    clusters = [
        _cluster_with_solution("cluster-0", "A dashboard"),
        _cluster_with_solution("cluster-1", "A Slack bot"),
        _cluster_with_solution("cluster-2", "A CLI tool"),
    ]
    client = make_fake_anthropic_client(
        ['{"picks": ['
         '{"no_candidate_id": true}, '
         '{"no_candidate_id": true}, '
         '{"candidate_id": "candidate-0", "rationale": "ok", "competition_note": "noted"}, '
         '{"candidate_id": "candidate-1", "rationale": "ok", "competition_note": "noted"}]}']
    )

    result = recommend_top(client, model="m", search_fn=lambda q: [], clusters=clusters, top_n=2)

    assert len(result) == 2
    assert {r.cluster_id for r in result} == {"cluster-0", "cluster-1"}


def _cluster_with_query(cluster_id: str, description: str, search_query: str) -> OpportunityCluster:
    cluster = _cluster_with_solution(cluster_id, description)
    cluster.solutions[0].search_query = search_query
    return cluster


def test_recommend_top_searches_with_the_short_query_not_the_description():
    clusters = [_cluster_with_query("cluster-0", "A long multi-sentence pitch. " * 5, "stripe payout tracker")]
    client = make_fake_anthropic_client(
        ['{"picks": [{"candidate_id": "candidate-0", "rationale": "ok", "competition_note": "noted"}]}']
    )
    queries: list[str] = []

    recommend_top(client, model="m", search_fn=lambda q: queries.append(q) or [], clusters=clusters)

    assert queries == ["stripe payout tracker"]


def test_recommend_top_falls_back_to_truncated_description_without_query():
    clusters = [_cluster_with_solution("cluster-0", "one two three four five six seven eight nine ten")]
    client = make_fake_anthropic_client(['{"picks": []}'])
    queries: list[str] = []

    recommend_top(client, model="m", search_fn=lambda q: queries.append(q) or [], clusters=clusters)

    assert queries == ["one two three four five six seven eight"]


def test_recommend_top_reports_empty_search_as_unknown_not_no_competition():
    clusters = [_cluster_with_query("cluster-0", "A dashboard", "invoice dashboard")]
    client = make_fake_anthropic_client(['{"picks": []}'])

    recommend_top(client, model="m", search_fn=lambda q: [], clusters=clusters)

    prompt_content = client.last_kwargs["messages"][0]["content"]
    assert "No existing competition found" not in prompt_content
    assert "search returned nothing" in prompt_content
    assert "competition unknown" in prompt_content
    assert "unknown" in client.last_kwargs["system"].lower()


def test_recommend_top_only_considers_strong_clusters_when_any_exist():
    clusters = [
        _cluster_with_solution("cluster-0", "Emerging idea", tier=TIER_EMERGING),
        _cluster_with_solution("cluster-1", "Strong idea", tier=TIER_STRONG),
    ]
    client = make_fake_anthropic_client(['{"picks": []}'])

    recommend_top(client, model="m", search_fn=lambda q: [], clusters=clusters)

    content = client.last_kwargs["messages"][0]["content"]
    assert "Strong idea" in content and "Emerging idea" not in content


def test_recommend_top_falls_back_to_emerging_and_labels_it():
    clusters = [
        _cluster_with_solution("cluster-0", "Emerging idea", tier=TIER_EMERGING),
        _cluster_with_solution("cluster-1", "Lead idea", tier=TIER_LEAD),
    ]
    client = make_fake_anthropic_client(
        ['{"picks": [{"candidate_id": "candidate-0", "rationale": "ok", "competition_note": "n"}]}']
    )

    result = recommend_top(client, model="m", search_fn=lambda q: [], clusters=clusters)

    assert [r.tier for r in result] == [TIER_EMERGING]
    assert "Lead idea" not in client.last_kwargs["messages"][0]["content"]


def test_recommend_top_never_calls_llm_with_only_leads():
    client = make_fake_anthropic_client([])

    result = recommend_top(
        client, model="m", search_fn=lambda q: [],
        clusters=[_cluster_with_solution("cluster-0", "Lead idea", tier=TIER_LEAD)],
    )

    assert result == []
    assert client.last_kwargs is None


def test_recommend_top_allows_fewer_picks_and_prefers_gaps_in_real_markets():
    client = make_fake_anthropic_client(['{"picks": []}'])

    recommend_top(client, model="m", search_fn=lambda q: [],
                  clusters=[_cluster_with_solution("cluster-0", "Idea")])

    system = client.last_kwargs["system"].lower()
    assert "fewer than 3, or none" in system
    assert "clear gap" in system
    assert "people: 9" in client.last_kwargs["messages"][0]["content"].lower()


def test_recommend_top_counts_empty_competition_searches():
    client = make_fake_anthropic_client(['{"picks": []}'])
    stats = RunStats()

    recommend_top(client, model="m", search_fn=lambda q: [],
                  clusters=[_cluster_with_solution("cluster-0", "Idea")], stats=stats)

    assert stats.empty_competition_searches == 1


def test_recommend_top_keeps_one_pick_per_problem():
    cluster = _cluster_with_solution("cluster-0", "Idea A")
    cluster.solutions.append(SolutionAngle(description="Idea B", build_approach="b", feasibility_note="f"))
    other = _cluster_with_solution("cluster-1", "Idea C")
    client = make_fake_anthropic_client([
        '{"picks": ['
        '{"candidate_id": "candidate-0", "rationale": "r", "competition_note": "n"}, '
        '{"candidate_id": "candidate-1", "rationale": "r", "competition_note": "n"}, '
        '{"candidate_id": "candidate-2", "rationale": "r", "competition_note": "n"}]}'
    ])

    result = recommend_top(client, model="m", search_fn=lambda q: [], clusters=[cluster, other])

    assert [r.solution.description for r in result] == ["Idea A", "Idea C"]
    assert "different problems" in client.last_kwargs["system"]


def test_recommend_top_survives_wrong_shaped_answer_and_flags_failure():
    stats = RunStats()
    client = make_fake_anthropic_client(['{"picks": null}'])

    result = recommend_top(client, model="m", search_fn=lambda q: ["x"],
                           clusters=[_cluster_with_solution("cluster-0", "Idea")], stats=stats)

    assert result == []
    assert stats.recommendation_failed is True
    assert stats.llm_failures == 1


def test_recommend_top_flags_failure_when_llm_call_fails():
    stats = RunStats()
    client = make_fake_anthropic_client([None, None, None])

    recommend_top(client, model="m", search_fn=lambda q: ["x"],
                  clusters=[_cluster_with_solution("cluster-0", "Idea")], stats=stats)

    assert stats.recommendation_failed is True
