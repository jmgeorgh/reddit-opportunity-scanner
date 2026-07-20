from scanner.models import CandidatePainPoint, OpportunityCluster, SolutionAngle
from scanner.recommender import recommend_top
from tests.fakes import make_fake_anthropic_client


def _cluster_with_solution(cluster_id: str, description: str) -> OpportunityCluster:
    return OpportunityCluster(
        cluster_id=cluster_id,
        problem_statement=f"Problem for {cluster_id}",
        candidates=[
            CandidatePainPoint(
                post_id="p1", subreddit="saas", problem_statement="x", evidence_quote="y",
                intensity=4, willingness_to_pay=True, source_url="https://reddit.com/x",
            )
        ],
        frequency=5,
        avg_intensity=4.0,
        feasibility=4,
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
