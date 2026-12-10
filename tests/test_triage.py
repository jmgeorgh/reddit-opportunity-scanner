import json

from scanner.models import RunStats
from scanner.store import Store
from scanner.triage import triage_posts
from tests.fakes import make_fake_anthropic_client


def _seed(store: Store, ids: list[str]) -> None:
    store.upsert_posts(
        "saas",
        [
            {"id": i, "author": "a", "title": f"t {i}", "selftext": "b" * 1000, "score": 1,
             "num_comments": 0, "created_utc": 100}
            for i in ids
        ],
    )


def test_triage_saves_verdicts_for_every_post_in_batch(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["a", "b", "c"])
    client = make_fake_anthropic_client([json.dumps({"problem_ids": [0, 2]})])
    stats = RunStats()

    triage_posts(client, "m", store, store.untriaged(["saas"], 0), stats, batch_size=10, workers=1)

    assert {p.id for p in store.problem_posts(["saas"], 0)} == {"a", "c"}
    assert store.untriaged(["saas"], 0) == []
    assert stats.posts_triaged_now == 3
    assert client.last_kwargs["output_config"] == {"effort": "low"}


def test_triage_sends_truncated_bodies_in_batches(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["a", "b", "c"])
    client = make_fake_anthropic_client([json.dumps({"problem_ids": []})] * 2)
    stats = RunStats()

    triage_posts(client, "m", store, store.untriaged(["saas"], 0), stats, batch_size=2, workers=1)

    assert client.calls == 2
    assert "b" * 400 in client.last_kwargs["messages"][0]["content"]
    assert "b" * 401 not in client.last_kwargs["messages"][0]["content"]


def test_failed_batch_stays_untriaged_for_next_run(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["a", "b"])
    client = make_fake_anthropic_client([None, None, None])
    stats = RunStats()

    triage_posts(client, "m", store, store.untriaged(["saas"], 0), stats, batch_size=10, workers=1)

    assert len(store.untriaged(["saas"], 0)) == 2
    assert stats.triage_batches_failed == 1
    assert stats.llm_failures == 1


def test_malformed_triage_response_fails_the_batch_instead_of_saving_negatives(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["a", "b"])
    client = make_fake_anthropic_client(['{"ids": ["a"]}'] * 3)
    stats = RunStats()

    triage_posts(client, "m", store, store.untriaged(["saas"], 0), stats, batch_size=10, workers=1)

    assert len(store.untriaged(["saas"], 0)) == 2
    assert stats.triage_batches_failed == 1


def test_triage_accepts_numbered_answers_and_rejects_out_of_range_ones(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["a", "b"])
    client = make_fake_anthropic_client([json.dumps({"problem_ids": ["0", "#1"]})])
    stats = RunStats()

    triage_posts(client, "m", store, store.untriaged(["saas"], 0), stats, batch_size=10, workers=1)

    assert {p.id for p in store.problem_posts(["saas"], 0)} == {"a", "b"}

    store2 = Store(tmp_path / "s2.db")
    _seed(store2, ["a", "b"])
    client = make_fake_anthropic_client([json.dumps({"problem_ids": [7]})])
    triage_posts(client, "m", store2, store2.untriaged(["saas"], 0), stats, batch_size=10, workers=1)
    assert len(store2.untriaged(["saas"], 0)) == 2  # unknown ids: the model lost track, retry later


def test_triage_records_prompt_version(tmp_path):
    from scanner.triage import TRIAGE_PROMPT_VERSION

    store = Store(tmp_path / "s.db")
    _seed(store, ["a"])
    client = make_fake_anthropic_client([json.dumps({"problem_ids": [0]})])

    triage_posts(client, "m", store, store.untriaged(["saas"], 0, version=TRIAGE_PROMPT_VERSION),
                 RunStats(), workers=1)

    assert [p.id for p in store.problem_posts(["saas"], 0, version=TRIAGE_PROMPT_VERSION)] == ["a"]
    assert store.untriaged(["saas"], 0, version="some-later-version") == [
        p for p in store.posts_in_window(["saas"], 0)
    ]


def test_triage_shows_numbers_not_reddit_ids(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["1yb6mtq"])
    client = make_fake_anthropic_client([json.dumps({"problem_ids": []})])

    triage_posts(client, "m", store, store.untriaged(["saas"], 0), RunStats(), workers=1)

    content = client.last_kwargs["messages"][0]["content"]
    assert content.startswith("[0] r/saas | ")
    assert "id: 1yb6mtq" not in content
