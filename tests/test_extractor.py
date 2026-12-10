import json

from scanner.extractor import extract_pain_points
from scanner.models import RunStats
from scanner.store import Store
from tests.fakes import make_fake_anthropic_client


def _seed(store: Store, ids: list[str], num_comments: int = 2) -> None:
    store.upsert_posts(
        "saas",
        [
            {"id": i, "author": f"op_{i}", "title": "title", "selftext": "body", "score": 1,
             "num_comments": num_comments, "created_utc": 100}
            for i in ids
        ],
    )
    for i in ids:
        store.save_comments(
            i,
            [{"author": "bob", "body": "same here, drives me nuts"},
             {"author": "carol", "body": "try ToolX"},
             {"author": f"op_{i}", "body": "thanks"}],
            fetched_at=200,
        )


def _result(**overrides) -> str:
    base = {
        "is_pain_point": True,
        "problem_statement": "Owner can't see when Stripe payouts land",
        "canonical_problem": "small business owner: tracking payout arrival",
        "author_role": "sufferer",
        "is_small_business": True,
        "software_addressable": True,
        "intensity": 4,
        "wtp_level": 2,
        "wtp_quote": "I'd pay $20 a month",
        "evidence_quote": "so annoying",
        "corroborating_comment_ids": [0, 2, 99],
        "tools_mentioned": ["ToolX"],
    }
    base.update(overrides)
    return json.dumps(base)


def _run(store, client, stats=None, **kwargs):
    stats = stats or RunStats()
    posts = store.problem_posts(["saas"], 0)
    return extract_pain_points(client, "m", store, posts, stats, workers=1, **kwargs), stats


def _triaged(store, ids):
    store.save_triage({i: True for i in ids}, model="m")


def test_extract_maps_rich_fields_and_corroborating_authors(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["p1"])
    _triaged(store, ["p1"])
    client = make_fake_anthropic_client([_result()])

    candidates, stats = _run(store, client)

    assert len(candidates) == 1
    c = candidates[0]
    assert c.author == "op_p1"
    assert c.canonical_problem == "small business owner: tracking payout arrival"
    assert c.wtp_level == 2 and c.wtp_quote == "I'd pay $20 a month"
    assert c.corroborating_authors == ["bob"]  # the OP replying and bad ids don't count
    assert c.tools_mentioned == ["ToolX"]
    assert c.source_url == "https://www.reddit.com/r/saas/comments/p1/"
    assert "[c0] u/bob: same here" in client.last_kwargs["messages"][0]["content"]
    assert stats.extracted_now == 1 and stats.pain_points == 1


def test_extract_filters_promoters_and_off_target_posts(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["a", "b", "c", "d"])
    _triaged(store, ["a", "b", "c", "d"])
    client = make_fake_anthropic_client([
        _result(author_role="builder_promoter"),
        _result(is_small_business=False),
        _result(software_addressable=False),
        _result(is_pain_point=False),
    ])

    candidates, stats = _run(store, client)

    assert candidates == []
    assert stats.filtered_out == {
        "builder or promoter": 1,
        "not a business problem": 1,
        "not software-addressable": 1,
        "not a pain point": 1,
    }


def test_extract_uses_cache_and_respects_new_extraction_cap(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["a", "b", "c"])
    _triaged(store, ["a", "b", "c"])
    store.save_extraction("a", json.loads(_result()), model="m", extracted_at=300)
    client = make_fake_anthropic_client([_result()])

    candidates, stats = _run(store, client, max_new=1)

    assert client.calls == 1
    assert len(candidates) == 2
    assert stats.extracted_now == 1
    assert stats.extraction_backlog == 1


def test_extract_clamps_out_of_range_values(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["a"])
    _triaged(store, ["a"])
    client = make_fake_anthropic_client([_result(intensity=9, wtp_level=-1, author_role="weird")])

    candidates, stats = _run(store, client)

    assert candidates == []  # unknown role becomes "other", which is filtered
    assert stats.filtered_out == {"other role": 1}


def test_extract_counts_failures_and_leaves_them_for_next_run(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["a"])
    _triaged(store, ["a"])
    client = make_fake_anthropic_client([None, None, None])

    candidates, stats = _run(store, client)

    assert candidates == []
    assert stats.extraction_failures == 1
    assert store.extraction("a") is None


def test_extract_defers_threads_younger_than_two_days(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["old"])
    store.upsert_posts("saas", [{"id": "young", "author": "x", "title": "t", "selftext": "b",
                                 "score": 1, "num_comments": 2, "created_utc": 100 + 3 * 86400}])
    _triaged(store, ["old", "young"])
    client = make_fake_anthropic_client([_result()])
    stats = RunStats()

    candidates = extract_pain_points(client, "m", store, store.problem_posts(["saas"], 0), stats,
                                     workers=1, now_utc=100 + 3 * 86400 + 3600)

    assert [c.post_id for c in candidates] == ["old"]
    assert stats.waiting_to_settle == 1


def test_extraction_is_stamped_with_the_run_clock(tmp_path):
    store = Store(tmp_path / "s.db")
    _seed(store, ["a"])
    _triaged(store, ["a"])
    client = make_fake_anthropic_client([_result()])

    extract_pain_points(client, "m", store, store.problem_posts(["saas"], 0), RunStats(),
                        workers=1, now_utc=5_000_000)

    assert store.extraction("a") is not None
    store.save_comments("a", [], fetched_at=5_000_001)  # next run's refetch
    assert store.extraction("a") is None
