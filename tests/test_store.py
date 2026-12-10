from scanner.store import Store


def _raw(id: str, created_utc: int, **extra) -> dict:
    return {
        "id": id,
        "subreddit": extra.get("subreddit", "saas"),
        "author": extra.get("author", "alice"),
        "title": extra.get("title", f"title {id}"),
        "selftext": extra.get("selftext", "body"),
        "score": extra.get("score", 1),
        "num_comments": extra.get("num_comments", 0),
        "created_utc": created_utc,
    }


def test_upsert_posts_counts_new_and_updates_existing(tmp_path):
    store = Store(tmp_path / "s.db")

    assert store.upsert_posts("saas", [_raw("a", 100), _raw("b", 200)]) == 2
    assert store.upsert_posts("saas", [_raw("a", 100, score=50)]) == 0

    posts = store.posts_in_window(["saas"], since_utc=0)
    assert {p.id for p in posts} == {"a", "b"}
    assert next(p for p in posts if p.id == "a").score == 50


def test_posts_in_window_filters_by_subreddit_and_time(tmp_path):
    store = Store(tmp_path / "s.db")
    store.upsert_posts("saas", [_raw("old", 50), _raw("new", 150)])
    store.upsert_posts("hvac", [_raw("other", 150, subreddit="hvac")])

    posts = store.posts_in_window(["saas"], since_utc=100)

    assert [p.id for p in posts] == ["new"]
    assert posts[0].url == "https://www.reddit.com/r/saas/comments/new/"


def test_subreddit_matching_is_case_insensitive(tmp_path):
    store = Store(tmp_path / "s.db")
    store.upsert_posts("SaaS", [_raw("a", 100)])

    assert [p.id for p in store.posts_in_window(["saas"], since_utc=0)] == ["a"]


def test_removed_bodies_are_blanked(tmp_path):
    store = Store(tmp_path / "s.db")
    store.upsert_posts("saas", [_raw("a", 100, selftext="[removed]")])

    assert store.posts_in_window(["saas"], since_utc=0)[0].body == ""


def test_coverage_round_trip(tmp_path):
    store = Store(tmp_path / "s.db")
    assert store.coverage("saas") is None

    store.set_coverage("saas", 100, 900)

    assert store.coverage("SAAS") == (100, 900)


def test_triage_tracks_untriaged_and_problem_posts(tmp_path):
    store = Store(tmp_path / "s.db")
    store.upsert_posts("saas", [_raw("a", 100), _raw("b", 200), _raw("c", 300)])

    store.save_triage({"a": True, "b": False}, model="m")

    assert [p.id for p in store.untriaged(["saas"], since_utc=0)] == ["c"]
    assert [p.id for p in store.problem_posts(["saas"], since_utc=0)] == ["a"]


def test_comments_cache_and_staleness(tmp_path):
    store = Store(tmp_path / "s.db")
    store.upsert_posts("saas", [_raw("a", 1_000)])

    assert store.comments_fresh("a") is False
    store.save_comments("a", [{"author": "bob", "body": "same here"}], fetched_at=1_000 + 3600)
    assert store.comments_fresh("a") is False  # fetched while the post was under 2 days old
    store.save_comments("a", [{"author": "bob", "body": "same here"}], fetched_at=1_000 + 3 * 86400)
    assert store.comments_fresh("a") is True

    post = store.posts_in_window(["saas"], since_utc=0)[0]
    assert post.comments[0].author == "bob"


def test_extraction_cache_invalidated_by_newer_comments(tmp_path):
    store = Store(tmp_path / "s.db")
    store.upsert_posts("saas", [_raw("a", 1_000)])
    store.save_comments("a", [], fetched_at=5_000)

    store.save_extraction("a", {"is_pain_point": False}, model="m", extracted_at=6_000)
    assert store.extraction("a") == {"is_pain_point": False}

    store.save_comments("a", [], fetched_at=7_000)
    assert store.extraction("a") is None


def test_old_version_positives_are_retriaged_but_old_negatives_are_not(tmp_path):
    store = Store(tmp_path / "s.db")
    store.upsert_posts("saas", [_raw("pos", 100), _raw("neg", 200)])
    store.save_triage({"pos": True, "neg": False}, model="m", version="v1")

    assert [p.id for p in store.untriaged(["saas"], 0, version="v2")] == ["pos"]
    assert store.problem_posts(["saas"], 0, version="v2") == []  # unconfirmed until re-triaged

    store.save_triage({"pos": True}, model="m", version="v2")
    assert store.untriaged(["saas"], 0, version="v2") == []
    assert [p.id for p in store.problem_posts(["saas"], 0, version="v2")] == ["pos"]


def test_existing_database_without_version_column_is_migrated(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE triage (post_id TEXT PRIMARY KEY, is_problem INTEGER NOT NULL, "
               "model TEXT NOT NULL, triaged_at INTEGER NOT NULL)")
    db.execute("INSERT INTO triage VALUES ('pos', 1, 'm', 0)")
    db.commit()
    db.close()

    store = Store(path)
    store.upsert_posts("saas", [_raw("pos", 100)])

    assert [p.id for p in store.untriaged(["saas"], 0, version="v2")] == ["pos"]


def test_until_bounds_every_window_query(tmp_path):
    store = Store(tmp_path / "s.db")
    store.upsert_posts("saas", [_raw("a", 100), _raw("b", 200), _raw("c", 300)])
    store.save_triage({"a": True, "b": True}, model="m", version="v2")

    assert [p.id for p in store.posts_in_window(["saas"], 0, until_utc=200)] == ["b", "a"]
    assert store.count_in_window("saas", 150, until_utc=250) == 1
    assert [p.id for p in store.problem_posts(["saas"], 0, "v2", until_utc=150)] == ["a"]
    assert [p.id for p in store.untriaged(["saas"], 0, "v2", until_utc=250)] == []
    assert [p.id for p in store.untriaged(["saas"], 0, "v2")] == ["c"]
