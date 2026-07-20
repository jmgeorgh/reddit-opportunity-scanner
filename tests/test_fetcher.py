from scanner.fetcher import fetch_posts


class _FakeComment:
    def __init__(self, body: str) -> None:
        self.body = body


class _FakeCommentForest:
    def __init__(self, bodies: list[str]) -> None:
        self._bodies = bodies

    def replace_more(self, limit: int = 0) -> None:
        pass

    def list(self) -> list[_FakeComment]:
        return [_FakeComment(body) for body in self._bodies]


class _FakeSubmission:
    def __init__(self, id, title, selftext, permalink, score, num_comments, comment_bodies):
        self.id = id
        self.title = title
        self.selftext = selftext
        self.permalink = permalink
        self.score = score
        self.num_comments = num_comments
        self.comments = _FakeCommentForest(comment_bodies)


class _FakeSubreddit:
    def __init__(self, submissions: list[_FakeSubmission]) -> None:
        self._submissions = submissions

    def search(self, term: str, limit: int | None = None) -> list[_FakeSubmission]:
        return self._submissions


class _FakeRedditClient:
    def __init__(self, submissions: list[_FakeSubmission]) -> None:
        self._submissions = submissions

    def subreddit(self, name: str) -> _FakeSubreddit:
        return _FakeSubreddit(self._submissions)


def test_fetch_posts_maps_submission_fields():
    submission = _FakeSubmission(
        id="abc123",
        title="I wish there was a tool for X",
        selftext="Body text here",
        permalink="/r/saas/comments/abc123/title/",
        score=42,
        num_comments=2,
        comment_bodies=["Me too!", "Have you tried Y?"],
    )
    fake_client = _FakeRedditClient([submission])

    posts = fetch_posts(fake_client, subreddits=["saas"], search_terms=["wish there was"], limit=10)

    assert len(posts) == 1
    assert posts[0].id == "abc123"
    assert posts[0].subreddit == "saas"
    assert posts[0].url == "https://reddit.com/r/saas/comments/abc123/title/"
    assert posts[0].comments == ["Me too!", "Have you tried Y?"]


def test_fetch_posts_dedupes_across_search_terms():
    submission = _FakeSubmission(
        id="abc123", title="t", selftext="b", permalink="/p/", score=1, num_comments=0, comment_bodies=[]
    )
    fake_client = _FakeRedditClient([submission])

    posts = fetch_posts(fake_client, subreddits=["saas"], search_terms=["term one", "term two"], limit=10)

    assert len(posts) == 1


class _FakeSubredditThatFailsPartway:
    def search(self, term: str, limit: int | None = None):
        yield _FakeSubmission(
            id="ok1", title="t", selftext="b", permalink="/p/", score=1, num_comments=0, comment_bodies=[]
        )
        raise RuntimeError("simulated rate limit")


class _FakeRedditClientPartialFailure:
    def subreddit(self, name: str) -> _FakeSubredditThatFailsPartway:
        return _FakeSubredditThatFailsPartway()


def test_fetch_posts_logs_and_continues_on_search_failure(caplog):
    fake_client = _FakeRedditClientPartialFailure()

    with caplog.at_level("WARNING"):
        posts = fetch_posts(fake_client, subreddits=["saas"], search_terms=["term"], limit=10)

    assert len(posts) == 1
    assert posts[0].id == "ok1"
    assert "simulated rate limit" in caplog.text
