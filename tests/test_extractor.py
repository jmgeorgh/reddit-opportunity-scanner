from scanner.extractor import extract_pain_points
from scanner.models import RedditPost
from tests.fakes import make_fake_anthropic_client


def _post(post_id: str) -> RedditPost:
    return RedditPost(
        id=post_id,
        subreddit="saas",
        title="title",
        body="body",
        url=f"https://reddit.com/{post_id}",
        score=1,
        num_comments=0,
        comments=[],
    )


def test_extract_pain_points_maps_positive_result():
    client = make_fake_anthropic_client(
        ['{"is_pain_point": true, "problem_statement": "X is broken", '
         '"evidence_quote": "so annoying", "intensity": 4, "willingness_to_pay": true}']
    )

    result = extract_pain_points(client, model="m", posts=[_post("p1")])

    assert len(result) == 1
    assert result[0].problem_statement == "X is broken"
    assert result[0].source_url == "https://reddit.com/p1"


def test_extract_pain_points_skips_non_pain_points():
    client = make_fake_anthropic_client(['{"is_pain_point": false}'])

    result = extract_pain_points(client, model="m", posts=[_post("p1")])

    assert result == []


def test_extract_pain_points_skips_failed_calls_without_crashing():
    client = make_fake_anthropic_client([None, None, None, '{"is_pain_point": false}'])

    result = extract_pain_points(client, model="m", posts=[_post("p1"), _post("p2")])

    assert result == []


def test_extract_pain_points_skips_malformed_response_without_crashing(caplog):
    client = make_fake_anthropic_client(
        ['{"is_pain_point": true}', '{"is_pain_point": true, "problem_statement": "X is broken", '
         '"evidence_quote": "so annoying", "intensity": 4, "willingness_to_pay": true}']
    )

    with caplog.at_level("WARNING"):
        result = extract_pain_points(client, model="m", posts=[_post("p1"), _post("p2")])

    assert len(result) == 1
    assert result[0].post_id == "p2"
    assert "malformed data for post p1" in caplog.text
