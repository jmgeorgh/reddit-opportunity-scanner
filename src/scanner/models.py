from __future__ import annotations

from pydantic import BaseModel, Field


class RedditComment(BaseModel):
    author: str
    body: str


class RedditPost(BaseModel):
    id: str
    subreddit: str
    title: str
    body: str
    url: str
    score: int
    num_comments: int
    author: str = ""
    created_utc: int = 0
    comments: list[RedditComment] = Field(default_factory=list)


AUTHOR_ROLES = ("sufferer", "advice_seeker", "builder_promoter", "other")
# Roles whose posts count as evidence that someone actually has the problem.
EVIDENCE_ROLES = ("sufferer", "advice_seeker")


class CandidatePainPoint(BaseModel):
    post_id: str
    subreddit: str
    problem_statement: str
    evidence_quote: str
    intensity: int
    source_url: str
    author: str = ""
    created_utc: int = 0
    canonical_problem: str = ""
    author_role: str = "sufferer"
    # 0 none, 1 pays for a workaround today, 2 names a budget or price, 3 asks to buy/hire now.
    wtp_level: int = 0
    wtp_quote: str = ""
    corroborating_authors: list[str] = Field(default_factory=list)
    tools_mentioned: list[str] = Field(default_factory=list)
    # False for title-only posts; clusters prefer labels from posts with a body.
    has_body: bool = True


class SolutionAngle(BaseModel):
    description: str
    build_approach: str
    feasibility_note: str
    search_query: str = ""


TIER_STRONG = "strong"
TIER_EMERGING = "emerging"
TIER_LEAD = "lead"
TIER_ORDER = {TIER_STRONG: 0, TIER_EMERGING: 1, TIER_LEAD: 2}


class OpportunityCluster(BaseModel):
    cluster_id: str
    problem_statement: str
    candidates: list[CandidatePainPoint]
    frequency: int
    avg_intensity: float
    people: int = 0
    subreddits: list[str] = Field(default_factory=list)
    weeks: int = 0
    money_signals: int = 0
    first_utc: int = 0
    last_utc: int = 0
    tier: str = TIER_LEAD
    feasibility: int = 0
    composite_score: float = 0.0
    solutions: list[SolutionAngle] = Field(default_factory=list)


class Recommendation(BaseModel):
    cluster_id: str
    solution: SolutionAngle
    rationale: str
    competition_note: str
    tier: str = TIER_STRONG


class SubredditCoverage(BaseModel):
    posts_in_window: int = 0
    new_posts: int = 0
    error: str = ""


class RunStats(BaseModel):
    """Everything the report needs to say how big and how healthy the sample was."""

    window_days: int = 0
    since_utc: int = 0
    # 0 means the window runs up to the time of the run.
    until_utc: int = 0
    subreddits: dict[str, SubredditCoverage] = Field(default_factory=dict)
    posts_triaged_now: int = 0
    triage_batches_failed: int = 0
    untriaged_remaining: int = 0
    problem_posts: int = 0
    comment_fetches_failed: int = 0
    extracted_now: int = 0
    extraction_failures: int = 0
    extraction_backlog: int = 0
    waiting_to_settle: int = 0
    recommendation_failed: bool = False
    pain_points: int = 0
    filtered_out: dict[str, int] = Field(default_factory=dict)
    clusters_by_tier: dict[str, int] = Field(default_factory=dict)
    llm_failures: int = 0
    empty_competition_searches: int = 0

    @property
    def posts_in_window(self) -> int:
        return sum(c.posts_in_window for c in self.subreddits.values())
