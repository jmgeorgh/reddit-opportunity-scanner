from __future__ import annotations

from pydantic import BaseModel, Field


class RedditPost(BaseModel):
    id: str
    subreddit: str
    title: str
    body: str
    url: str
    score: int
    num_comments: int
    comments: list[str] = Field(default_factory=list)


class CandidatePainPoint(BaseModel):
    post_id: str
    subreddit: str
    problem_statement: str
    evidence_quote: str
    intensity: int
    willingness_to_pay: bool
    source_url: str


class SolutionAngle(BaseModel):
    description: str
    build_approach: str
    feasibility_note: str


class OpportunityCluster(BaseModel):
    cluster_id: str
    problem_statement: str
    candidates: list[CandidatePainPoint]
    frequency: int
    avg_intensity: float
    feasibility: int = 0
    composite_score: float = 0.0
    solutions: list[SolutionAngle] = Field(default_factory=list)


class Recommendation(BaseModel):
    cluster_id: str
    solution: SolutionAngle
    rationale: str
    competition_note: str
