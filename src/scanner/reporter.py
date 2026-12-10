from __future__ import annotations

import datetime as dt
from pathlib import Path

from scanner.models import (
    TIER_EMERGING,
    TIER_LEAD,
    TIER_STRONG,
    OpportunityCluster,
    Recommendation,
    RunStats,
)
from scanner.scorer import EvidenceThresholds

MAX_QUOTES = 3
MAX_LEADS = 30


def _window_line(stats: RunStats) -> str:
    if stats.until_utc:
        return (
            f"- Window: {_date(stats.since_utc)} to {_date(stats.until_utc)} "
            f"({stats.window_days} days)"
        )
    return f"- Window: last {stats.window_days} days (since {_date(stats.since_utc)})"


def _date(timestamp: int) -> str:
    return dt.datetime.fromtimestamp(timestamp, dt.UTC).strftime("%Y-%m-%d") if timestamp else "?"


def _date_range(cluster: OpportunityCluster) -> str:
    first, last = _date(cluster.first_utc), _date(cluster.last_utc)
    return first if first == last else f"{first} to {last}"


def _count(n: int, singular: str, plural: str | None = None) -> str:
    return f"{n} {singular if n == 1 else (plural or singular + 's')}"


def _evidence_line(cluster: OpportunityCluster) -> str:
    subs = ", ".join(f"r/{s}" for s in sorted(cluster.subreddits))
    return (
        f"{_count(cluster.people, 'person', 'people')} · {_count(cluster.frequency, 'post')} · "
        f"{subs} · {_count(cluster.weeks, 'week')} ({_date_range(cluster)}) · "
        f"{_count(cluster.money_signals, 'money signal')} · "
        f"intensity {cluster.avg_intensity:.1f} · feasibility {cluster.feasibility or 'n/a'}"
    )


def _evidence_details(cluster: OpportunityCluster, indent: str = "") -> list[str]:
    lines: list[str] = []
    for c in cluster.candidates[:MAX_QUOTES]:
        lines.append(
            f'{indent}- "{c.evidence_quote}" ([r/{c.subreddit}, {_date(c.created_utc)}]({c.source_url}))'
        )
    for c in [c for c in cluster.candidates if c.wtp_level >= 1 and c.wtp_quote][:MAX_QUOTES]:
        lines.append(f'{indent}- Money signal (level {c.wtp_level}): "{c.wtp_quote}" ([source]({c.source_url}))')
    tools = sorted({t for c in cluster.candidates for t in c.tools_mentioned})
    if tools:
        lines.append(f"{indent}- Tools people already use or suggest: {', '.join(tools)}")
    return lines


def _coverage(stats: RunStats, thresholds: EvidenceThresholds) -> list[str]:
    tiers = stats.clusters_by_tier
    filtered = ", ".join(f"{reason}: {n}" for reason, n in sorted(stats.filtered_out.items()))
    lines = [
        "## Coverage",
        "",
        _window_line(stats),
        f"- Posts scanned: {stats.posts_in_window:,} posts across {len(stats.subreddits)} subreddits "
        f"({sum(c.new_posts for c in stats.subreddits.values()):,} new this run)",
        f"- Problem posts after triage: {stats.problem_posts:,} · pain points kept: {stats.pain_points:,}"
        + (f" (dropped: {filtered})" if filtered else ""),
        f"- Clusters: {tiers.get(TIER_STRONG, 0)} strong · {tiers.get(TIER_EMERGING, 0)} emerging · "
        f"{tiers.get(TIER_LEAD, 0)} leads",
        f"- Tiers: Strong = ≥{thresholds.strong_people} people, ≥{thresholds.strong_subreddits} "
        f"subreddits, ≥{thresholds.strong_weeks} weeks, ≥{thresholds.strong_money_signals} money "
        f"signal. Emerging = ≥{thresholds.emerging_people} people across ≥{thresholds.emerging_posts} posts. People = distinct posters plus "
        "commenters who said they have the same problem.",
    ]

    issues: list[str] = []
    for sub, cov in sorted(stats.subreddits.items()):
        if cov.error:
            issues.append(f"r/{sub}: sweep incomplete ({cov.error}); the rest is fetched next run")
        elif cov.posts_in_window == 0:
            issues.append(f"r/{sub}: no posts in the window (check the subreddit name)")
    if stats.triage_batches_failed:
        issues.append(f"{stats.triage_batches_failed} triage batches failed; those posts are retried next run")
    if stats.untriaged_remaining:
        issues.append(f"{stats.untriaged_remaining:,} posts not yet triaged")
    if stats.extraction_backlog:
        issues.append(
            f"{stats.extraction_backlog:,} problem posts still waiting for extraction "
            "(per-run cap); run again to include them"
        )
    if stats.waiting_to_settle:
        issues.append(
            f"{stats.waiting_to_settle:,} problem posts are under 2 days old; they are read "
            "once their comment threads settle"
        )
    if stats.comment_fetches_failed:
        issues.append(f"{stats.comment_fetches_failed} comment threads could not be fetched")
    if stats.extraction_failures:
        issues.append(f"{stats.extraction_failures} extractions failed")
    if stats.recommendation_failed:
        issues.append("the recommendation step failed; run again to retry it")
    if stats.llm_failures:
        issues.append(f"{stats.llm_failures} LLM calls failed in total")
    if stats.empty_competition_searches:
        issues.append(
            f"{stats.empty_competition_searches} competition searches returned nothing "
            "(competition unknown, not absent)"
        )
    if issues:
        lines += ["", "**Gaps in this run:**"] + [f"- {issue}" for issue in issues]

    lines += ["", "| Subreddit | Posts in window | New this run | Status |", "|---|---:|---:|---|"]
    for sub, cov in sorted(stats.subreddits.items()):
        status = "incomplete" if cov.error else ("no posts" if cov.posts_in_window == 0 else "ok")
        lines.append(f"| r/{sub} | {cov.posts_in_window:,} | {cov.new_posts:,} | {status} |")
    return lines + [""]


def _cluster_section(cluster: OpportunityCluster) -> list[str]:
    lines = [f"### {cluster.problem_statement}", f"- {_evidence_line(cluster)}"]
    for s in cluster.solutions:
        lines.append(f"- Idea: **{s.description}** ({s.feasibility_note})")
    return lines + _evidence_details(cluster) + [""]


def render_report(
    clusters: list[OpportunityCluster],
    recommendations: list[Recommendation],
    stats: RunStats,
    thresholds: EvidenceThresholds,
    generated_at: dt.datetime | None = None,
) -> str:
    generated = (generated_at or dt.datetime.now(dt.UTC)).strftime("%Y-%m-%d")
    lines = [
        f"# Reddit Opportunity Scan — {generated}",
        "",
        "> Reddit evidence is a starting hypothesis, not validation. Before building anything, "
        "talk to 5–10 businesses that have the problem.",
        "",
    ]
    lines += _coverage(stats, thresholds)

    by_id = {c.cluster_id: c for c in clusters}
    lines += ["## Recommendations", ""]
    if not recommendations and stats.recommendation_failed:
        lines.append(
            "_The recommendation step failed this run (see Gaps), so there are no picks; "
            "the patterns below are still valid. Run again to retry._"
        )
    elif not recommendations:
        lines.append(
            "_No problem met the evidence bar for a recommendation this run. Widen the window "
            "(--days), add subreddits, or run again to clear the backlog; see Emerging patterns "
            "below._"
        )
    elif all(r.tier == TIER_EMERGING for r in recommendations):
        lines.append(
            "_No problem reached Strong, so these come from Emerging patterns: treat them as "
            "leads to validate, not conclusions._"
        )
    lines.append("")
    for i, rec in enumerate(recommendations, start=1):
        cluster = by_id.get(rec.cluster_id)
        lines.append(f"### {i}. {rec.solution.description}")
        if cluster:
            lines.append(f"- **Problem:** {cluster.problem_statement}")
            lines.append(f"- **Evidence ({rec.tier}):** {_evidence_line(cluster)}")
        lines.append(f"- **Why:** {rec.rationale}")
        lines.append(f"- **Competition:** {rec.competition_note}")
        lines.append(f"- **Build approach:** {rec.solution.build_approach}")
        if cluster:
            lines += _evidence_details(cluster)
        lines.append("")

    sections = [
        (TIER_STRONG, "## Strong patterns"),
        (TIER_EMERGING, "## Emerging patterns (needs validation)"),
    ]
    for tier, heading in sections:
        tier_clusters = [c for c in clusters if c.tier == tier]
        if tier_clusters:
            lines += [heading, ""]
            for cluster in tier_clusters:
                lines += _cluster_section(cluster)

    leads = [c for c in clusters if c.tier == TIER_LEAD]
    if leads:
        lines += ["## Leads (not enough evidence yet)", ""]
        for cluster in leads[:MAX_LEADS]:
            first = cluster.candidates[0]
            lines.append(
                f"- {cluster.problem_statement} ([r/{first.subreddit}, {_date(first.created_utc)}]"
                f"({first.source_url}))"
            )
        if len(leads) > MAX_LEADS:
            lines.append(f"- …and {len(leads) - MAX_LEADS} more")
    return "\n".join(lines) + "\n"


def write_report(report_text: str, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(report_text, encoding="utf-8")
