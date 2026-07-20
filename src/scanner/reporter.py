from __future__ import annotations

from scanner.models import OpportunityCluster, Recommendation


def render_report(clusters: list[OpportunityCluster], recommendations: list[Recommendation]) -> str:
    lines: list[str] = ["# Reddit Opportunity Scan Report", ""]

    lines.append("## Recommended: Top 3")
    lines.append("")
    if not recommendations:
        lines.append("_No recommendations generated._")
    for i, rec in enumerate(recommendations, start=1):
        lines.append(f"### {i}. {rec.solution.description}")
        lines.append(f"- **Rationale:** {rec.rationale}")
        lines.append(f"- **Existing competition:** {rec.competition_note}")
        lines.append(f"- **Build approach:** {rec.solution.build_approach}")
        lines.append("")

    lines.append("## Top 10 Pain Points")
    lines.append("")
    for cluster in clusters[:10]:
        lines.append(f"### {cluster.problem_statement}")
        lines.append(
            f"- Frequency: {cluster.frequency} | Avg intensity: {cluster.avg_intensity:.1f} | "
            f"Feasibility: {cluster.feasibility} | Score: {cluster.composite_score:.2f}"
        )
        for solution in cluster.solutions:
            lines.append(f"  - **{solution.description}** — {solution.build_approach} ({solution.feasibility_note})")
        for candidate in cluster.candidates[:3]:
            lines.append(f'  - Evidence: "{candidate.evidence_quote}" ([source]({candidate.source_url}))')
        lines.append("")

    lines.append("## Full Ranked List")
    lines.append("")
    for cluster in clusters:
        lines.append(
            f"- {cluster.problem_statement} (frequency={cluster.frequency}, "
            f"intensity={cluster.avg_intensity:.1f}, feasibility={cluster.feasibility}, "
            f"score={cluster.composite_score:.2f})"
        )

    return "\n".join(lines)


def write_report(report_text: str, output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)
