from pathlib import Path
from typing import List

from .types import ScoreResult


def write_report(rows: List[ScoreResult], outdir: str) -> str:
    path = Path(outdir) / "report.md"
    lines = [
        "# Abscreen Batch Report",
        "",
        f"- total_sequences: {len(rows)}",
        f"- mean_abscreen_score: {sum(r.abscreen_score for r in rows) / max(len(rows), 1):.4f}",
        f"- mean_confidence: {sum(r.confidence_score for r in rows) / max(len(rows), 1):.4f}",
        f"- mean_aggregation_risk_score: {sum(r.aggregation_risk_score for r in rows) / max(len(rows), 1):.4f}",
        "",
        "## Top risk flags",
    ]

    flag_counts = {}
    for row in rows:
        for flag in row.risk_flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1

    if flag_counts:
        for flag, count in sorted(flag_counts.items(), key=lambda x: (-x[1], x[0])):
            lines.append(f"- {flag}: {count}")
    else:
        lines.append("- none")

    lines.extend([
        "",
        "## Notes",
        "- `abscreen_score`: solubility triage score",
        "- `aggregation_risk_score`: aggregation risk from local sequence features",
        "- `confidence_score`: lower for short / noncanonical / extreme-hydrophobic sequences",
    ])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)
