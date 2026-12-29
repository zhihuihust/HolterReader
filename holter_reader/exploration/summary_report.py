from __future__ import annotations

from pathlib import Path


def build_report(result: dict) -> str:
    nodes = result.get("nodes", [])
    leaves = result.get("leaf_nodes", [])
    uncertain = result.get("uncertain_nodes", [])
    lines = [
        "# Holter ATE Agent Report",
        "",
        f"- Beats CSV: {result.get('beats_csv', '')}",
        f"- EDF: {result.get('edf_path', '')}",
        f"- Nodes: {len(nodes)}",
        f"- Leaf nodes ready for Leaf: {len(leaves)}",
        f"- Uncertain nodes: {len(uncertain)}",
        "",
        "## Dataset",
        "",
    ]
    for key, value in (result.get("dataset_summary") or {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Nodes", ""])
    for node in nodes:
        figure_ids = []
        for observation in (node.get("memory") or {}).get("observations", []):
            figure_ids.extend(observation.get("figure_ids", []))
        lines.extend(
            [
                f"### {node.get('node_id')}",
                "",
                f"- Parent: {node.get('parent_id') or ''}",
                f"- Depth: {node.get('depth')}",
                f"- Range: {node.get('start_time')} to {node.get('end_time')}",
                f"- Type/mode/state: {node.get('node_type')} / {node.get('mode')} / {node.get('state')}",
                f"- Decision: {node.get('decision') or ''}",
                f"- Confidence: {node.get('confidence') or ''}",
                f"- Reason: {node.get('decision_reason') or ''}",
                f"- Figure artifacts: {', '.join(figure_ids)}",
                "",
            ]
        )
    return "\n".join(lines)


def write_report(path: Path, result: dict) -> None:
    path.write_text(build_report(result), encoding="utf-8")
