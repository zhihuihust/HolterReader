"""Run HolterReader from an EDF or WFDB recording to an evidence-grounded report."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from holter_reader.preprocessing.recording_reader import recording_path

from holter_reader.config import add_controller_options
from holter_reader.exploration.cli import add_ate_options


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", "--edf", dest="edf", type=recording_path, help="Source EDF, WFDB header or stem, required unless reusing a HET")
    parser.add_argument("--beats-csv", type=Path, help="Skip preprocessing using this beat table")
    parser.add_argument("--het-tree", type=Path, help="Start from a previously constructed HET")
    parser.add_argument("--out", required=True, type=Path)
    add_controller_options(parser)
    add_ate_options(parser)
    parser.add_argument("--no-bea", action="store_true")
    parser.add_argument("--leaf-max-rounds", type=int, default=50)
    parser.add_argument("--max-workers", type=int, default=8, help="Concurrent leaves and aggregation nodes per depth")
    parser.add_argument("--max-leaf-tokens", type=int, default=500000)
    parser.add_argument("--max-case-tokens", type=int, default=3000000)
    parser.add_argument("--retry-unresolved", action="store_true")
    parser.add_argument("--report-language", choices=("en", "zh"), default="en")
    parser.add_argument("--patient-info", type=Path)
    parser.add_argument("--report-llm-timeout", type=float, default=600)
    parser.add_argument("--skip-report", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.het_tree and not args.edf:
        parser.error("Provide --recording or --het-tree")
    if args.het_tree and (args.no_ate or args.no_tcp):
        parser.error("Exploration ablations require building a new HET")
    for path in (args.edf, args.beats_csv, args.het_tree, args.patient_info):
        if path and not path.is_file():
            parser.error(f"Input not found: {path}")
    if min(args.ate_workers, args.max_workers, args.ate_max_rounds, args.leaf_max_rounds,
           args.max_leaf_tokens, args.max_case_tokens, args.report_llm_timeout) <= 0:
        parser.error("Workers, budgets and timeouts must be positive")
    # Each live provider resolves its configuration. Offline stages need no token.

    out = args.out.expanduser().resolve()
    tree = args.het_tree.resolve() if args.het_tree else out / "exploration" / "het_tree.json"
    beats = args.beats_csv.resolve() if args.beats_csv else out / "preprocessing" / "preprocess_beats.csv"
    leaves, aggregation = out / "leaf_resolution", out / "aggregation"
    controller = ["--model", args.model, "--base-url", args.base_url, "--api-key-env", args.api_key_env]
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "pipeline_manifest.json"
    inputs = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items()
              if key not in {"plot_language", "report_language", "resume", "retry_unresolved", "skip_report", "max_workers",
                             "api_key_env", "max_case_tokens", "max_leaf_tokens", "report_llm_timeout"}}
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8"))["inputs"] != inputs:
        parser.error("Output contains a different run. Choose a separate --out for each ablation.")

    def save(status):
        manifest.write_text(json.dumps({"schema": "holter_reader_run_v1", "inputs": inputs,
                                        "status": status}, indent=2), encoding="utf-8")

    def stage(name, *options):
        save(name)
        command = [sys.executable, str(Path(__file__).with_name(f"run_{name}.py")), *map(str, options)]
        result = subprocess.run(command, check=False)
        if result.returncode:
            save(name + "_incomplete")
        return result.returncode

    if not args.het_tree and not (args.resume and tree.is_file()):
        if not args.beats_csv:
            if code := stage("preprocess", "--recording", args.edf.resolve(), "--out", beats.parent):
                return code
        flags = [flag for flag, enabled in (("--no-ate", args.no_ate), ("--no-tcp", args.no_tcp),
                                           ("--resume", args.resume)) if enabled]
        flags.append("--consolidate-leaves" if args.consolidate_leaves else "--no-consolidate-leaves")
        temperature = args.temperature if args.temperature is not None else (1.0 if args.thinking == "enabled" else 0.6)
        if code := stage("ate", "--recording", args.edf.resolve(), "--beats-csv", beats, "--out", tree.parent,
                         "--ate-workers", args.ate_workers, "--ate-max-rounds", args.ate_max_rounds,
                         "--min-node-minutes", args.min_node_minutes, "--max-depth", args.max_depth,
                         "--ate-mode", args.ate_mode, "--thinking", args.thinking, "--temperature", temperature,
                         "--top-p", args.top_p, "--plot-language", args.plot_language, *flags, *controller):
            return code
    het = json.loads(tree.read_text(encoding="utf-8"))
    for key, path in (("beats_csv", args.beats_csv), ("edf_path", args.edf)):
        if not path:
            continue
        source = recording_path(het[key]) if key == "edf_path" else Path(het[key])
        if source.resolve() != path.resolve():
            parser.error(f"HET source differs from {key}")
    if not any(node.get("mode") in ("leaf_resolution", "micro") for node in het["nodes"]):
        save("analysis_limited")
        print(f"No eligible leaves. See analysis limitations in {tree}")
        return 0
    if code := stage("leaf_resolution", "--het-tree", tree, "--out", leaves, "--strategy", "resolver",
                     "--leaf-max-rounds", args.leaf_max_rounds, "--max-workers", args.max_workers,
                     "--max-leaf-tokens", args.max_leaf_tokens, "--max-case-tokens", args.max_case_tokens,
                     *(["--retry-unresolved"] if args.retry_unresolved else []), *controller):
        return code
    if code := stage("aggregation", "--het-tree", tree, "--leaf-dir", leaves, "--out", aggregation,
                     "--max-workers", args.max_workers, *(["--no-bea"] if args.no_bea else []), *controller):
        return code
    if not args.skip_report:
        info = ["--patient-info", args.patient_info] if args.patient_info else []
        if code := stage("report", "--het-tree", tree, "--leaf-beats", leaves / "combined_leaf_beats.csv",
                         "--aggregated-het", aggregation / "aggregated_het.json", "--out", out / "report",
                         "--llm-timeout", args.report_llm_timeout, "--report-language", args.report_language,
                         *info, *controller):
            return code
    save("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
