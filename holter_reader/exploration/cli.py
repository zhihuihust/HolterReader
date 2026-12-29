"""Build the Hierarchical Evidence Tree by adaptive temporal exploration."""
from __future__ import annotations

import argparse
from pathlib import Path

from holter_reader.preprocessing.recording_reader import recording_path

from holter_reader.config import add_controller_options


def add_ate_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plot-language", choices=("en", "zh"), default="en")
    parser.add_argument("--ate-max-rounds", type=int, default=20)
    parser.add_argument("--min-node-minutes", "--ate-min-node-minutes", type=float, default=5.0)
    parser.add_argument("--max-depth", "--ate-max-depth", type=int, default=5)
    parser.add_argument("--ate-workers", type=int, default=1, help="1 uses temporal DFS, larger values use planned sibling context")
    parser.add_argument("--ate-mode", choices=("single_session", "two_stage"), default="single_session")
    parser.add_argument("--no-ate", action="store_true", help="Bisect down to fixed-scale leaves without controller calls")
    parser.add_argument("--no-tcp", action="store_true", help="Omit parent and preceding-region summaries")
    parser.add_argument("--consolidate-leaves", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true", help="Reuse validated exploration checkpoints")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--thinking", choices=("disabled", "enabled"), default="disabled")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beats-csv", required=True, type=Path)
    parser.add_argument("--recording", "--edf", dest="edf", type=recording_path)
    parser.add_argument("--out", required=True, type=Path)
    add_controller_options(parser)
    add_ate_options(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    from .ate_agent import ATEConfig, run_ate

    parser = build_parser()
    args = vars(parser.parse_args(argv))
    if args["temperature"] is None:
        args["temperature"] = 1.0 if args["thinking"] == "enabled" else 0.6
    config = ATEConfig(out_dir=args.pop("out").expanduser().resolve(), edf_path=args.pop("edf"),
                       max_interaction_rounds=args.pop("ate_max_rounds"), **args)
    try:
        tree = run_ate(config)
    except ValueError as error:
        parser.error(str(error))
    print(f"HET saved to {tree['outputs']['het_tree']} ({len(tree['leaf_nodes'])} confirmed leaves)")
    return 0
