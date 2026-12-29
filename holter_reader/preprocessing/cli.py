from __future__ import annotations

import argparse

from .processing import run_preprocess


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone EDF or WFDB ECG preprocessing.")
    parser.add_argument("--recording", "--edf", dest="edf", required=True, help="EDF, WFDB header or record stem.")
    parser.add_argument("--out-dir", "--out", default="", help="Output directory. Default: out/<case>/preprocess/")
    parser.add_argument("--primary-lead", help="Primary signal label for R-peak detection.")
    parser.add_argument("--v1-lead", help="Lead label mapped to V1.")
    parser.add_argument("--avr-lead", help="Lead label mapped to aVR.")
    parser.add_argument("--lead-r-match-ms", type=float, default=80.0, help="Per-lead R peak matching window around each primary R peak.")
    parser.add_argument("--pre-ms", type=int, default=140, help="Milliseconds before each lead-specific R peak in the beat window.")
    parser.add_argument("--post-ms", type=int, default=200, help="Milliseconds after each lead-specific R peak in the beat window.")
    parser.add_argument("--start-time", default="", help="Optional interval start time, e.g. '21:10' or '2025-11-08 21:10:00'.")
    parser.add_argument("--start-seconds", type=float, default=0.0, help="Optional interval start offset from recording start in seconds.")
    parser.add_argument("--max-duration-seconds", type=float, default=0.0, help="Optional debug limit; default processes the full recording.")
    parser.add_argument("--verbose", action="store_true", help="Print stage progress.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_preprocess(
        edf_path=args.edf,
        out_dir=args.out_dir,
        primary_lead=args.primary_lead,
        v1_lead=args.v1_lead,
        avr_lead=args.avr_lead,
        lead_r_match_ms=args.lead_r_match_ms,
        pre_ms=args.pre_ms,
        post_ms=args.post_ms,
        max_duration_seconds=args.max_duration_seconds if args.max_duration_seconds > 0 else None,
        start_time=args.start_time,
        start_seconds=args.start_seconds,
        verbose=args.verbose,
    )
    print(f"Beats CSV: {result.beats_csv}", flush=True)
    print(f"Summary JSON: {result.summary_json}", flush=True)
    print(f"beats={result.beat_count}", flush=True)
    print(f"valid_beats={result.valid_beat_count}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
