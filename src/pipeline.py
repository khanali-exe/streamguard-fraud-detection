"""End-to-end pipeline: load events -> run all detectors -> merge -> write CSV.

Run as a module from the project root::

    python -m src.pipeline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.detectors import MLDetector, RuleBasedDetector, StatisticalDetector

DEFAULT_INPUT = "data/streams.parquet"
DEFAULT_OUTPUT = "output/flagged_users.csv"


def run_pipeline(input_path: str | Path = DEFAULT_INPUT,
                 output_path: str | Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    """Load events, run all three detectors, write merged flagged_users.csv.

    Returns the merged DataFrame (one row per (user, detector) detection,
    with reason codes concatenated when a detector fires multiple times).
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[pipeline] loading {input_path}")
    if not input_path.exists():
        raise FileNotFoundError(
            f"{input_path} not found. Run `python -m data.generate_data` first."
        )
    events = pd.read_parquet(input_path)
    # Strip ground-truth columns before passing to detectors
    detector_input = events.drop(columns=[c for c in ("is_fraud", "fraud_type")
                                          if c in events.columns])

    print(f"[pipeline] {len(events):,} events, "
          f"{events['user_id'].nunique():,} users")

    rule = RuleBasedDetector().detect(detector_input)
    print(f"[pipeline] rule-based flagged   : {rule['user_id'].nunique():>5} users")

    stat = StatisticalDetector().detect(detector_input)
    print(f"[pipeline] statistical flagged  : {stat['user_id'].nunique():>5} users")

    ml = MLDetector().detect(detector_input)
    print(f"[pipeline] ML flagged           : {ml['user_id'].nunique():>5} users")

    merged = pd.concat([rule, stat, ml], ignore_index=True)
    merged = merged.sort_values(
        ["user_id", "detection_method"]).reset_index(drop=True)

    merged.to_csv(output_path, index=False)
    print(f"[pipeline] wrote {len(merged):,} detection rows "
          f"({merged['user_id'].nunique():,} unique users) -> {output_path}")

    # also write a wide summary: one row per user, columns per detector
    summary = (
        merged.assign(flagged=1)
              .pivot_table(index="user_id", columns="detection_method",
                           values="flagged", aggfunc="max", fill_value=0)
    )
    summary["detector_count"] = summary.sum(axis=1)
    summary_path = output_path.with_name("flagged_users_summary.csv")
    summary.to_csv(summary_path)
    print(f"[pipeline] wrote summary -> {summary_path}")

    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StreamGuard pipeline")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_pipeline(args.input, args.output)


if __name__ == "__main__":
    main()
