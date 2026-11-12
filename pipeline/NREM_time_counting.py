"""Summarize postsleep NREM duration by hour.

The scoring files store one sleep-state label per second. NREM is encoded as 3.
Most postsleep recordings are split into eight 30-minute scoring files. Some
recordings are stored as one continuous four-hour scoring file. This script
uses the scoring timeline, so both layouts are split into hours consistently.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/rat_hm_matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.project_config import get_path


NREM_STATE = 3
SCORING_HZ = 1
HOUR_SECONDS = 60 * 60
N_HOURS = 4
SLEEP_PERIOD = "postsleep"
DEFAULT_OUTPUT = Path("results") / "NREM_postsleep_by_hour_summary.csv"
DEFAULT_RAT_SUMMARY_OUTPUT = Path("results") / "NREM_postsleep_by_rat_summary.csv"
DEFAULT_PLOT_OUTPUT = Path("results") / "NREM_postsleep_by_rat_stacked_hours.png"


# ---- Set base paths and constants ----
dir_base1 = get_path("R1_8_root")
dir_base2 = get_path("R9_16_root")

DATA_ROOTS = {
    "R1-4": Path(dir_base1) / "Rat_HM_Ephys_TD_Analysis_R1_8/R1-4/PreprocessedData",
    "R5-8": Path(dir_base1) / "Rat_HM_Ephys_TD_Analysis_R1_8/R5-8/PreprocessedData",
    "R9-12": Path(dir_base2) / "Rat_HM_Ephys_TD_Analysis_R9_16/R9-12/PreprocessedData",
    "R13-16": Path(dir_base2) / "Rat_HM_Ephys_TD_Analysis_R9_16/R13-16/PreprocessedData",
}

SCORING_ROOTS = {
    "R1-4": Path(dir_base1) / "Rat_HM_Ephys_TD_Analysis_R1_8/R1-4/Scoring",
    "R5-8": Path(dir_base1) / "Rat_HM_Ephys_TD_Analysis_R1_8/R5-8/Scoring",
    "R9-12": Path(dir_base2) / "Rat_HM_Ephys_TD_Analysis_R9_16/R9-12/Scoring",
    "R13-16": Path(dir_base2) / "Rat_HM_Ephys_TD_Analysis_R9_16/R13-16/Scoring",
}

COHORT_RATS = {
    "R1-4": range(1, 5),
    "R5-8": range(5, 9),
    "R9-12": range(9, 13),
    "R13-16": range(13, 17),
}

REGION_PRIORITY = ("HPC", "PL", "RSC")
SUMMARY_COLUMNS = [
    "cohort",
    "rat",
    "studyday",
    "sleep_period",
    "n_scoring_files",
    "scoring_files",
    "recording_duration_min",
    "total_nrem_duration_sec",
    "total_nrem_duration_min",
    "hour1_scoring_windows",
    "hour1_nrem_duration_sec",
    "hour1_nrem_duration_min",
    "hour1_nrem_percent_of_total",
    "hour2_scoring_windows",
    "hour2_nrem_duration_sec",
    "hour2_nrem_duration_min",
    "hour2_nrem_percent_of_total",
    "hour3_scoring_windows",
    "hour3_nrem_duration_sec",
    "hour3_nrem_duration_min",
    "hour3_nrem_percent_of_total",
    "hour4_scoring_windows",
    "hour4_nrem_duration_sec",
    "hour4_nrem_duration_min",
    "hour4_nrem_percent_of_total",
]


def trial_sort_key(path: Path) -> tuple[int, str]:
    """Sort scoring/trial files by the numeric trial suffix when present."""
    matches = re.findall(r"(?:^|_)(\d+)(?=_|\.mat$)", path.name)
    if matches:
        return int(matches[-1]), path.name
    return 10**9, path.name


def load_states(scoring_path: Path) -> np.ndarray:
    data = loadmat(scoring_path)
    if "states" not in data:
        raise KeyError(f"'states' variable not found in {scoring_path}")
    return np.asarray(data["states"]).squeeze()


def load_scoring_segments(scoring_dir: Path) -> list[dict[str, object]]:
    scoring_files = sorted(scoring_dir.glob("*.mat"), key=trial_sort_key)
    if not scoring_files:
        raise FileNotFoundError(f"No scoring .mat files found in {scoring_dir}")

    segments = []
    start_sample = 0
    for path in scoring_files:
        states = load_states(path)
        end_sample = start_sample + len(states)
        segments.append(
            {
                "filename": path.name,
                "states": states,
                "start_sample": start_sample,
                "end_sample": end_sample,
            }
        )
        start_sample = end_sample
    return segments


def concatenate_states(segments: list[dict[str, object]]) -> np.ndarray:
    return np.concatenate([segment["states"] for segment in segments])


def count_nrem_seconds(states: np.ndarray) -> int:
    return int(np.sum(states == NREM_STATE) / SCORING_HZ)


def describe_scoring_windows(
    segments: list[dict[str, object]], start_sample: int, end_sample: int
) -> str:
    windows = []
    for segment in segments:
        segment_start = int(segment["start_sample"])
        segment_end = int(segment["end_sample"])
        overlap_start = max(start_sample, segment_start)
        overlap_end = min(end_sample, segment_end)
        if overlap_start >= overlap_end:
            continue

        local_start_sec = (overlap_start - segment_start) / SCORING_HZ
        local_end_sec = (overlap_end - segment_start) / SCORING_HZ
        windows.append(
            f"{segment['filename']}[{local_start_sec:.0f}-{local_end_sec:.0f}s]"
        )
    return ";".join(windows)


def first_available_region_dir(data_root: Path, rat: int) -> Path | None:
    for region in REGION_PRIORITY:
        region_dir = data_root / region / str(rat)
        if region_dir.exists():
            return region_dir
    return None


def iter_study_days(cohort: str, rat: int) -> list[str]:
    """Use preprocessed data folders to determine which study days exist."""
    rat_dir = first_available_region_dir(DATA_ROOTS[cohort], rat)
    if rat_dir is None:
        return []
    return sorted(path.name for path in rat_dir.iterdir() if path.is_dir())


def summarize_recording(
    cohort: str,
    rat: int,
    studyday: str,
    sleep_period: str = SLEEP_PERIOD,
) -> dict[str, object]:
    scoring_dir = SCORING_ROOTS[cohort] / str(rat) / studyday / sleep_period
    segments = load_scoring_segments(scoring_dir)
    states = concatenate_states(segments)
    scoring_files = [str(segment["filename"]) for segment in segments]

    total_nrem_seconds = count_nrem_seconds(states)
    row = {
        "cohort": cohort,
        "rat": rat,
        "studyday": studyday,
        "sleep_period": sleep_period,
        "n_scoring_files": len(scoring_files),
        "scoring_files": ";".join(scoring_files),
        "recording_duration_min": len(states) / 60,
        "total_nrem_duration_sec": total_nrem_seconds,
        "total_nrem_duration_min": total_nrem_seconds / 60,
    }

    for hour_idx in range(N_HOURS):
        hour_number = hour_idx + 1
        start_sample = hour_idx * HOUR_SECONDS * SCORING_HZ
        end_sample = (hour_idx + 1) * HOUR_SECONDS * SCORING_HZ
        hour_states = states[start_sample:end_sample]
        hour_nrem_seconds = count_nrem_seconds(hour_states)
        if total_nrem_seconds == 0:
            percent_of_total = np.nan
        else:
            percent_of_total = hour_nrem_seconds / total_nrem_seconds * 100

        row[f"hour{hour_number}_scoring_windows"] = describe_scoring_windows(
            segments, start_sample, end_sample
        )
        row[f"hour{hour_number}_nrem_duration_sec"] = hour_nrem_seconds
        row[f"hour{hour_number}_nrem_duration_min"] = hour_nrem_seconds / 60
        row[f"hour{hour_number}_nrem_percent_of_total"] = percent_of_total

    return row


def build_summary() -> pd.DataFrame:
    rows = []
    for cohort, rats in COHORT_RATS.items():
        for rat in rats:
            for studyday in iter_study_days(cohort, rat):
                try:
                    row = summarize_recording(cohort, rat, studyday)
                except FileNotFoundError as exc:
                    print(f"Skipping missing scoring: {exc}")
                    continue
                rows.append(row)
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def build_rat_summary(summary: pd.DataFrame) -> pd.DataFrame:
    hour_columns = [f"hour{hour}_nrem_duration_min" for hour in range(1, N_HOURS + 1)]
    if summary.empty:
        return pd.DataFrame(columns=["rat", *hour_columns, "total_nrem_duration_min"])

    rat_summary = (
        summary.groupby("rat", as_index=False)[hour_columns + ["total_nrem_duration_min"]]
        .sum()
        .sort_values("rat")
    )
    return rat_summary


def plot_rat_summary(rat_summary: pd.DataFrame, plot_output: Path) -> None:
    if rat_summary.empty:
        print("No rows available for plotting.")
        return

    hour_columns = [f"hour{hour}_nrem_duration_min" for hour in range(1, N_HOURS + 1)]
    colors = ["#4477AA", "#66CCEE", "#228833", "#CCBB44"]
    labels = ["1st hour", "2nd hour", "3rd hour", "last hour"]

    fig, ax = plt.subplots(figsize=(12, 6))
    bottom = np.zeros(len(rat_summary))
    x = np.arange(len(rat_summary))

    for column, color, label in zip(hour_columns, colors, labels):
        values = rat_summary[column].to_numpy()
        ax.bar(x, values, bottom=bottom, color=color, label=label)
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels([f"Rat {rat}" for rat in rat_summary["rat"]], rotation=45)
    ax.set_ylabel("NREM duration (min)")
    ax.set_title("Postsleep NREM duration by rat and recording hour")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    plot_output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_output, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate postsleep total NREM duration and NREM duration in each "
            "one-hour bin of the four-hour recording."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"CSV output path. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--rat-summary-output",
        type=Path,
        default=DEFAULT_RAT_SUMMARY_OUTPUT,
        help=f"Per-rat summary CSV output path. Default: {DEFAULT_RAT_SUMMARY_OUTPUT}",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=DEFAULT_PLOT_OUTPUT,
        help=f"Stacked bar plot output path. Default: {DEFAULT_PLOT_OUTPUT}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_summary()
    rat_summary = build_rat_summary(summary)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    args.rat_summary_output.parent.mkdir(parents=True, exist_ok=True)
    rat_summary.to_csv(args.rat_summary_output, index=False)
    plot_rat_summary(rat_summary, args.plot_output)

    print(f"Saved {len(summary)} rows to {args.output}")
    print(f"Saved per-rat summary to {args.rat_summary_output}")
    print(f"Saved stacked bar plot to {args.plot_output}")
    if not summary.empty:
        print(
            summary[
                [
                    "cohort",
                    "rat",
                    "studyday",
                    "total_nrem_duration_min",
                    "hour1_nrem_duration_min",
                    "hour2_nrem_duration_min",
                    "hour3_nrem_duration_min",
                    "hour4_nrem_duration_min",
                ]
            ].head()
        )


if __name__ == "__main__":
    main()
