# ---- Import ----
import argparse
import os
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
for path in (PROJECT_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QApplication, QFileDialog
from scipy.io import loadmat
from signal_viewer import SpindleViewer

from modules.project_config import get_path
from modules.threshold_ripple_detection import filter_lfp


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

SPINDLE_ROOTS = {
    "R1-4": Path(dir_base1)
    / "Rat_HM_Ephys_TD_Analysis_R1_8/R1-4/Spindle_detection_results",
    "R5-8": Path(dir_base1)
    / "Rat_HM_Ephys_TD_Analysis_R1_8/R5-8/Spindle_detection_results",
    "R9-12": Path(dir_base2)
    / "Rat_HM_Ephys_TD_Analysis_R9_16/R9-12/Spindle_detection_results",
    "R13-16": Path(dir_base2)
    / "Rat_HM_Ephys_TD_Analysis_R9_16/R13-16/Spindle_detection_results",
}

DEFAULT_SPINDLE_CSV = (
    Path(__file__).resolve().parent / "all_detected_spindles_RA_0.90_RB_0.95.csv"
)

DEFAULT_THRESHOLD_DIR = "envelop_thr_1_peak_3"
DEFAULT_WAVELET_DIR = "wavelet_amp_1_ampcore_3"
DEFAULT_WAVELET_OPTIMAL_DIR = "wavelet_optimal_thrL_0.8_thrH_3.0"

fs = 1000  # downsampled sample frequency


def parse_args():
    parser = argparse.ArgumentParser(
        description="View OQ-method spindle detections from the global spindle CSV."
    )
    parser.add_argument(
        "mat_file",
        nargs="?",
        help="Optional trial .mat file. If omitted, a file dialog is shown.",
    )
    parser.add_argument(
        "--csv",
        default=str(DEFAULT_SPINDLE_CSV),
        help=f"Global spindle CSV path. Default: {DEFAULT_SPINDLE_CSV}",
    )
    parser.add_argument(
        "--threshold-dir",
        default=DEFAULT_THRESHOLD_DIR,
        help=f"Threshold-result folder name. Default: {DEFAULT_THRESHOLD_DIR}",
    )
    parser.add_argument(
        "--wavelet-dir",
        default=DEFAULT_WAVELET_DIR,
        help=f"Wavelet-result folder name. Default: {DEFAULT_WAVELET_DIR}",
    )
    parser.add_argument(
        "--wavelet-optimal-dir",
        default=DEFAULT_WAVELET_OPTIMAL_DIR,
        help=(
            "Optimal-wavelet-result folder name. "
            f"Default: {DEFAULT_WAVELET_OPTIMAL_DIR}"
        ),
    )
    return parser.parse_args()


def cohort_from_rat(rat):
    rat_num = int(rat)
    if 1 <= rat_num <= 4:
        return "R1-4"
    if 5 <= rat_num <= 8:
        return "R5-8"
    if 9 <= rat_num <= 12:
        return "R9-12"
    if 13 <= rat_num <= 16:
        return "R13-16"
    raise ValueError(f"Cannot determine cohort for rat {rat!r}")


def trial_metadata_from_path(trial_path):
    parts = trial_path.parts
    try:
        region = parts[-5]
        rat = parts[-4]
        studyday = parts[-3]
        sleep_period = parts[-2]
    except IndexError as exc:
        raise ValueError(
            "Path does not match expected layout: "
            ".../PreprocessedData/<Region>/<Rat>/<Date>/<presleep|postsleep>/<file>.mat"
        ) from exc

    return {
        "cohort": cohort_from_rat(rat),
        "region": region,
        "rat": str(int(rat)),
        "studyday": str(studyday),
        "sleep_period": sleep_period,
        "file": trial_path.name,
        "trial_id": trial_path.stem,
    }


def load_scoring(metadata):
    dir_scoring = (
        SCORING_ROOTS[metadata["cohort"]]
        / metadata["rat"]
        / metadata["studyday"]
        / metadata["sleep_period"]
    )
    if not dir_scoring.exists():
        raise FileNotFoundError(f"Missing scoring directory: {dir_scoring}")

    scoring_files = sorted(f for f in os.listdir(dir_scoring) if f.endswith(".mat"))
    if not scoring_files:
        raise FileNotFoundError(f"No scoring .mat files found in: {dir_scoring}")

    if len(scoring_files) == 1:
        scoring_path = dir_scoring / scoring_files[0]
        return loadmat(scoring_path)["states"].squeeze()

    match = re.search(r"_(\d+)$", metadata["trial_id"])
    if not match:
        raise ValueError(f"Cannot infer scoring suffix from {metadata['trial_id']!r}")

    suffix = match.group(1).zfill(2)
    pattern = re.compile(rf"_{suffix}_")

    for scoring_file in scoring_files:
        if pattern.search(scoring_file):
            scoring_path = dir_scoring / scoring_file
            return loadmat(scoring_path)["states"].squeeze()

    raise FileNotFoundError(
        f"No scoring file matching suffix _{suffix}_ found in: {dir_scoring}"
    )


def load_oq_events(csv_path, metadata, sample_rate):
    required_columns = [
        "Cohort",
        "Rat",
        "Region",
        "Date",
        "File",
        "Start_s",
        "End_s",
    ]
    df = pd.read_csv(
        csv_path,
        usecols=required_columns,
        dtype={
            "Cohort": "string",
            "Rat": "string",
            "Region": "string",
            "Date": "string",
            "File": "string",
        },
    )

    matches = df[
        (df["Cohort"] == metadata["cohort"])
        & (df["Rat"] == metadata["rat"])
        & (df["Region"] == metadata["region"])
        & (df["Date"] == metadata["studyday"])
        & (df["File"] == metadata["file"])
    ].copy()

    if matches.empty:
        print(
            "No OQ-method spindles matched "
            f"{metadata['cohort']} rat {metadata['rat']} {metadata['region']} "
            f"{metadata['studyday']} {metadata['file']}"
        )
        return []

    starts = np.rint(matches["Start_s"].to_numpy(dtype=float) * sample_rate).astype(int)
    ends = np.rint(matches["End_s"].to_numpy(dtype=float) * sample_rate).astype(int)
    return list(zip(starts, ends))


def load_index_events(csv_path):
    if not csv_path.exists():
        print(f"Missing method CSV: {csv_path}")
        return []

    if csv_path.stat().st_size == 0:
        return []

    try:
        df = pd.read_csv(
            csv_path,
            usecols=["spindle_start_index", "spindle_end_index"],
        )
    except pd.errors.EmptyDataError:
        return []

    if df.empty:
        return []

    starts = df["spindle_start_index"].to_numpy(dtype=int)
    ends = df["spindle_end_index"].to_numpy(dtype=int)
    return list(zip(starts, ends))


def load_other_method_events(metadata, args):
    dir_spindle = (
        SPINDLE_ROOTS[metadata["cohort"]]
        / metadata["region"]
        / metadata["rat"]
        / metadata["studyday"]
        / metadata["sleep_period"]
    )

    method_paths = {
        "Threshold": dir_spindle
        / args.threshold_dir
        / f"{metadata['trial_id']}_spindles.csv",
        "Wavelet": dir_spindle
        / args.wavelet_dir
        / f"{metadata['trial_id']}_spindles_wavelet.csv",
        "Wavelet_optimal": dir_spindle
        / args.wavelet_optimal_dir
        / f"{metadata['trial_id']}_spindles_wavelet_optimal.csv",
    }

    return {
        method_name: load_index_events(csv_path)
        for method_name, csv_path in method_paths.items()
    }


def choose_trial_file(app):
    file_path, _ = QFileDialog.getOpenFileName(
        None,
        "Select trial .mat file",
        str(DATA_ROOTS["R1-4"]),
        "MAT files (*.mat)",
    )
    if not file_path:
        return None
    return Path(file_path)


def main():
    args = parse_args()

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    trial_path = Path(args.mat_file) if args.mat_file else choose_trial_file(app)
    if trial_path is None:
        print("No file selected.")
        return 1
    if not trial_path.exists():
        print(f"Trial file does not exist: {trial_path}")
        return 1

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"Spindle CSV does not exist: {csv_path}")
        return 1

    metadata = trial_metadata_from_path(trial_path)
    scoring = load_scoring(metadata)
    oq_events = load_oq_events(csv_path, metadata, fs)
    other_events = load_other_method_events(metadata, args)

    print(
        f"Loaded {len(oq_events)} OQ-method spindles for "
        f"{metadata['cohort']} rat {metadata['rat']} {metadata['region']} "
        f"{metadata['studyday']} {metadata['sleep_period']} {metadata['file']}"
    )
    for method_name, events in other_events.items():
        print(f"Loaded {len(events)} {method_name} spindles")

    lfp = loadmat(trial_path)["data"].squeeze()
    filtered_lfp = filter_lfp(lfp, fs, [0.3, 30])

    event_sets = {
        "OQ_method_0.73": oq_events,
        **other_events,
    }

    viewer = SpindleViewer(lfp=filtered_lfp, scoring=scoring, fs=fs, event_sets=event_sets)
    viewer.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
