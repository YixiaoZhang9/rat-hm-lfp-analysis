"""Store artifact sample intervals detected during NREM in Tetrode signals."""

import numpy as np
import pandas as pd
from scipy.io import loadmat

from modules.lfp_artifact_MAD_detection import mad_artifact_detector
from modules.project_config import get_path


def find_bouts(scoring_data, target_value=3, fs=1000):
    """Return NREM bout boundaries as start and exclusive end sample indices."""
    is_target = (scoring_data == target_value).astype(int)
    transitions = np.diff(is_target, prepend=0, append=0)
    starts = np.flatnonzero(transitions == 1) * fs
    ends = np.flatnonzero(transitions == -1) * fs
    return zip(starts, ends)


def select_scoring_file(scoring_dir, source, preferred_scorer):
    """Match the recording name, using the preferred scorer for duplicate scores."""
    candidates = sorted(scoring_dir.glob("*.mat"))
    if source and len(candidates) > 1:
        matching = [path for path in candidates if path.stem.casefold().startswith(source.casefold() + "_")]
        if matching:
            candidates = matching

    if len(candidates) > 1:
        preferred = [
            path for path in candidates
            if path.stem.rsplit("_", 1)[-1].split("-", 1)[0].casefold() == preferred_scorer.casefold()
        ]
        if len(preferred) == 1:
            return preferred[0]

    if len(candidates) != 1:
        raise ValueError(f"{scoring_dir}: found {len(candidates)} scoring files, expected one match")
    return candidates[0]


# ---- Set paths and processing options ----
dir_results_base = get_path("Tetrode_R_1_2_4_root")
dir_R1_2_4_PreprocessedData = dir_results_base / "PreprocessedData"
dir_R1_2_4_Scoring = dir_results_base / "Scoring"
dir_output = dir_results_base / "Artifact_detection_results"

rats = [1, 2, 4]
regions = ["HPC", "PL"]
sleep_periods = ["presleep", "postsleep"]
fs = 1000  # one score per second, 1000 signal samples per score
preferred_scorer = "EC"  # used when a recording has more than one scorer
interval_columns = ["artifact_start_index", "artifact_end_index"]


# ---- Detect artifacts in the scored NREM portions of each recording ----
for rat in rats:
    for region in regions:
        dir_per_rat = dir_R1_2_4_PreprocessedData / region / str(rat)
        if not dir_per_rat.is_dir():
            print(f"[WARNING] Signal folder missing: {dir_per_rat}")
            continue

        for dir_studyday in sorted(path for path in dir_per_rat.iterdir() if path.is_dir()):
            for sleep_period in sleep_periods:
                dir_trial = dir_studyday / sleep_period
                scoring_dir = dir_R1_2_4_Scoring / str(rat) / dir_studyday.name / sleep_period

                for path in sorted(dir_trial.rglob("*.mat")):
                    try:
                        trial_data = loadmat(path, variable_names=["data", "fs", "source"])
                        data = np.atleast_1d(trial_data["data"].squeeze())
                        if data.ndim != 1 or not data.size:
                            raise ValueError("expected a nonempty signal vector")
                        if "fs" in trial_data and trial_data["fs"].item() != fs:
                            raise ValueError(f"expected a {fs} Hz signal")

                        source = trial_data["source"].item() if "source" in trial_data else None
                        scoring_path = select_scoring_file(scoring_dir, source, preferred_scorer)
                        scoring_data = loadmat(scoring_path, variable_names=["states"])["states"]
                        scoring_data = np.atleast_1d(scoring_data.squeeze())
                        if scoring_data.ndim != 1 or not scoring_data.size:
                            raise ValueError(f"{scoring_path}: expected a nonempty states vector")
                        if scoring_data.size * fs != data.size:
                            print(f"[WARNING] {path}: signal {data.size / fs:.3f} s, "
                                  f"scoring {scoring_data.size} s; using their shared duration")

                        artifact_rows = []
                        for start_sample, end_sample in find_bouts(scoring_data, fs=fs):
                            if start_sample >= data.size:
                                break
                            bout_data = data[start_sample:min(end_sample, data.size)]
                            _, artifact_intervals_s = mad_artifact_detector(
                                bout_data,
                                mad_thresh=6.0,
                                proportion_above_thresh=0.1,
                                removal_window_ms=100.0,
                                sampling_frequency=fs,
                            )

                            # Convert bout-relative times to inclusive recording sample indices.
                            for start_s, end_s in artifact_intervals_s:
                                artifact_rows.append((
                                    start_sample + round(start_s * fs),
                                    start_sample + round(end_s * fs),
                                ))

                        relative_dir = path.parent.relative_to(dir_R1_2_4_PreprocessedData)
                        output_dir = dir_output / relative_dir
                        output_dir.mkdir(parents=True, exist_ok=True)
                        save_path = output_dir / f"{path.stem}_artifact_time_intervals.csv"
                        pd.DataFrame(artifact_rows, columns=interval_columns).to_csv(save_path, index=False)
                        print(f"[SAVED] {save_path} (scoring: {scoring_path.name})")
                    except (OSError, KeyError, ValueError, NotImplementedError) as exc:
                        print(f"[ERROR] {path}: {exc}")
