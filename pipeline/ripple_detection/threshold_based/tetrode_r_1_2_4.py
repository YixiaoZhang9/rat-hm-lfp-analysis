"""Detect hippocampal ripples during NREM in the Tetrode dataset."""

import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from PyQt5.QtWidgets import QApplication, QComboBox, QFormLayout, QLabel, QPushButton, QWidget

from modules.ephys_data_io import read_studyDay_condition
from modules.ephys_signal_scoring_view import SignalPlotViewer

from modules.project_config import get_path
from modules.find_ripples_lfp import filter_lfp, find_ripples_karlsson_Adaptive


# ---- Set paths and processing options ----
dir_results_base = get_path("Tetrode_R_1_2_4_root")
dir_R1_2_4_Data = dir_results_base / "PreprocessedData"
dir_R1_2_4_Scoring = dir_results_base / "Scoring"
path_excel_study_day = dir_results_base / "Rat_HM_Ephys_R1_2_4_Overview_StudyDay_Condition.xlsx"
rats = [1, 2, 4]
region = "HPC"
sleep_periods = ["presleep", "postsleep"]
fs = 1000
preferred_scorer = "EC"


def load_scoring(path_scoring, source):
    files = sorted(path_scoring.glob("*.mat"))
    if source and len(files) > 1:
        matched = [path for path in files if path.stem.casefold().startswith(source.casefold() + "_")]
        files = matched or files
    if len(files) > 1:
        preferred = [
            path for path in files
            if path.stem.rsplit("_", 1)[-1].split("-", 1)[0].casefold() == preferred_scorer.casefold()
        ]
        files = preferred or files
    if len(files) != 1:
        raise ValueError(f"{path_scoring}: expected one scoring match, found {len(files)}")
    states = np.atleast_1d(loadmat(files[0], variable_names=["states"])["states"].squeeze())
    if not states.size or states.ndim != 1:
        raise ValueError(f"{files[0]}: expected a nonempty states vector")
    return states, files[0]


def load_signal(path):
    recording = loadmat(path, variable_names=["data", "fs", "source"])
    data = recording["data"].squeeze()
    if data.ndim != 1 or not data.size:
        raise ValueError("expected a nonempty signal vector")
    if "fs" in recording and recording["fs"].item() != fs:
        raise ValueError(f"expected a {fs} Hz signal")
    source = recording["source"].item() if "source" in recording else None
    return data, source


def plot_condition_comparison(rat, days, daily_results):
    conditions = read_studyDay_condition(path_excel_study_day, rat)
    hc_days = []
    training_days = []
    for day in sorted(days):
        condition = conditions.get(day, "").strip().upper()
        if condition == "HC":
            hc_days.append(day)
        elif re.fullmatch(r"GL\d+_?S\d+", condition):
            training_days.append(day)

    ordered_days = hc_days + training_days
    if not ordered_days:
        return

    fig, axes = plt.subplots(
        2, 2, sharex=True, figsize=(max(11, 0.62 * len(ordered_days)), 7), constrained_layout=True
    )
    fig.suptitle(f"Tetrode Rat {rat} | HC vs. training (GLx_Sx)")
    for column, period in enumerate(sleep_periods):
        for label, group, color in [("HC", hc_days, "#22658a"), ("Training", training_days, "#a94e12")]:
            positions = []
            counts = []
            rates = []
            for day in group:
                sessions = daily_results.get((rat, day, period))
                if not sessions:
                    continue
                count = sum(count for count, _ in sessions)
                nrem_minutes = sum(seconds for _, bouts in sessions for seconds in bouts) / 60
                positions.append(ordered_days.index(day))
                counts.append(count)
                rates.append(count / nrem_minutes if nrem_minutes > 0 else np.nan)
            axes[0, column].scatter(positions, counts, color=color, label=label)
            axes[1, column].scatter(positions, rates, color=color, label=label)
        axes[0, column].set_title(period.capitalize())
        axes[1, column].set_xticks(range(len(ordered_days)), ordered_days, rotation=60, ha="right")
        axes[1, column].set_xlabel("Study date")
        for ax in axes[:, column]:
            if hc_days and training_days:
                ax.axvline(len(hc_days) - 0.5, color="0.6", linestyle="--")
            ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Ripple count")
    axes[1, 0].set_ylabel("Ripples per scored NREM minute")
    axes[0, 0].legend()
    return fig


def find_bouts(scoring_data, target_value=3, fs=1000):
    """
    Find all continuous segments (bouts) in scoring_data where the value equals target_value.

    Parameters
    ----------
    scoring_data : array-like
        1D array of sleep scoring values (e.g., 1=Wake, 3=NonREM, 5=REM, 4=intermediate)
    target_value : int or float, optional
        The state value to detect bouts for NREM sleep (default = 3)
    fs : float, optional
        Sampling frequency in Hz (default = 1000)

    Returns
    -------
    bouts : list of tuples
        List of (start_idx, end_idx, start_time, end_time), where:
            start_idx / end_idx are sample indices
            start_time / end_time are times in seconds
    """
    scoring_data = np.array(scoring_data)
    is_target = (scoring_data == target_value).astype(int)
    diff = np.diff(is_target, prepend=0, append=0)

    # 1 → bout starts, -1 → bout ends
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    bouts = [(int(start * fs), int(end * fs)) for start, end in zip(starts, ends)]
    return bouts

def detect_bouts(data, bouts):
    ripples = []
    for start, end in bouts:
        bout = data[start:end]
        # The fourth-order bandpass produces nine coefficients and a 27-sample pad.
        if len(bout) <= 27 or not np.isfinite(bout).all() or np.ptp(bout) == 0:
            continue
        result = find_ripples_karlsson_Adaptive(bout, fs)
        ripples.extend(
            (int(first + start), int(peak + start), int(last + start))
            for first, peak, last in zip(result["StartIndex"], result["PeakIndex"], result["EndIndex"])
        )
    return ripples


class RippleBrowser(QWidget):
    def __init__(self, recordings):
        super().__init__()
        self.setWindowTitle("Browse detected HPC ripples")
        self.recordings = recordings
        self.viewer = None
        self.rat = QComboBox()
        self.day = QComboBox()
        self.session = QComboBox()
        self.open_button = QPushButton("View ripples")
        self.status = QLabel()
        form = QFormLayout(self)
        form.addRow("Rat", self.rat)
        form.addRow("Study day", self.day)
        form.addRow("Session / channel", self.session)
        form.addRow(self.open_button)
        form.addRow(self.status)
        self.rat.addItems([str(rat) for rat in recordings])
        self.rat.currentTextChanged.connect(self.update_days)
        self.day.currentTextChanged.connect(self.update_sessions)
        self.open_button.clicked.connect(self.open_recording)
        self.update_days()

    def update_days(self):
        self.day.blockSignals(True)
        self.day.clear()
        self.day.addItems(sorted(self.recordings[int(self.rat.currentText())]))
        self.day.blockSignals(False)
        self.update_sessions()

    def update_sessions(self):
        self.session.clear()
        for path, scoring_path, ripples in self.recordings[int(self.rat.currentText())][self.day.currentText()]:
            self.session.addItem(f"{path.parent.name} / {path.stem} ({len(ripples)} ripples)",
                                 (path, scoring_path, ripples))

    def open_recording(self):
        path, scoring_path, ripples = self.session.currentData()
        try:
            data, _ = load_signal(path)
            scoring = loadmat(scoring_path, variable_names=["states"])["states"].ravel()
            data = data[:scoring.size * fs]
            traces = {"HPC": data, "Sleep scoring": np.repeat(scoring, fs)[:data.size]}
            if data.size > 27:
                traces["HPC 100–250 Hz"] = filter_lfp(data, fs, [100, 250])
            viewer = SignalPlotViewer(traces, fs, window_sec=min(5, data.size / fs))
            intervals = [(start, min(end, data.size - 1)) for start, _, end in ripples if start < data.size]
            viewer.set_event_intervals(intervals)
            viewer.setWindowTitle(
                f"Rat {self.rat.currentText()} | {self.day.currentText()} | {path.parent.name} | {path.stem}"
            )
            if intervals:
                events = QComboBox()
                for number, (start, _) in enumerate(intervals, 1):
                    events.addItem(f"Ripple {number} at {start / fs:.3f} s", start)
                viewer.layout().addWidget(events)

                def jump_to_ripple():
                    viewer.slider.setValue(max(0, events.currentData() - viewer.win_len // 2))
                    viewer.update_plot()

                events.currentIndexChanged.connect(jump_to_ripple)
                jump_to_ripple()
            else:
                viewer.update_plot()
        except (OSError, KeyError, ValueError, NotImplementedError) as exc:
            self.status.setText(str(exc))
            return

        if self.viewer is not None:
            self.viewer.close()
        self.viewer = viewer
        self.status.setText(f"{len(intervals)} ripples | {scoring_path.name}")
        viewer.show()

    def closeEvent(self, event):
        if self.viewer is not None:
            self.viewer.close()
        super().closeEvent(event)


# ---- Detect ripples with an adaptive threshold for each NREM bout ----
recordings = {}
daily_results = {}

for rat in rats:
    signal_root = dir_R1_2_4_Data / region / str(rat)
    study_days = sorted(path for path in signal_root.glob("*")
                        if path.is_dir() and len(path.name) == 8 and path.name.isdecimal())
    if not study_days:
        print(f"[WARNING] No study days in {signal_root}")
    for study_day in study_days:
        for period in sleep_periods:
            scoring_dir = dir_R1_2_4_Scoring / str(rat) / study_day.name / period
            for path in sorted((study_day / period).glob("*.mat")):
                try:
                    data, source = load_signal(path)
                    scoring, scoring_path = load_scoring(scoring_dir, source)
                    shared_samples = min(data.size, scoring.size * fs)
                    if data.size != scoring.size * fs:
                        print(f"[WARNING] {path}: signal {data.size / fs:.3f} s, "
                              f"scoring {scoring.size} s; using their shared duration")
                    bouts = [
                        (start, min(end, shared_samples))
                        for start, end in find_bouts(scoring, target_value=3, fs=fs)
                        if start < shared_samples
                    ]
                    ripples = detect_bouts(data, bouts)
                    print(f"[DETECTED] Rat {rat} {study_day.name} {period}: "
                          f"{len(ripples)} ripples using {scoring_path.name}")
                    recordings.setdefault(rat, {}).setdefault(study_day.name, []).append(
                        (path, scoring_path, ripples)
                    )
                    daily_results.setdefault((rat, study_day.name, period), []).append(
                        (len(ripples), [(end - start) / fs for start, end in bouts])
                    )
                except (OSError, KeyError, ValueError, NotImplementedError) as exc:
                    print(f"[WARNING] {path}: {exc}")


# ---- Show summaries before opening the recording browser ----
for rat, rat_days in recordings.items():
    days = sorted(rat_days)
    dates = [datetime.strptime(day, "%Y%m%d") for day in days]
    fig, axes = plt.subplots(
        2, 2, sharex=True, figsize=(max(11, 0.62 * len(days)), 7), constrained_layout=True
    )
    fig.suptitle(f"Tetrode Rat {rat} | HPC")
    for period in sleep_periods:
        total_minutes = []
        median_bout_seconds = []
        ripple_counts = []
        ripple_rates = []
        for day in days:
            sessions = daily_results.get((rat, day, period), [])
            durations = [seconds for _, bouts in sessions for seconds in bouts]
            minutes = sum(durations) / 60
            count = sum(count for count, _ in sessions)
            total_minutes.append(minutes if sessions else np.nan)
            median_bout_seconds.append(np.median(durations) if durations else np.nan)
            ripple_counts.append(count if sessions else np.nan)
            ripple_rates.append(count / minutes if minutes > 0 else np.nan)
        for ax, values in zip(axes.flat, (total_minutes, median_bout_seconds, ripple_counts, ripple_rates)):
            ax.plot(dates, values, marker="o", label=period)

    for ax, title in zip(axes.flat, ("Total NREM (min)", "Median NREM bout (s)",
                                    "Ripple count", "Ripples per scored NREM minute")):
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xticks(dates, labels=days, rotation=60, ha="right")
        ax.set_xlabel("Study date")

    try:
        plot_condition_comparison(rat, days, daily_results)
    except (OSError, KeyError, ValueError) as exc:
        print(f"[WARNING] Could not plot HC vs. training for Rat {rat}: {exc}")

if recordings:
    plt.show(block=True)
    app = QApplication.instance() or QApplication([])
    browser = RippleBrowser(recordings)
    browser.show()
    app.exec()
