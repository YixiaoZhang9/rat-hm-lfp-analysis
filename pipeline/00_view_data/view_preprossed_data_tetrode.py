"""Browse original Trodes samples and cleaned Tetrode signals on a shared timeline."""

import math
import sys
from bisect import bisect_left

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QFormLayout, QLabel, QPushButton, QSlider,
    QVBoxLayout, QWidget,
)
from scipy.io import loadmat

from modules.project_config import get_path
from modules.read_trodes_dat import read_trodes_dat


dir_results_base = get_path("Tetrode_R_1_2_4_root")
dir_R1_2_4_PreprocessedData = dir_results_base / "PreprocessedData"
dir_raw_data = dir_results_base / "RawData"
dir_scoring = dir_results_base / "Scoring"
window_s = 5
sleep_stages = {
    1: ("Wake", "#f1cf75"),
    3: ("NREM", "#78cda0"),
    4: ("Intermediate", "#9ab8e8"),
    5: ("REM", "#c5a1dd"),
}


def load_sleep_scoring(folder, source):
    files = sorted(folder.glob("*.mat"))
    if source and len(files) > 1:
        matched = [path for path in files if path.stem.casefold().startswith(source.casefold() + "_")]
        files = matched or files
    if len(files) > 1:
        preferred = [path for path in files if path.stem.rsplit("_", 1)[-1].lower().startswith("ec-")]
        files = preferred or files
    if len(files) != 1:
        raise ValueError(f"{folder}: expected one scoring file, found {len(files)}")
    states = np.atleast_1d(loadmat(files[0], variable_names=["states"])["states"].squeeze())
    if states.ndim != 1 or not states.size:
        raise ValueError(f"{files[0]}: expected a nonempty states vector")
    return states, files[0].name


def open_raw_channel(folder, channel, source, start_s, offset_s):
    """Memory-map a raw channel and its Trodes sample timestamps."""
    candidates = sorted(folder.rglob(f"*.raw_{channel}.dat"))
    if source:
        candidates = [p for p in candidates if p.name == f"{source}.raw_{channel}.dat"]
    if len(candidates) != 1:
        raise ValueError(f"{folder}: found {len(candidates)} matching raw channels")
    path = candidates[0]
    header, data = read_trodes_dat(path)
    name = path.name.split(".raw_nt", 1)[0]
    timestamp_header, timestamps = read_trodes_dat(path.parent / f"{name}.timestamps.dat")
    samples = data[data.dtype.names[0]]
    ticks = timestamps[timestamps.dtype.names[0]]
    if not ticks.size or ticks.size != samples.size:
        raise ValueError(f"{path}: raw samples and timestamps must have the same nonzero length")
    rate = float(timestamp_header.get("Clockrate", 30000))
    scale = float(header.get("Voltage_scaling", 0.195))
    origin_tick = int(ticks[0]) + round(start_s * rate)
    return samples, ticks, rate, scale, origin_tick, offset_s


class TetrodeViewer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tetrode recordings")
        self.resize(1100, 750)
        self.selection = [QComboBox() for _ in range(5)]
        form = QFormLayout()
        for label, box in zip(("Region", "Rat", "Study day", "Sleep period", "Channel"), self.selection):
            form.addRow(label, box)
            box.currentIndexChanged.connect(self.update_choices)
        self.load_button = QPushButton("Load recording")
        self.load_button.clicked.connect(self.load_recording)
        self.nrem_button = QPushButton("Next NREM bout")
        self.nrem_button.setEnabled(False)
        self.nrem_button.clicked.connect(self.next_nrem)
        self.status = QLabel()
        self.status.setWordWrap(True)
        legend = QLabel(" &nbsp; ".join(
            f'<span style="background-color:{color}; color:#18232e">&nbsp;{name}&nbsp;</span>'
            for name, color in sleep_stages.values()
        ))

        self.raw_plot = pg.PlotWidget(title="Original Trodes samples", background="w")
        self.cleaned_plot = pg.PlotWidget(title="After preprocessing", background="w")
        self.raw_plot.setLabel("left", "Voltage", units="µV")
        self.cleaned_plot.setLabel("left", "Voltage", units="µV")
        self.cleaned_plot.setLabel("bottom", "Time in preprocessed recording", units="s")
        self.raw_plot.setXLink(self.cleaned_plot)
        for plot in (self.raw_plot, self.cleaned_plot):
            plot.setMouseEnabled(x=False, y=True)
            for axis in ("left", "bottom"):
                plot.getAxis(axis).setPen("#334155")
                plot.getAxis(axis).setTextPen("#334155")
        self.cleaned_curve = self.cleaned_plot.plot(pen=pg.mkPen("#174b78"))
        self.stage_bands = []
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.show_window)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.load_button)
        layout.addWidget(self.nrem_button)
        layout.addWidget(self.status)
        layout.addWidget(legend)
        layout.addWidget(self.raw_plot)
        layout.addWidget(self.cleaned_plot)
        layout.addWidget(self.slider)
        self.update_choices()
        if self.load_button.isEnabled():
            QTimer.singleShot(0, self.load_recording)
        else:
            self.status.setText(f"No cleaned recordings found under {dir_R1_2_4_PreprocessedData}")

    def update_choices(self):
        folder = dir_R1_2_4_PreprocessedData
        for index, box in enumerate(self.selection):
            previous = box.currentText()
            if index == len(self.selection) - 1:
                choices = sorted(path.name for path in folder.glob("nt*ch*.mat"))
            else:
                choices = sorted(path.name for path in folder.glob("*") if path.is_dir() and not path.name.startswith("."))
            box.blockSignals(True)
            box.clear()
            box.addItems(choices)
            if previous in choices:
                box.setCurrentText(previous)
            box.blockSignals(False)
            folder = folder / (box.currentText() or "__missing__")
        self.load_button.setEnabled(folder.is_file())

    def load_recording(self):
        region, rat, day, period, filename = [box.currentText() for box in self.selection]
        if not filename:
            return
        path = dir_R1_2_4_PreprocessedData / region / rat / day / period / filename
        self.status.setText(f"Loading {path.name}…")
        self.status.repaint()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            recording = loadmat(path)
            cleaned = recording["data"].squeeze()
            if cleaned.ndim != 1 or not cleaned.size:
                raise ValueError(f"{path}: expected a nonempty signal vector")
            fs = float(recording["fs"].item()) if "fs" in recording else 1000
            source = recording["source"].item() if "source" in recording else None
            raw_day = dir_raw_data / rat / day
            raw_folder = raw_day if day in {"20200904", "20200905"} else raw_day / period
            start_s = float(recording["start_s"].item()) if "start_s" in recording else (
                5400 if day in {"20200904", "20200905"} and period == "postsleep" else 0
            )
            channel = path.stem
            raw_parts = [open_raw_channel(raw_folder, channel, source, start_s, 0)]
            join_s = float(recording["join_s"].item()) if "join_s" in recording else None
            if join_s is not None and np.isfinite(join_s) and 0 < join_s < cleaned.size / fs:
                raw_parts.append(open_raw_channel(raw_day / "postsleep_2", channel, None, 0, join_s))
            elif day == "20201116" and period == "postsleep" and (raw_day / "postsleep_2").is_dir():
                first = raw_parts[0]
                first_duration = (int(first[1][-1]) - first[4] + 1) / first[2]
                if cleaned.size / fs > first_duration + 1 / fs:
                    raise ValueError(f"{path}: merged signal needs join_s metadata for raw alignment")
        except (OSError, KeyError, ValueError, NotImplementedError) as exc:
            self.raw_plot.clear()
            self.cleaned_curve.clear()
            self.clear_stage_bands()
            self.slider.setEnabled(False)
            self.nrem_button.setEnabled(False)
            self.status.setText(str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.cleaned = cleaned
        self.fs = fs
        self.raw_parts = raw_parts
        try:
            self.states, scoring_name = load_sleep_scoring(dir_scoring / rat / day / period, source)
            self.scoring_label = f"Scoring: {scoring_name}"
        except (OSError, KeyError, ValueError, NotImplementedError) as exc:
            self.states = np.array([])
            self.scoring_label = f"Scoring unavailable: {exc}"
        nrem = self.states == 3
        self.nrem_starts = np.flatnonzero(nrem & ~np.r_[False, nrem[:-1]]) if nrem.size else []
        self.nrem_starts = [int(start) for start in self.nrem_starts if start < cleaned.size / fs]
        self.nrem_button.setEnabled(bool(self.nrem_starts))
        self.recording_label = f"Rat {rat} | {region} | {day} | {period} | {filename}"
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, math.ceil(cleaned.size / fs - window_s)))
        self.slider.setValue(self.nrem_starts[0] if self.nrem_starts else 0)
        self.slider.setEnabled(self.slider.maximum() > 0)
        self.slider.blockSignals(False)
        self.show_window(self.slider.value())

    def next_nrem(self):
        position = min(self.slider.value(), max(0, self.cleaned.size / self.fs - window_s))
        index = bisect_left(self.nrem_starts, position + 1)
        if index == len(self.nrem_starts) or self.slider.value() == self.slider.maximum():
            index = 0
        self.slider.setValue(self.nrem_starts[index])

    def clear_stage_bands(self):
        for plot, band in self.stage_bands:
            plot.removeItem(band)
        self.stage_bands.clear()

    def show_window(self, position):
        end_s = min(self.cleaned.size / self.fs, position + window_s)
        start_s = max(0, end_s - window_s)
        left = math.ceil(start_s * self.fs)
        right = math.ceil(end_s * self.fs)
        self.cleaned_curve.setData(np.arange(left, right) / self.fs, self.cleaned[left:right])
        self.clear_stage_bands()
        self.raw_plot.clear()
        for index, (samples, ticks, rate, scale, origin, offset) in enumerate(self.raw_parts):
            next_offset = self.raw_parts[index + 1][-1] if index + 1 < len(self.raw_parts) else end_s
            part_start = max(start_s, offset)
            part_end = min(end_s, next_offset)
            if part_start >= part_end:
                continue
            # Search the memory map in place. Trodes text headers can leave
            # the timestamp array unaligned, which NumPy searchsorted can copy.
            left = bisect_left(ticks, origin + math.ceil((part_start - offset) * rate))
            right = bisect_left(ticks, origin + math.ceil((part_end - offset) * rate))
            seconds = (ticks[left:right].astype(np.int64) - origin) / rate + offset
            self.raw_plot.plot(seconds, samples[left:right] * scale, pen=pg.mkPen("#6d3e1a"))
        for second in range(math.floor(start_s), min(math.ceil(end_s), self.states.size)):
            stage = sleep_stages.get(self.states[second])
            if stage is None:
                continue
            for plot in (self.raw_plot, self.cleaned_plot):
                band = pg.LinearRegionItem(
                    (max(start_s, second), min(end_s, second + 1)),
                    brush=pg.mkBrush(stage[1]),
                    pen=pg.mkPen(None),
                    movable=False,
                )
                band.setZValue(-10)
                plot.addItem(band, ignoreBounds=True)
                self.stage_bands.append((plot, band))
        self.cleaned_plot.setXRange(start_s, end_s, padding=0)
        self.status.setText(f"{self.recording_label} | {start_s:.1f}–{end_s:.1f} s\n{self.scoring_label}")


app = QApplication.instance()
app_created = app is None
if app_created:
    app = QApplication(sys.argv)
window = TetrodeViewer()
window.show()
if app_created:
    app.exec()
