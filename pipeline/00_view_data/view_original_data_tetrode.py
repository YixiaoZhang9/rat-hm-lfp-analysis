"""Browse unfiltered Trodes recordings for Tetrode Rats 1, 2, 4, and 5."""

import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from bisect import bisect_left
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QComboBox, QFormLayout, QLabel, QSlider, QVBoxLayout, QWidget

from modules.project_config import get_path
from modules.read_trodes_dat import read_trodes_dat


rats = (1, 2, 4, 5)
raw_roots = {str(rat): get_path(f"Tetrode_R{rat}_Raw_root") for rat in rats}
trodesexport = Path("/home/yixiao/Trodes_2-5-3_Ubuntu2004/trodesexport")
window_s = 5


def recording_layout(path):
    """Ask Trodes for the packet layout using a short copy of the recording header and data."""
    with path.open("rb") as stream:
        prefix = stream.read(1024 * 1024)
    marker = b"</Configuration>"
    end = prefix.index(marker) + len(marker)
    config = ET.fromstring(prefix[:end])
    with TemporaryDirectory() as tmp:
        sample = Path(tmp) / "preview.rec"
        sample.write_bytes(prefix)
        result = subprocess.run(
            [str(trodesexport), "-fileinfo", "-rec", str(sample), "-outputdirectory", tmp],
            capture_output=True, text=True, timeout=15,
        )
        info = Path(tmp) / "preview.fileinfo" / "preview.fileinfo.dat"
        if result.returncode or not info.is_file():
            raise ValueError(f"Trodes could not read the recording layout. {result.stderr.strip()}")
        header, channels = read_trodes_dat(info, mmap=False)

    packet_header = int(header["packet_header_size"])
    if config.find("GlobalConfiguration").get("saveDisplayedChanOnly") == "1":
        packet_size = max(int(row["packet_location"]) for row in channels) + 2
    else:
        packet_size = packet_header + 2 * int(config.find("HardwareConfiguration").get("numChannels"))
    offset = int(header["first_packet_location"])
    timestamp_offset = int(header["packet_sample_count_location"])
    dtype = np.dtype({
        "names": ["sync", "tick"],
        "formats": ["u1", "<u4"],
        "offsets": [0, timestamp_offset],
        "itemsize": packet_size,
    })
    count = (path.stat().st_size - offset) // packet_size
    if count < 2:
        raise ValueError("Recording contains too few complete packets")
    packets = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(count,))
    if np.any(packets["sync"][:32] != 0x55):
        raise ValueError("Recording packet layout does not match the Trodes metadata")
    return header, channels, packets


class OriginalTetrodeViewer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Original Tetrode recordings")
        self.resize(1100, 680)
        self.rat = QComboBox()
        self.day = QComboBox()
        self.recording = QComboBox()
        self.channel = QComboBox()
        form = QFormLayout()
        for label, box in [
            ("Rat", self.rat), ("Study day", self.day),
            ("Recording", self.recording), ("Channel", self.channel),
        ]:
            form.addRow(label, box)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.plot = pg.PlotWidget(background="w")
        self.plot.setLabel("left", "Voltage", units="µV")
        self.plot.setLabel("bottom", "Recording time", units="s")
        self.plot.setMouseEnabled(x=False, y=True)
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).setPen("#334155")
            self.plot.getAxis(axis).setTextPen("#334155")
        self.curve = self.plot.plot(pen=pg.mkPen("#174b78"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.show_window)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addWidget(self.plot)
        layout.addWidget(self.slider)
        self.rat.addItems(raw_roots)
        self.rat.currentIndexChanged.connect(self.select_rat)
        self.day.currentIndexChanged.connect(self.select_day)
        self.recording.currentIndexChanged.connect(self.select_recording)
        self.channel.currentIndexChanged.connect(self.select_channel)
        self.select_rat()

    def select_rat(self):
        root = raw_roots[self.rat.currentText()]
        self.day.blockSignals(True)
        self.day.clear()
        if root.is_dir():
            for path in sorted(root.iterdir(), key=lambda path: path.name[-8:]):
                if path.is_dir() and re.search(r"\d{8}$", path.name):
                    self.day.addItem(path.name[-8:], path)
        self.day.blockSignals(False)
        self.select_day()

    def select_day(self):
        folder = self.day.currentData()
        self.recording.blockSignals(True)
        self.recording.clear()
        if folder:
            for path in sorted(folder.rglob("*.rec")):
                self.recording.addItem(str(path.relative_to(folder)), path)
        self.recording.blockSignals(False)
        self.select_recording()

    def select_recording(self):
        self.channel.blockSignals(True)
        self.channel.clear()
        self.channel.blockSignals(False)
        self.slider.setEnabled(False)
        self.curve.clear()
        path = self.recording.currentData()
        if not path:
            self.status.setText(f"No recordings found in {raw_roots[self.rat.currentText()]}")
            return

        self.status.setText(f"Reading {path.name}…")
        self.status.repaint()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.header, channels, self.packets = recording_layout(path)
            self.ticks = self.packets["tick"]
            self.first_tick = int(self.ticks[0])
            self.rate = float(self.header["Clockrate"])
            self.scale = float(self.header["Voltage_scaling"])
            self.duration = (int(self.ticks[-1]) - self.first_tick + 1) / self.rate
            if self.duration <= 0:
                raise ValueError("Recording timestamps do not describe a continuous time range")
        except (OSError, ValueError, KeyError, ET.ParseError, subprocess.TimeoutExpired) as exc:
            self.status.setText(f"{path.name}: {exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.channel.blockSignals(True)
        for ntrode, channel, offset in sorted(channels.tolist()):
            self.channel.addItem(f"nt{ntrode}ch{channel}", offset)
        self.channel.blockSignals(False)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, math.ceil(self.duration - window_s)))
        self.slider.setValue(0)
        self.slider.setEnabled(self.slider.maximum() > 0)
        self.slider.blockSignals(False)
        self.select_channel()

    def select_channel(self):
        offset = self.channel.currentData()
        if offset is None:
            return
        self.samples = np.ndarray(
            shape=(len(self.packets),), dtype="<i2", buffer=self.packets,
            offset=offset, strides=(self.packets.dtype.itemsize,),
        )
        self.show_window(self.slider.value())

    def show_window(self, position):
        end_s = min(self.duration, position + window_s)
        start_s = max(0, end_s - window_s)
        left = bisect_left(self.ticks, self.first_tick + math.ceil(start_s * self.rate))
        right = bisect_left(self.ticks, self.first_tick + math.ceil(end_s * self.rate))
        time_s = (self.ticks[left:right].astype(np.int64) - self.first_tick) / self.rate
        self.curve.setData(time_s, self.samples[left:right] * self.scale)
        self.plot.setXRange(start_s, end_s, padding=0)
        path = self.recording.currentData()
        self.status.setText(f"{path.name} | {self.rate:g} Hz | {start_s:.1f}–{end_s:.1f} s")


app = QApplication.instance()
app_created = app is None
if app_created:
    app = QApplication(sys.argv)
window = OriginalTetrodeViewer()
window.show()
if app_created:
    app.exec()
