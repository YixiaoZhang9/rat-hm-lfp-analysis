"""
Read binary ``.dat`` files produced by Trodes ``trodesexport``.

Every exported ``.dat`` file has the same layout:

    <Start settings>
    Key: value              (text header, one item per line)
    ...
    Fields: <name type><name type>...
    <End settings>
    <binary data>           (little-endian records described by "Fields")

This module parses the header and returns the data as a NumPy structured
array, in the same spirit as SpikeGadgets' ``readTrodesExtractedDataFile.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# Trodes type names -> NumPy dtypes (little-endian)
_TYPE_MAP = {
    "int8": "<i1", "uint8": "<u1",
    "int16": "<i2", "uint16": "<u2",
    "int32": "<i4", "uint32": "<u4",
    "int64": "<i8", "uint64": "<u8",
    "single": "<f4", "float": "<f4",
    "double": "<f8",
}


def read_header(path: str | Path) -> tuple[dict[str, str], int]:
    """
    Read the text header of a Trodes ``.dat`` file.

    Returns
    -------
    header : dict
        Header items, e.g. ``{"Clockrate": "30000", "Fields": "<voltage int16>"}``.
    data_offset : int
        Byte position where the binary data starts.
    """
    header = {}
    with open(path, "rb") as f:
        first = f.readline()
        if not first.startswith(b"<Start settings>"):
            raise ValueError(f"{path}: not a Trodes export file (no <Start settings>)")
        for raw_line in f:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("<End settings>"):
                return header, f.tell()
            if ":" in line:
                key, value = line.split(":", 1)
                header[key.strip()] = value.strip()
    raise ValueError(f"{path}: no <End settings> found")


def parse_fields(fields: str) -> np.dtype:
    """
    Convert a Trodes ``Fields`` string into a NumPy dtype.

    Example: ``"<time uint32><voltage int16>"`` ->
    ``dtype([("time", "<u4"), ("voltage", "<i2")])``.
    A count suffix such as ``<waveformCh1 int16*40>`` becomes a sub-array.
    """
    items = []
    for name, type_name, count in re.findall(r"<(\w+)\s+(\w+)(?:\*(\d+))?>", fields):
        if type_name not in _TYPE_MAP:
            raise ValueError(f"Unknown Trodes type: {type_name}")
        dtype = _TYPE_MAP[type_name]
        items.append((name, dtype, (int(count),)) if count else (name, dtype))
    if not items:
        raise ValueError(f"Could not parse Fields: {fields!r}")
    return np.dtype(items)


def read_trodes_dat(path: str | Path, mmap: bool = True) -> tuple[dict[str, str], np.ndarray]:
    """
    Read a Trodes ``.dat`` export file.

    Parameters
    ----------
    path : str or Path
        File to read.
    mmap : bool
        Memory-map the data instead of loading it into RAM (recommended for
        long raw recordings).

    Returns
    -------
    header : dict
        Text header items.
    data : numpy structured array
        One record per sample; access columns by name, e.g. ``data["voltage"]``.
    """
    header, offset = read_header(path)
    dtype = parse_fields(header["Fields"])
    if mmap:
        data = np.memmap(path, dtype=dtype, mode="r", offset=offset)
    else:
        data = np.fromfile(path, dtype=dtype, offset=offset)
    return header, data


def load_raw_channel(
    channel_file: str | Path,
    timestamps_file: str | Path | None = None,
    uv_per_bit: float | None = None,
) -> dict:
    """
    Load one raw channel exported with ``trodesexport -raw``.

    Parameters
    ----------
    channel_file : path
        e.g. ``recording.raw_nt12ch2.dat``.
    timestamps_file : path, optional
        e.g. ``recording.timestamps.dat`` in the same folder. Found
        automatically if not given.
    uv_per_bit : float, optional
        Conversion from int16 to microvolts. Taken from the header
        (``Voltage_scaling``) when present; pass it explicitly otherwise.

    Returns
    -------
    dict with keys
        ``voltage_raw`` (int16), ``voltage_uv`` (float32 or None),
        ``timestamps`` (uint32 sample counter or None), ``time_s`` (float64
        seconds or None), ``fs`` (sampling rate), ``header``.
    """
    channel_file = Path(channel_file)
    header, data = read_trodes_dat(channel_file)
    voltage = np.asarray(data[data.dtype.names[0]])

    if uv_per_bit is None and "Voltage_scaling" in header:
        uv_per_bit = float(header["Voltage_scaling"])
    voltage_uv = voltage.astype(np.float32) * uv_per_bit if uv_per_bit else None

    if timestamps_file is None:
        stem = channel_file.name.split(".raw_nt")[0]
        candidates = list(channel_file.parent.glob(f"{stem}*.timestamps.dat"))
        timestamps_file = candidates[0] if len(candidates) == 1 else None

    timestamps = time_s = None
    fs = None
    if timestamps_file is not None:
        ts_header, ts_data = read_trodes_dat(timestamps_file)
        timestamps = np.asarray(ts_data[ts_data.dtype.names[0]])
        fs = float(ts_header.get("Clockrate", header.get("Clockrate", 30000)))
        if len(timestamps) != len(voltage):
            raise ValueError(
                f"Length mismatch: {len(voltage)} samples vs {len(timestamps)} timestamps"
            )
        time_s = timestamps.astype(np.float64) / fs

    return {
        "voltage_raw": voltage,
        "voltage_uv": voltage_uv,
        "timestamps": timestamps,
        "time_s": time_s,
        "fs": fs,
        "header": header,
    }


if __name__ == "__main__":
    import sys

    for file in sys.argv[1:]:
        hdr, arr = read_trodes_dat(file)
        print(f"\n{file}")
        for k, v in hdr.items():
            print(f"  {k}: {v}")
        print(f"  -> {len(arr)} records, dtype {arr.dtype}")
        print(f"  first values: {arr[:5]}")
