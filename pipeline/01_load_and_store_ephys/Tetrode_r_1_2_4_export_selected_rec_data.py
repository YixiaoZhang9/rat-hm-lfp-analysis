"""
Export selected raw channels from SpikeGadgets/Trodes ``.rec`` files.

For every recording, ``trodesexport -raw`` is run and the channels that are
not selected are deleted immediately afterwards, so the full export never
accumulates on disk. Several recordings can be exported in parallel.

Workflow
--------
1. Read the selected (nTrode, channel) pair for each brain region from a CSV.
2. Collect all ``.rec`` files for the configured rats and study days.
3. Export each ``.rec`` with ``trodesexport -raw`` (``N_WORKERS`` in parallel),
   optionally into a fast local folder (``DIR_TEMP_OUTPUT``).
4. Right after each export, delete the raw files of unselected channels and
   move the remaining files to ``DIR_RAW_OUTPUT``.

Two workspace modes are available:

* ``USE_REDUCED_WORKSPACE = False`` (default): export all channels with the
  original workspace, then delete the unselected ones.
* ``USE_REDUCED_WORKSPACE = True``: export only the selected nTrodes using a
  reduced copy of the workspace (``-reconfig``). Faster, but only valid if
  the ``.rec`` packet layout does not depend on the nTrode list, i.e.
  ``saveDisplayedChanOnly="0"`` or every hardware channel is assigned to an
  nTrode. Always validate with ``VERIFY_ONLY`` first.

Safety features
---------------
* The reduced workspace is refused when ``saveDisplayedChanOnly="1"`` and
  some hardware channels are unassigned, since removing nTrodes would then
  corrupt the export.
* A ``<rec_stem>.export_done`` marker is written only after a successful
  export, so interrupted exports are never mistaken for completed ones.
* Files are deleted only if every selected channel is found exactly once.
* ``VERIFY_ONLY`` mode (reduced workspace only) re-exports one recording that
  was previously exported with the full workspace and compares the data
  byte-by-byte.

Requirements
------------
* Trodes (tested workflow with Trodes 2.5.3, ``trodesexport``)
* Python >= 3.9
* Project helpers ``modules.ephys_data_io`` and ``modules.project_config``
  (replace with your own loaders if needed; see ``get_keep_channels`` and
  ``collect_tasks``).

Usage
-----
1. Edit the CONFIGURATION section below.
2. Run with ``DRY_RUN = True`` to preview the commands.
3. Set ``DRY_RUN = False`` to export.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from modules import ephys_data_io as fstore
from modules.project_config import get_path


# ============================================================
# CONFIGURATION
# ============================================================

# Path to the trodesexport executable.
TRODESEXPORT = Path("/home/yixiao/Trodes_2-5-3_Ubuntu2004/trodesexport")

# Root folder containing the raw .rec recordings of each rat.
DIR_RAW_ROOT = {
    "Rat1": get_path("Tetrode_R1_Raw_root"),
    "Rat2": get_path("Tetrode_R2_Raw_root"),
    "Rat4": get_path("Tetrode_R4_Raw_root"),
}

# Workspace (.trodesconf) used for recording each rat.
PATH_TRODESCONF = {'Rat1': '/media/yixiao/DataStorage/Rat_HM_Ephys_Rat1_389236/Workspace_tethered_rat1.trodesconf',
                   'Rat2':'/media/yixiao/DataStorage/Rat_HM_Ephys_Rat2_389237/Workspace_tethered_rat2.trodesconf',
                   'Rat4': '/media/yixiao/Data2/Rat_HM_Ephys_Rat4_389239/Workspace_tethered_rat4.trodesconf'}

DIR_RESULTS_BASE = Path(get_path("Tetrode_R_1_2_4_root"))
PATH_CSV_SELECTED_CHANNEL = DIR_RESULTS_BASE / "Rat_HM_Ephys_R1_2_4_SelectedChannel.csv"
PATH_EXCEL_STUDY_DAY = DIR_RESULTS_BASE / "Rat_HM_Ephys_R1_2_4_Overview_StudyDay_Condition.xlsx"
DIR_RAW_OUTPUT = DIR_RESULTS_BASE / "RawData"

# Optional fast local folder (e.g. on an internal SSD) used as trodesexport
# output. Writing ~100 channel files at once to a USB hard drive is extremely
# slow; here only the few selected files are moved to DIR_RAW_OUTPUT.
# Needs free space of about N_WORKERS x the size of the largest .rec file.
# Set to None to export directly into DIR_RAW_OUTPUT.
DIR_TEMP_OUTPUT = Path("/home/yixiao/Downloads/tetrode_data_tmp")

RATS = [1,2, 4]
REGIONS = ["HPC", "PL", "EEG_Frontal", "EEG_Parietal", "EEG_Occipital"]

# On these dates the recordings are not split into presleep / maze / postsleep.
SPECIAL_DATES = {"20200904", "20200905"}
SLEEP_PERIODS = ["presleep", "postsleep"]
EXTRA_SLEEP_PERIODS_BY_DATE = {"20201116": ["postsleep_2"]}

# Export with a reduced workspace (only selected nTrodes) instead of the
# original one. Not possible when saveDisplayedChanOnly="1" and some hardware
# channels are unassigned. When False, all channels are exported with the
# original workspace and the unselected ones are deleted right after each
# export.
USE_REDUCED_WORKSPACE = False

# Keep the reference nTrodes of the selected nTrodes in the reduced workspace.
# Removing a referenced nTrode may cause Trodes to reject the workspace.
# Raw export with "-userawrefs 0" does not apply references, so False usually
# works as well; test it on a single file first.
KEEP_REFERENCE_NTRODES = True

# After export, delete the unselected channels of each exported nTrode.
PRUNE_UNSELECTED_CHANNELS = True

# Number of .rec files exported in parallel. Export is disk-bound: start with
# 1; try 2 only if the source and temporary disks are not fully busy.
N_WORKERS = 1

# Treat existing .dat files without an ".export_done" marker (e.g. created by
# an older script) as complete. Only enable after checking them manually.
TRUST_EXISTING_WITHOUT_MARKER = True

# Verification mode: re-export one recording that was previously exported
# with the full workspace and compare the data byte-by-byte.
VERIFY_ONLY = False
VERIFY_REC = None           # e.g. Path("/path/to/recording.rec")
VERIFY_EXISTING_DIR = None  # directory holding the previous full export
VERIFY_RAT = 1

# Preview only: print commands, do not export or delete anything.
DRY_RUN = False

# Common trodesexport options for raw export (one file per channel).
TRODESEXPORT_RAW_OPTIONS = [
    "-raw",
    "-userawrefs", "0",
    "-sortingmode", "3",
    "-interp", "0",
    "-abortbaddata", "1",
]

RAW_FILE_PATTERN = re.compile(r"\.raw_nt(\d+)ch(\d+)\.dat$", re.IGNORECASE)


# ============================================================
# Channel selection
# ============================================================

def get_keep_channels(rat: int) -> dict[str, tuple[int, int]]:
    """Return the selected channel of each region as ``{region: (nTrode, channel)}``."""
    selected = {}
    for region in REGIONS:
        result = fstore.get_selected_channel_tetrode(
            str(PATH_CSV_SELECTED_CHANNEL), rat, region
        )
        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise ValueError(f"Unexpected selected channel for Rat{rat}, {region}: {result}")
        selected[region] = (int(result[0]), int(result[1]))
    return selected


# ============================================================
# Reduced workspace
# ============================================================

def build_reduced_workspace(
    src: Path,
    dst: Path,
    keep_ntrodes: set[int],
    keep_refs: bool = True,
) -> list[str]:
    """
    Write a copy of a ``.trodesconf`` that keeps only the given nTrodes.

    Only ``<SpikeNTrode>`` elements in ``<SpikeConfiguration>`` are removed;
    all hardware settings are preserved so the workspace still matches the
    ``.rec`` file.

    Parameters
    ----------
    src : Path
        Original workspace used for recording.
    dst : Path
        Output path of the reduced workspace.
    keep_ntrodes : set of int
        nTrode IDs to keep.
    keep_refs : bool
        Also keep the reference nTrode (``refNTrodeID``) of each kept nTrode.

    Returns
    -------
    list of str
        IDs of the nTrodes kept in the reduced workspace, sorted numerically.

    Raises
    ------
    RuntimeError
        If the workspace saves only displayed channels
        (``saveDisplayedChanOnly="1"``).
    ValueError
        If a requested nTrode is not present in the workspace.
    """
    tree = ET.parse(src)
    root = tree.getroot()

    spike_conf = root.find(".//SpikeConfiguration")
    if spike_conf is None:
        raise ValueError(f"No <SpikeConfiguration> found in {src}")

    ntrodes = spike_conf.findall("SpikeNTrode")

    # With saveDisplayedChanOnly="1", the .rec packets contain only channels
    # assigned to nTrodes, so removing nTrodes would change the expected
    # packet layout and produce wrong data. The only exception is when every
    # hardware channel is assigned to an nTrode: the .rec then contains all
    # channels, and the flag can be switched off in the reduced workspace.
    global_conf = root.find(".//GlobalConfiguration")
    if global_conf is not None and global_conf.get("saveDisplayedChanOnly", "0").strip() == "1":
        hw_conf = root.find(".//HardwareConfiguration")
        n_hw = int(hw_conf.get("numChannels")) if hw_conf is not None else -1
        hw_chans = [
            int(ch.get("hwChan"))
            for nt in ntrodes
            for ch in nt.findall("SpikeChannel")
            if ch.get("hwChan") is not None
        ]
        all_assigned = (
            len(hw_chans) == n_hw
            and sorted(hw_chans) == list(range(n_hw))
        )
        if not all_assigned:
            raise RuntimeError(
                f"{src}: saveDisplayedChanOnly=1 and only {len(set(hw_chans))} of "
                f"{n_hw} hardware channels are assigned to nTrodes. A reduced "
                f"workspace would change the packet layout; export with the full "
                f"workspace instead."
            )
        print(
            f"[INFO] {src.name if hasattr(src, 'name') else src}: "
            f"saveDisplayedChanOnly=1, but all {n_hw} hardware channels are "
            f"assigned. Setting saveDisplayedChanOnly=0 in the reduced workspace. "
            f"Run VERIFY_ONLY mode before batch export."
        )
        global_conf.set("saveDisplayedChanOnly", "0")
    all_ids = {nt.get("id") for nt in ntrodes}

    keep = {str(n) for n in keep_ntrodes}
    missing = keep - all_ids
    if missing:
        raise ValueError(f"nTrode(s) {sorted(missing, key=int)} not found in {src}")

    if keep_refs:
        for nt in ntrodes:
            if nt.get("id") in keep:
                ref_id = nt.get("refNTrodeID")
                if ref_id and ref_id in all_ids:
                    keep.add(ref_id)

    for nt in ntrodes:
        if nt.get("id") not in keep:
            spike_conf.remove(nt)

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="utf-8", xml_declaration=True)

    return sorted(keep, key=int)


# ============================================================
# Raw file helpers
# ============================================================

def parse_raw_channel(filename: str) -> tuple[int, int] | None:
    """
    Extract ``(nTrode, channel)`` from a Trodes raw file name.

    Example: ``recording.raw_nt12ch2.dat`` -> ``(12, 2)``.
    Returns ``None`` for files that are not raw channel files.
    """
    match = RAW_FILE_PATTERN.search(filename)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def find_raw_files(output_dir: Path, rec_stem: str) -> list[Path]:
    """Find all raw channel files of one recording (searched recursively)."""
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return []
    return [
        p for p in output_dir.rglob(f"{rec_stem}.raw_nt*ch*.dat")
        if parse_raw_channel(p.name) is not None
    ]


def prune_channels(
    rec_stem: str,
    output_dir: Path,
    selected_channels: dict[str, tuple[int, int]],
) -> int:
    """
    Delete the raw channel files of one recording that are not selected.

    Nothing is deleted unless every selected channel is found exactly once.

    Returns
    -------
    int
        Number of files deleted (0 in dry-run mode).
    """
    keep = set(selected_channels.values())
    raw_files = find_raw_files(output_dir, rec_stem)
    found = [parse_raw_channel(p.name) for p in raw_files]

    for region, channel_id in selected_channels.items():
        n_found = found.count(channel_id)
        if n_found != 1:
            print(f"[PRUNE SKIP] {rec_stem}: {region} {channel_id} found {n_found} time(s)")
            return 0

    to_delete = [p for p in raw_files if parse_raw_channel(p.name) not in keep]

    if DRY_RUN:
        print(f"[DRY RUN] Would delete {len(to_delete)} file(s) for {rec_stem}")
        return 0

    for path in to_delete:
        path.unlink()
    return len(to_delete)


def read_dat_payload(path: Path) -> bytes:
    """Return the binary data of a Trodes ``.dat`` file, without its text header."""
    data = Path(path).read_bytes()
    marker = b"<End settings>"
    pos = data.find(marker)
    if pos < 0:
        raise ValueError(f"No '<End settings>' header found in {path}")
    return data[data.find(b"\n", pos) + 1:]


def find_rec_files(folder: Path) -> list[Path]:
    """Find ``.rec`` files recursively within a folder."""
    return sorted(p for p in Path(folder).rglob("*.rec") if p.is_file())


def build_export_command(rec_file: Path, workspace: Path, output_dir: Path) -> list[str]:
    """Build the trodesexport command line for a raw export."""
    return [
        str(TRODESEXPORT),
        *TRODESEXPORT_RAW_OPTIONS,
        "-rec", str(rec_file),
        "-reconfig", str(workspace),
        "-outputdirectory", str(output_dir),
    ]


# ============================================================
# Export
# ============================================================

def _remove_recording_outputs(folder: Path, rec_stem: str) -> None:
    """Delete all files of one recording in a (temporary) folder."""
    folder = Path(folder)
    if not folder.is_dir():
        return
    for path in folder.rglob(f"{rec_stem}*"):
        if path.is_file():
            path.unlink()
    for path in sorted(folder.rglob(f"{rec_stem}*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def _move_recording_outputs(src_dir: Path, dst_dir: Path, rec_stem: str) -> int:
    """
    Move the remaining files of one recording from ``src_dir`` to ``dst_dir``,
    keeping the relative folder structure (e.g. ``<rec_stem>.raw/``).

    Returns the number of files moved.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    files = sorted(p for p in src_dir.rglob(f"{rec_stem}*") if p.is_file())
    for src in files:
        dst = dst_dir / src.relative_to(src_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".partial")
        shutil.copyfile(src, tmp)  # copy first, then rename: no half-written files
        tmp.replace(dst)
        src.unlink()
    _remove_recording_outputs(src_dir, rec_stem)  # clean up empty folders
    return len(files)


def export_raw(
    rec_file: Path,
    workspace_file: Path,
    output_dir: Path,
    selected_channels: dict[str, tuple[int, int]],
) -> bool:
    """
    Export the raw data of one ``.rec`` file and prune unselected channels.

    If ``DIR_TEMP_OUTPUT`` is set, trodesexport writes to that (fast, local)
    folder; after pruning, only the selected channel files and the export
    log are moved to ``output_dir``.

    Returns
    -------
    bool
        True if the export (or skip) succeeded, False otherwise.
    """
    rec_file = Path(rec_file)
    output_dir = Path(output_dir)
    rec_stem = rec_file.stem

    if not rec_file.is_file():
        print(f"[SKIP] REC file not found: {rec_file}")
        return False

    # Written only after a successful export. Checking for existing .dat files
    # alone is unreliable: an interrupted export also leaves .dat files behind.
    done_marker = output_dir / f"{rec_stem}.export_done"
    existing = find_raw_files(output_dir, rec_stem)

    if done_marker.is_file():
        print(f"[SKIP] Already exported: {rec_file.name}")
        return True

    if existing and not TRUST_EXISTING_WITHOUT_MARKER:
        print(
            f"[CHECK] {rec_file.name}: {len(existing)} .dat file(s) exist but no "
            f"{done_marker.name}. This may be an older complete export or an "
            f"interrupted one. Check the log, then set "
            f"TRUST_EXISTING_WITHOUT_MARKER = True if the files are complete, "
            f"or delete them to export again."
        )
        return False

    if existing:
        print(f"[SKIP] Existing raw data trusted: {rec_file.name} ({len(existing)} files)")
        if PRUNE_UNSELECTED_CHANNELS:
            n_deleted = prune_channels(rec_stem, output_dir, selected_channels)
            if n_deleted:
                print(f"[PRUNED] {rec_file.name}: deleted {n_deleted} unselected file(s)")
        return True

    # Folder trodesexport writes into: a temporary local folder if configured.
    if DIR_TEMP_OUTPUT is not None:
        work_dir = Path(DIR_TEMP_OUTPUT) / output_dir.relative_to(DIR_RAW_OUTPUT)
    else:
        work_dir = output_dir

    cmd = build_export_command(rec_file, workspace_file, work_dir)
    print(f"\nREC: {rec_file}\nTMP: {work_dir}\nOUT: {output_dir}")
    print("COMMAND:", " ".join(repr(arg) for arg in cmd))

    if DRY_RUN:
        return True

    if work_dir != output_dir:
        _remove_recording_outputs(work_dir, rec_stem)  # leftovers of an interrupted run
    work_dir.mkdir(parents=True, exist_ok=True)
    log_file = work_dir / f"{rec_stem}_export.log"

    try:
        with log_file.open("w", encoding="utf-8") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    except OSError as exc:
        print(f"[ERROR] Could not start trodesexport: {exc}")
        return False

    if result.returncode != 0:
        print(f"[FAILED] {rec_file.name}, return code {result.returncode}. See {log_file}")
        return False

    if PRUNE_UNSELECTED_CHANNELS:
        n_deleted = prune_channels(rec_stem, work_dir, selected_channels)
        print(f"[PRUNED] {rec_file.name}: deleted {n_deleted} unselected channel file(s)")
        if n_deleted == 0:
            print(f"[FAILED] {rec_file.name}: pruning skipped, files left in {work_dir}")
            return False

    if work_dir != output_dir:
        n_moved = _move_recording_outputs(work_dir, output_dir, rec_stem)
        print(f"[MOVED] {rec_file.name}: {n_moved} file(s) -> {output_dir}")

    done_marker.parent.mkdir(parents=True, exist_ok=True)
    done_marker.touch()
    print(f"[SUCCESS] {rec_file.name}")
    return True


# ============================================================
# Verification
# ============================================================

def verify(rec_file: Path, existing_dir: Path, rat: int) -> bool:
    """
    Check that the reduced export matches a previous full export.

    The recording is exported with the reduced workspace into
    ``<DIR_RAW_OUTPUT>/_verify/<rec_stem>`` and the data of every selected
    channel is compared byte-by-byte (text headers are ignored).

    Returns
    -------
    bool
        True if all selected channels are identical.
    """
    rec_file = Path(rec_file)
    existing_dir = Path(existing_dir)
    rat_name = f"Rat{rat}"

    selected = get_keep_channels(rat)
    keep_ntrodes = {ntrode for ntrode, _ in selected.values()}
    workspace = DIR_RAW_OUTPUT / f"Workspace_reduced_{rat_name}.trodesconf"
    kept_ids = build_reduced_workspace(
        PATH_TRODESCONF[rat_name], workspace, keep_ntrodes, keep_refs=KEEP_REFERENCE_NTRODES
    )
    print(f"Reduced workspace nTrodes: {kept_ids}")

    out_dir = DIR_RAW_OUTPUT / "_verify" / rec_file.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_export_command(rec_file, workspace, out_dir)
    print("COMMAND:", " ".join(repr(arg) for arg in cmd))

    log_file = out_dir / "verify_export.log"
    with log_file.open("w", encoding="utf-8") as log:
        return_code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    if return_code != 0:
        print(f"[VERIFY FAILED] trodesexport return code {return_code}. See {log_file}")
        return False

    all_identical = True
    for region, (ntrode, channel) in selected.items():
        name = f"{rec_file.stem}.raw_nt{ntrode}ch{channel}.dat"
        new_files = list(out_dir.rglob(name))
        old_files = list(existing_dir.rglob(name))

        if len(new_files) != 1 or len(old_files) != 1:
            print(f"[VERIFY] {region} {name}: found new={len(new_files)}, old={len(old_files)}")
            all_identical = False
            continue

        new_data = read_dat_payload(new_files[0])
        old_data = read_dat_payload(old_files[0])
        identical = new_data == old_data
        all_identical &= identical
        print(
            f"[VERIFY] {region:14s} {name}: "
            f"{'IDENTICAL' if identical else 'DIFFERENT'} "
            f"({len(new_data)} vs {len(old_data)} bytes)"
        )

    if all_identical:
        print("\n[VERIFY] RESULT: PASS - the reduced export can be used.")
    else:
        print("\n[VERIFY] RESULT: FAIL - do not use the reduced export.")
    return all_identical


# ============================================================
# Batch processing
# ============================================================

def normalize_study_day(value) -> str:
    """Convert a study-day key (e.g. ``20200910.0``) to ``"20200910"``."""
    sd = str(value).strip()
    return sd[:-2] if sd.endswith(".0") else sd


def collect_tasks() -> list[tuple]:
    """
    Build the list of export tasks for all rats and study days.

    Each task is ``(rat_name, study_day, period, rec_file, workspace,
    output_dir, selected_channels)``.
    """
    tasks = []

    for rat in RATS:
        rat_name = f"Rat{rat}"
        rat_dir = Path(DIR_RAW_ROOT[rat_name])

        selected_channels = get_keep_channels(rat)
        print(f"{rat_name} selected channels: {selected_channels}")

        if USE_REDUCED_WORKSPACE:
            keep_ntrodes = {ntrode for ntrode, _ in selected_channels.values()}
            workspace = DIR_RAW_OUTPUT / f"Workspace_reduced_{rat_name}.trodesconf"
            kept_ids = build_reduced_workspace(
                PATH_TRODESCONF[rat_name], workspace, keep_ntrodes,
                keep_refs=KEEP_REFERENCE_NTRODES,
            )
            print(f"{rat_name} reduced workspace nTrodes: {kept_ids} -> {workspace}")
        else:
            workspace = Path(PATH_TRODESCONF[rat_name])
            if not workspace.is_file():
                raise FileNotFoundError(f"Workspace not found: {workspace}")
            print(f"{rat_name} workspace (all channels): {workspace}")

        study_days = fstore.read_studyDay_condition(str(PATH_EXCEL_STUDY_DAY), rat)

        for sd_key in study_days.keys():
            sd = normalize_study_day(sd_key)

            day_dirs = sorted(
                d for d in rat_dir.iterdir() if d.is_dir() and d.name.endswith(sd)
            )
            if not day_dirs:
                print(f"[WARNING] No directory found: {rat_name}, {sd}")
                continue

            for day_dir in day_dirs:

                # Special dates: recordings are not split into sleep periods.
                if sd in SPECIAL_DATES:
                    out_dir = DIR_RAW_OUTPUT / str(rat) / sd
                    for rec in find_rec_files(day_dir):
                        tasks.append(
                            (rat_name, sd, "special", rec, workspace, out_dir, selected_channels)
                        )
                    continue

                # Some dates have an additional post-sleep folder.
                for period in SLEEP_PERIODS + EXTRA_SLEEP_PERIODS_BY_DATE.get(sd, []):
                    period_dirs = sorted(
                        d for d in day_dir.iterdir()
                        if d.is_dir() and d.name.lower().endswith(period)
                    )
                    if not period_dirs:
                        print(f"[WARNING] No {period} folder: {rat_name}, {sd}")
                        continue

                    for period_dir in period_dirs:
                        recs = find_rec_files(period_dir)
                        if not recs:
                            print(f"[WARNING] No .rec file in {period_dir}")
                            continue

                        out_dir = DIR_RAW_OUTPUT / str(rat) / sd / period
                        for rec in recs:
                            tasks.append(
                                (rat_name, sd, period, rec, workspace, out_dir, selected_channels)
                            )

    return tasks


def run_all() -> None:
    """Export all recordings, optionally in parallel, and print a summary."""
    tasks = collect_tasks()
    results = []

    # When one export finishes, its worker immediately starts the next queued
    # task, so N_WORKERS exports are always running until the queue is empty.
    pool = ThreadPoolExecutor(max_workers=N_WORKERS)
    futures = {
        pool.submit(export_raw, rec, workspace, out_dir, selected): (rat_name, sd, period, rec)
        for rat_name, sd, period, rec, workspace, out_dir, selected in tasks
    }
    try:
        for future in as_completed(futures):
            rat_name, sd, period, rec = futures[future]
            try:
                success = future.result()
            except Exception as exc:  # report and continue with other files
                print(f"[ERROR] {rec}: {exc}")
                success = False
            results.append((rat_name, sd, period, str(rec), success))
    except KeyboardInterrupt:
        # Ctrl+C also stops the running trodesexport processes (same process
        # group). Cancel queued tasks so that no new export is started.
        print("\n[INTERRUPTED] Cancelling queued exports. Interrupted recordings "
              "have no .export_done marker and will be reported as [CHECK] next time.")
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)

    print("\n========== EXPORT SUMMARY ==========")
    for rat_name, sd, period, rec, success in sorted(results):
        status = "OK" if success else "FAILED"
        print(f"[{status}] {rat_name} | {sd} | {period} | {Path(rec).name}")

    n_failed = sum(not r[-1] for r in results)
    print(f"\nTotal export tasks: {len(results)}, failed or to check: {n_failed}")
    print(f"DRY_RUN = {DRY_RUN}")


# ============================================================
# Main
# ============================================================

def main() -> None:
    if VERIFY_ONLY:
        if not USE_REDUCED_WORKSPACE:
            raise ValueError("VERIFY_ONLY only applies when USE_REDUCED_WORKSPACE is True.")
        if VERIFY_REC is None or VERIFY_EXISTING_DIR is None:
            raise ValueError("VERIFY_ONLY is True: set VERIFY_REC and VERIFY_EXISTING_DIR.")
        verify(VERIFY_REC, VERIFY_EXISTING_DIR, VERIFY_RAT)
    else:
        run_all()


if __name__ == "__main__":
    main()
