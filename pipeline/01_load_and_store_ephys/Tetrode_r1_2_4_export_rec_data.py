# ---- Import ----
import importlib
import os
import re
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import savemat

from modules import ephys_data_io as fstore
from modules.project_config import get_path

importlib.reload(fstore)

# ---- Set base paths, date lists, and constants for data processing ----
trodesexport = Path(
    "/home/yixiao/Trodes_2-5-3_Ubuntu2004/trodesexport"
)
dir_Raw_root  = {'Rat1': get_path("Tetrode_R1_Raw_root"), 'Rat2':get_path("Tetrode_R2_Raw_root"), 'Rat4': get_path("Tetrode_R4_Raw_root")}
dir_results_base = get_path("Tetrode_R_1_2_4_root")

path_csv_SelectedChannel = os.path.join(
    dir_results_base, "Rat_HM_Ephys_R1_2_4_SelectedChannel.csv"
)
path_excel_overview_StudyDay = os.path.join(
    dir_results_base, "Rat_HM_Ephys_R1_2_4_Overview_StudyDay_Condition.xlsx"
)

path_trodesconf = {'Rat1': '/media/yixiao/DataStorage/Rat_HM_Ephys_Rat1_389236/Workspace_tethered_rat1.trodesconf',
                   'Rat2':'/media/yixiao/DataStorage/Rat_HM_Ephys_Rat2_389237/Workspace_tethered_rat2.trodesconf',
                   'Rat4': '/media/yixiao/Data2/Rat_HM_Ephys_Rat4_389239/Workspace_tethered_rat4.trodesconf'}

rats = [1,2,4]
dates_special_handels = ["20200904", "20200905"]
# on those days, the recordings are not split into presleep, maze, postsleep
sleep_periods = ["presleep", "postsleep"]

dir_raw_output = dir_results_base / "RawData"

DRY_RUN = False

def export_raw(rec_file, workspace_file, output_dir):
    """
    Export full-rate raw signals using Trodes.
    Each channel is saved separately (sortingmode=3).
    """
    rec_file = Path(rec_file)
    workspace_file = Path(workspace_file)
    output_dir = Path(output_dir)

    if not rec_file.is_file():
        print(f"[SKIP] REC file not found: {rec_file}")
        return False

    if not workspace_file.is_file():
        print(f"[SKIP] Workspace not found: {workspace_file}")
        return False

    # Skip if Raw channel files already exist for this recording.
    # Search recursively because Trodes may create a .raw subfolder.
    if output_dir.is_dir():
        existing_raw_files = list(
            output_dir.rglob(f"{rec_file.stem}.raw_nt*ch*.dat")
        )

        if existing_raw_files:
            print(
                f"[SKIP] Raw data already exists: {rec_file.name} "
                f"({len(existing_raw_files)} channel files found)"
            )
            return True

    cmd = [
        str(trodesexport),
        "-raw",
        "-rec", str(rec_file),
        "-reconfig", str(workspace_file),
        "-userawrefs", "0",
        "-sortingmode", "3",
        "-interp", "0",
        "-abortbaddata", "1",
        "-outputdirectory", str(output_dir),
    ]

    print(f"\nREC: {rec_file}")
    print(f"OUT: {output_dir}")
    print("COMMAND:", " ".join(repr(arg) for arg in cmd))

    if DRY_RUN:
        print("[DRY RUN] No files exported.")
        return True

    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"{rec_file.stem}_export.log"

    try:
        with log_file.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )

        if result.returncode == 0:
            print(f"[SUCCESS] {rec_file.name}")
            return True

        print(
            f"[FAILED] {rec_file.name}, "
            f"return code: {result.returncode}"
        )
        print(f"Check log: {log_file}")
        return False

    except OSError as exc:
        print(f"[ERROR] Could not start export: {exc}")
        return False


def find_rec_files(folder):
    """Find .rec files recursively within a folder."""
    return sorted(
        p for p in folder.rglob("*.rec")
        if p.is_file()
    )


# ---- Export recordings ----
export_results = []

for rat in rats:

    rat_name = f"Rat{rat}"
    rat_dir = Path(dir_Raw_root[rat_name])
    workspace_file = Path(path_trodesconf[rat_name])

    recording_day_condition = fstore.read_studyDay_condition(
        path_excel_overview_StudyDay,
        rat,
    )

    for sd in recording_day_condition.keys():

        sd = str(sd).strip()
        if sd.endswith(".0"):
            sd = sd[:-2]

        matching_dirs = sorted(
            folder for folder in rat_dir.iterdir()
            if folder.is_dir() and folder.name.endswith(sd)
        )

        if not matching_dirs:
            print(f"[WARNING] No directory found: {rat_name}, {sd}")
            continue

        for day_dir in matching_dirs:

            # Case 1: Special dates without sleep-period separation
            if sd in dates_special_handels:

                rec_files = find_rec_files(day_dir)

                output_dir = (
                    dir_raw_output
                    / f"{rat}"
                    / sd
                )

                for rec_file in rec_files:
                    success = export_raw(
                        rec_file,
                        workspace_file,
                        output_dir,
                    )

                    export_results.append(
                        (rat_name, sd, "special", str(rec_file), success)
                    )

            # Case 2: Regular dates with presleep / postsleep
            else:

                for period in sleep_periods:

                    matching_period_dirs = sorted(
                        folder for folder in day_dir.iterdir()
                        if folder.is_dir()
                        and folder.name.lower().endswith(period)
                    )

                    if not matching_period_dirs:
                        print(
                            f"[WARNING] No {period} folder: "
                            f"{rat_name}, {sd}"
                        )
                        continue

                    for period_dir in matching_period_dirs:

                        rec_files = find_rec_files(period_dir)

                        if not rec_files:
                            print(f"[WARNING] No .rec file in {period_dir}")
                            continue

                        output_dir = (
                            dir_raw_output
                            / f"{rat}"
                            / sd
                            / period
                        )

                        for rec_file in rec_files:
                            success = export_raw(
                                rec_file,
                                workspace_file,
                                output_dir,
                            )

                            export_results.append(
                                (rat_name, sd, period, str(rec_file), success)
                            )


# ---- Summary ----
print("\n========== EXPORT SUMMARY ==========")

for rat_name, sd, period, rec_file, success in export_results:
    status = "OK" if success else "FAILED"
    print(f"[{status}] {rat_name} | {sd} | {period} | {Path(rec_file).name}")

print(f"\nTotal export tasks: {len(export_results)}")
print(f"DRY_RUN = {DRY_RUN}")






