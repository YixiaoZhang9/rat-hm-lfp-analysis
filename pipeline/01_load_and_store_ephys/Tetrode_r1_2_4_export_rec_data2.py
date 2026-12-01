
# ============================================================
# Delete unused Trodes Raw channels
#
# Keep selected HPC and PL channels only.
# Raw filename example:
# recording.raw_nt12ch2.dat
#
# IMPORTANT:
# DRY_RUN = True  -> Preview only
# DRY_RUN = False -> Permanently delete unused Raw files
# ============================================================

import importlib
import re
from pathlib import Path

from modules import ephys_data_io as fstore
from modules.project_config import get_path

importlib.reload(fstore)


# Path

dir_results_base = Path(get_path("Tetrode_R_1_2_4_root"))

path_csv_SelectedChannel = (
    dir_results_base
    / "Rat_HM_Ephys_R1_2_4_SelectedChannel.csv"
)

path_excel_overview_StudyDay = (
    dir_results_base
    / "Rat_HM_Ephys_R1_2_4_Overview_StudyDay_Condition.xlsx"
)

dir_raw_output = dir_results_base / "RawData"

rats = [1,2,4]

dates_special_handels = {"20200904", "20200905"}

sleep_periods = ["presleep", "postsleep"]

regions = ["HPC", "PL", "EEG_Frontal", "EEG_Parietal", "EEG_Occipital"]

DRY_RUN = False



# Parse selected channels from CSV

def get_keep_channels(rat):
    """
    Get selected channels for HPC and PL.

    Expected:
        HPC -> (12, 2)
        PL  -> (30, 3)

    Tuple format:
        (nTrode, Channel)
    """

    selected_channels = {}

    for region in regions:

        result = fstore.get_selected_channel_tetrode(
            str(path_csv_SelectedChannel),
            rat,
            region
        )

        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise ValueError(
                f"Unexpected selected channel for "
                f"Rat{rat}, {region}: {result}"
            )

        ntrode, channel = result

        ntrode = int(ntrode)
        channel = int(channel)

        selected_channels[region] = (ntrode, channel)

    return selected_channels



# Extract nTrode and Channel from filename

def parse_raw_channel(filename):
    """
    Example:
        Rat1_presleep.raw_nt12ch2.dat

    Returns:
        (12, 2)

    Non-Raw files return None.
    """

    match = re.search(
        r"\.raw_nt(\d+)ch(\d+)\.dat$",
        filename,
        flags=re.IGNORECASE
    )

    if match is None:
        return None

    ntrode = int(match.group(1))
    channel = int(match.group(2))

    return ntrode, channel



# Find Raw output folders
def find_raw_directories(folder):
    """
    Find Trodes Raw output directories.

    Examples:
        recording.raw/
        recording_raw/

    Also supports Raw files saved directly in folder.
    """

    raw_dirs = []

    if not folder.is_dir():
        return raw_dirs

    # Case A: Raw files directly in this folder
    if any(
        p.is_file() and parse_raw_channel(p.name) is not None
        for p in folder.iterdir()
    ):
        raw_dirs.append(folder)

    # Case B: Raw files in a .raw or _raw subfolder
    for subfolder in sorted(folder.iterdir()):

        if not subfolder.is_dir():
            continue

        if (
            subfolder.name.lower().endswith(".raw")
            or subfolder.name.lower().endswith("_raw")
        ):
            raw_dirs.append(subfolder)

    return raw_dirs



# 5. Delete unused channels

def clean_raw_directory(raw_dir, selected_channels, dry_run=True):
    """
    Keep HPC and PL selected Raw channels.
    Delete all other recognized Raw channel .dat files.

    Safety:
    - Both target channels must exist.
    - Target channels must be unique.
    - Non-Raw files are never deleted.
    """

    keep_channels = set(selected_channels.values())

    raw_files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file()
        and parse_raw_channel(p.name) is not None
    )

    if not raw_files:
        print(f"[SKIP] No Raw channel files: {raw_dir}")
        return {
            "status": "skipped",
            "deleted": 0,
            "kept": 0
        }

    channel_to_files = {}

    for file in raw_files:

        channel_id = parse_raw_channel(file.name)

        channel_to_files.setdefault(
            channel_id, []
        ).append(file)

    # Verify all selected channels exist exactly once
    for region, channel_id in selected_channels.items():

        matches = channel_to_files.get(channel_id, [])

        if len(matches) != 1:

            print(
                f"[SKIP] {raw_dir}\n"
                f"  {region}: expected exactly one file "
                f"for {channel_id}, found {len(matches)}"
            )

            return {
                "status": "skipped",
                "deleted": 0,
                "kept": 0
            }

    files_to_keep = []
    files_to_delete = []

    for file in raw_files:

        channel_id = parse_raw_channel(file.name)

        if channel_id in keep_channels:
            files_to_keep.append(file)
        else:
            files_to_delete.append(file)

    # Additional safety checks
    if len(files_to_keep) != len(keep_channels):
        print(f"[SKIP] Unexpected number of kept files: {raw_dir}")
        return {
            "status": "skipped",
            "deleted": 0,
            "kept": 0
        }

    if len(files_to_keep) + len(files_to_delete) != len(raw_files):
        print(f"[SKIP] File classification mismatch: {raw_dir}")
        return {
            "status": "skipped",
            "deleted": 0,
            "kept": 0
        }

    # Print planned actions
    print("\n" + "=" * 70)
    print(f"RAW DIRECTORY: {raw_dir}")
    print("=" * 70)

    for region, channel_id in selected_channels.items():
        print(f"SELECTED {region}: nt{channel_id[0]}ch{channel_id[1]}")

    print("\nFILES TO KEEP:")

    for file in files_to_keep:
        print(f"  [KEEP] {file.name}")

    print(f"\nFILES TO DELETE: {len(files_to_delete)}")

    for file in files_to_delete:
        print(f"  [DELETE] {file.name}")

    # Preview only
    if dry_run:
        print("\n[DRY RUN] No files deleted.")

        return {
            "status": "dry_run",
            "deleted": 0,
            "kept": len(files_to_keep)
        }

    # Actual deletion
    deleted_count = 0

    for file in files_to_delete:
        file.unlink()
        deleted_count += 1

    print(f"\n[DONE] Deleted {deleted_count} Raw channel files.")

    return {
        "status": "completed",
        "deleted": deleted_count,
        "kept": len(files_to_keep)
    }



#  Main processing
results = []

for rat in rats:

    rat_name = f"Rat{rat}"

    rat_dir = dir_raw_output / f"{rat}"

    if not rat_dir.is_dir():
        print(f"[WARNING] Rat directory not found: {rat_dir}")
        continue

    # Read selected channels
    selected_channels = get_keep_channels(rat)

    print("\n" + "#" * 70)
    print(f"Processing {rat_name}")
    print(f"Selected channels: {selected_channels}")
    print("#" * 70)

    recording_day_condition = fstore.read_studyDay_condition(
        str(path_excel_overview_StudyDay),
        rat
    )

    for sd in recording_day_condition.keys():

        sd = str(sd).strip()

        if sd.endswith(".0"):
            sd = sd[:-2]

        matching_dirs = sorted(
            folder for folder in rat_dir.iterdir()
            if folder.is_dir()
            and folder.name.endswith(sd)
        )

        if not matching_dirs:
            print(f"[WARNING] Study day not found: {rat_name}, {sd}")
            continue

        for day_dir in matching_dirs:

            # --------------------------------------------
            # Special dates
            # --------------------------------------------
            if sd in dates_special_handels:

                raw_dirs = find_raw_directories(day_dir)

                for raw_dir in raw_dirs:

                    result = clean_raw_directory(
                        raw_dir,
                        selected_channels,
                        dry_run=DRY_RUN
                    )

                    results.append({
                        "rat": rat_name,
                        "sd": sd,
                        "period": "special",
                        "directory": str(raw_dir),
                        **result
                    })

            # --------------------------------------------
            # Regular dates: presleep / postsleep
            # --------------------------------------------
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

                        raw_dirs = find_raw_directories(period_dir)

                        for raw_dir in raw_dirs:

                            result = clean_raw_directory(
                                raw_dir,
                                selected_channels,
                                dry_run=DRY_RUN
                            )

                            results.append({
                                "rat": rat_name,
                                "sd": sd,
                                "period": period,
                                "directory": str(raw_dir),
                                **result
                            })


# ============================================================
# 7. Summary
# ============================================================

print("\n" + "=" * 70)
print("RAW CHANNEL CLEANUP SUMMARY")
print("=" * 70)

total_deleted = 0

for result in results:

    print(
        f"{result['rat']} | "
        f"{result['sd']} | "
        f"{result['period']} | "
        f"{result['status']} | "
        f"deleted={result['deleted']} | "
        f"kept={result['kept']}"
    )

    total_deleted += result["deleted"]

print("\nTotal directories processed:", len(results))
print("Total files deleted:", total_deleted)
print("DRY_RUN:", DRY_RUN)
