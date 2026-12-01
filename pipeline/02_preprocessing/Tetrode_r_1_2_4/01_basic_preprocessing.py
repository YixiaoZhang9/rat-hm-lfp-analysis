# ---- Import ----
import os
from pathlib import Path

import numpy as np
from scipy.io import savemat

from modules import ephys_data_io as fstore
from modules import ephys_preprocessing as processing
from modules.project_config import get_path
from modules.read_trodes_dat import read_trodes_dat

"""
This script performs the following preprocessing steps on the raw data
exported with trodesexport (-raw):

1) find the raw file of the selected channel of each region (HPC, PL)
   according to the SelectedChannel csv

2) convert the int to voltage: voltage_uv = data_int16 * 0.195
   (the factor is read from the file header "Voltage_scaling" if present)

3) fill the dropped samples (exported with -interp 0) by linear interpolation,
   so that the sample index matches the recording time

4) downsample the data from 30000Hz to 1000Hz

5) remove power line artifacts

6) Cut the data into 60 min of presleep and 240 min of postsleep.
   On normal days, presleep and postsleep are recorded separately.
   On special days, both periods are in one continuous recording:
       0-60 min: presleep
       60-90 min: training (excluded)
       90-330 min: postsleep

7) save the processed results to the designated results directory

Each recording is processed separately (no merging).
Sleep scoring is not processed in this script.
"""

# ---- Set base paths, date lists, and constants for data processing ----
dir_results_base = Path(get_path("Tetrode_R_1_2_4_root"))
path_csv_selected_channel = dir_results_base / "Rat_HM_Ephys_R1_2_4_SelectedChannel.csv"
dir_raw_data = dir_results_base / "RawData"
dir_R1_2_4_Preprec_withartifacts = dir_results_base / "Preprec_withartifacts"

dates_special_handels = ["20200904", "20200905"]
# on those days, presleep and postsleep are in one recording (~6 h)

rats = [1, 2, 4]
regions = ["HPC", "PL"]
sleep_periods = ["presleep", "postsleep"]
fs = 30000  # sampling frequency is 30000Hz
ds_fs = 1000  # target sample frequency

# (start, end) of each sleep period within a recording, in minutes
period_window_min = {"presleep": (0, 60), "postsleep": (0, 240)}
period_window_min_special = {"presleep": (0, 60), "postsleep": (90, 330)}

Powerline_freq = [50, 100, 150, 200, 250, 300, 350, 400, 450]

uv_per_bit_default = 0.195  # used if the file header has no "Voltage_scaling"
# a timestamp that does not increase, or jumps forward by more than this (s),
# marks corrupted data: only the data before it are used
max_gap_s = 1.0
edge_margin_s = 10  # extra data (s) processed after the cut point, avoids filter edge effects
overwrite = False  # skip recordings whose output files already exist


# ---- Load one raw channel: int16 -> uV, fill dropped samples ----
def load_raw_signal(channel_file, max_samples):
    """
    Load the first max_samples (in time) of one raw channel as microvolts.
    Dropped samples are filled by linear interpolation.

    Returns
    -------
    data_uv : float32 array at fs
    gaps : list of [start_s, duration_s], relative to the recording start
    """
    header, data = read_trodes_dat(channel_file)

    rec_name = channel_file.name.split(".raw_nt")[0]
    path_timestamps = channel_file.parent / f"{rec_name}.timestamps.dat"
    _, ts_data = read_trodes_dat(path_timestamps)

    raw = data[data.dtype.names[0]]
    ts = np.asarray(ts_data[ts_data.dtype.names[0]]).astype(np.int64)
    if len(ts) != len(raw):
        raise ValueError(f"{channel_file}: {len(raw)} samples vs {len(ts)} timestamps")

    uv_per_bit = float(header.get("Voltage_scaling", uv_per_bit_default))

    # position of each stored sample on a continuous sample axis.
    # Only the first max_samples + 1 stored samples can fall inside the
    # requested time range, so only those are checked.
    idx = ts[:max_samples + 1] - ts[0]

    # stop at the first invalid timestamp (corrupted data from there on)
    corrupted_from_s = np.nan
    steps = np.diff(idx)
    invalid = np.nonzero((steps <= 0) | (steps > max_gap_s * fs))[0]
    if len(invalid) > 0:
        n_valid = int(invalid[0]) + 1
        idx = idx[:n_valid]
        corrupted_from_s = (idx[-1] + 1) / fs
        print(f"    [WARNING] {channel_file.name}: invalid timestamps from "
              f"{corrupted_from_s / 60:.2f} min on, only the data before are used")

    # keep only the samples that are needed
    n_keep = int(np.searchsorted(idx, max_samples, side="left"))
    idx = idx[:n_keep]
    values = np.asarray(raw[:n_keep], dtype=np.float32) * uv_per_bit
    n_full = int(idx[-1]) + 1
    if n_full == len(idx):  # no dropped samples
        return values, [], corrupted_from_s
    # fill the gaps by linear interpolation between the neighbouring samples
    data_uv = np.empty(n_full, dtype=np.float32)
    data_uv[idx] = values
    gaps = []
    for j in np.nonzero(np.diff(idx) > 1)[0]:
        left, right = int(idx[j]), int(idx[j + 1])
        n_missing = right - left - 1
        data_uv[left + 1:right] = np.linspace(
            values[j], values[j + 1], n_missing + 2, dtype=np.float32
        )[1:-1]
        gaps.append([(left + 1) / fs, n_missing / fs])

    print(f"    {len(gaps)} gap(s) filled, {sum(g[1] for g in gaps):.3f} s in total")
    return data_uv, gaps, corrupted_from_s


# -------------------------------Preprocesing--------------------------------------
failed = []

for rat in rats:  # for rat in [rats[0]]   rat in rats
    dir_raw_perrat = dir_raw_data / str(rat)
    folders_SD = sorted(
        name
        for name in os.listdir(dir_raw_perrat)
        if os.path.isdir(dir_raw_perrat / name)
    )

    for region in regions:  # for region in [regions[0]]  region in regions
        # selected channel of this region, e.g. HPC -> (12, 2)
        ntrode, channel = fstore.get_selected_channel_tetrode(
            str(path_csv_selected_channel), rat, region
        )
        ntrode, channel = int(ntrode), int(channel)
        print(f"\n##### Rat{rat} | {region} | nt{ntrode}ch{channel} #####")

        for studyday in folders_SD:  # for studyday in [folders_SD[0]] studyday in folders_SD

            # folders to search, and which sleep periods to cut from their recordings
            if studyday in dates_special_handels:
                # One continuous recording:
                # 0-60 min: presleep
                # 60-90 min: training (excluded)
                # 90-330 min: postsleep
                search_list = [
                    (dir_raw_perrat / studyday, period_window_min_special)
                ]
            else:
                search_list = [
                    (dir_raw_perrat / studyday / sleep_period,
                     {sleep_period: period_window_min[sleep_period]})
                    for sleep_period in sleep_periods
                ]

            for dir_search, windows in search_list:  # for dir_search, windows in [search_list[0]]
                if not dir_search.is_dir():
                    print(f"[WARNING] Folder not found: {dir_search}")
                    continue

                # find the raw file of the selected channel (one file per recording)
                matched_files = sorted(dir_search.rglob(f"*.raw_nt{ntrode}ch{channel}.dat"))
                if not matched_files:
                    print(f"[WARNING] No nt{ntrode}ch{channel} file in {dir_search}")
                    continue
                if len(matched_files) > 1:
                    print(f"[WARNING] {len(matched_files)} recordings in {dir_search}, "
                          f"each is processed separately")

                for channel_file in matched_files:  # for channel_file in [matched_files[0]]
                    rec_name = channel_file.name.split(".raw_nt")[0]

                    save_paths = {
                        sleep_period: dir_R1_2_4_Preprec_withartifacts
                        / region / str(rat) / studyday / sleep_period / f"nt{ntrode}ch{channel}.mat"
                        for sleep_period in windows
                    }
                    if not overwrite and all(p.is_file() for p in save_paths.values()):
                        print(f"[SKIP] Already processed: {studyday} {rec_name}")
                        continue

                    # amount of raw data needed (+ margin for filter edges)
                    total_min = max(end for _, end in windows.values())
                    max_samples = int((total_min * 60 + edge_margin_s) * fs)
                    print(f"[{studyday}] {rec_name}: first {total_min} min")

                    try:
                        # load the raw data in uV and fill the dropped samples
                        data_uv, gaps, corrupted_from_s = load_raw_signal(channel_file, max_samples)

                        # downsampling the data
                        # (data_uv is 1-D; reshape here if the function needs 2-D)
                        data_ds = processing.downsampling(
                            data_uv, fs, ds_fs, plot_response=False
                        )
                        del data_uv

                        # remove powerline artifacts
                        data_filtered = processing.powerline_filter(
                            data_ds,
                            ds_fs,
                            Powerline_freq,
                            Method="Adaptive_RLS",
                            plot_data=False,
                        )
                        data_filtered = np.asarray(data_filtered).squeeze()

                    except Exception as exc:
                        print(f"[ERROR] Rat{rat} {region} {studyday} {rec_name}: {exc}")
                        failed.append((rat, region, studyday, rec_name, str(exc)))
                        continue

                    # cut and save each sleep period
                    for sleep_period, (start_min, end_min) in windows.items():
                        start = int(start_min * 60 * ds_fs)
                        end = int(end_min * 60 * ds_fs)
                        cut_data = data_filtered[start:end]

                        if len(cut_data) == 0:
                            print(f"    [SKIP] No valid data for {sleep_period} "
                                  f"in Rat{rat} {studyday} {rec_name}")
                            continue

                        duration_min = len(cut_data) / ds_fs / 60
                        if duration_min < end_min - start_min:
                            print(f"    The duration of {sleep_period} in Rat{rat} {studyday} "
                                  f"{rec_name} is {duration_min:.1f} min, "
                                  f"shorter than {end_min - start_min} min.")

                        # gaps inside this part, relative to its start
                        start_s = start_min * 60
                        end_s = start_s + duration_min * 60
                        gaps_here = [
                            [g0 - start_s, dur] for g0, dur in gaps if start_s <= g0 < end_s
                        ]

                        # save the downsampled and cutted data
                        save_path = save_paths[sleep_period]
                        os.makedirs(save_path.parent, exist_ok=True)
                        savemat(
                            save_path,
                            {
                                "data": cut_data,
                                "fs": ds_fs,
                                "ntrode": ntrode,
                                "channel": channel,
                                "source": rec_name,
                                "start_s": start_s,
                                "gaps_s": np.array(gaps_here) if gaps_here else np.zeros((0, 2)),
                                "corrupted_from_s": corrupted_from_s,
                            },
                        )
                        print(f"    saved {sleep_period}: {duration_min:.1f} min -> {save_path}")


# ---- Summary ----
print("\n========== FAILED ==========" if failed else "\nAll recordings processed.")
for item in failed:
    print(item)
