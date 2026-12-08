"""Reduce artifacts in the Tetrode Rat 1, 2, and 4 preprocessed signals."""

from pathlib import Path
from tempfile import TemporaryDirectory

from scipy.io import loadmat, savemat

from modules import ephys_preprocessing as processing
from modules.project_config import get_path


# ---- Set paths and processing options ----
dir_results_base = get_path("Tetrode_R_1_2_4_root")
dir_R1_2_4_Preprec_withartifacts = dir_results_base / "Preprec_withartifacts"
dir_R1_2_4_PreprocessedData = dir_results_base / "PreprocessedData"

rats = [1, 2, 4]
regions = ["HPC", "PL"]
sleep_periods = ["presleep", "postsleep"]
ds_fs = 1000  # downsampled frequency
plot_data = False

if plot_data:
    from PyQt5.QtWidgets import QApplication

    from modules.ephys_signal_view import SignalPlotViewer

    app = QApplication.instance() or QApplication([])


# ---- Reduce artifacts in each signal and save the result ----
for rat in rats:
    for region in regions:
        dir_per_rat = dir_R1_2_4_Preprec_withartifacts / region / str(rat)
        if not dir_per_rat.is_dir():
            print(f"[WARNING] Signal folder missing: {dir_per_rat}")
            continue

        for dir_studyday in sorted(path for path in dir_per_rat.iterdir() if path.is_dir()):
            for sleep_period in sleep_periods:
                dir_trial = dir_studyday / sleep_period
                for path in sorted(dir_trial.rglob("*.mat")):
                    try:
                        trial_data = loadmat(path)
                        data = trial_data["data"]
                        signal = data.squeeze()
                        if signal.ndim != 1 or not signal.size:
                            raise ValueError("expected a nonempty signal vector")
                        if "fs" in trial_data and trial_data["fs"].item() != ds_fs:
                            raise ValueError(f"expected a {ds_fs} Hz signal")

                        clean_signal = processing.artifact_removal_wavelet(signal)
                        trial_data["data"] = clean_signal.reshape(data.shape)

                        relative_path = path.relative_to(dir_R1_2_4_Preprec_withartifacts)
                        save_path = dir_R1_2_4_PreprocessedData / relative_path
                        save_path.parent.mkdir(parents=True, exist_ok=True)
                        with TemporaryDirectory(dir=save_path.parent) as temp_dir:
                            temp_path = Path(temp_dir) / save_path.name
                            savemat(temp_path, trial_data)
                            temp_path.replace(save_path)
                        print(f"[SAVED] {save_path}")
                    except (OSError, KeyError, ValueError, NotImplementedError) as exc:
                        print(f"[ERROR] {path}: {exc}")
                        continue

                    if plot_data:
                        data_dict = {
                            "Signal before artifact reduction": signal,
                            "Signal after artifact reduction": clean_signal,
                        }
                        window = SignalPlotViewer(data_dict, ds_fs, window_sec=5)
                        window.show()
                        app.exec()
