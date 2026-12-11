# imcoh.py
# Continuous delta-band imaginary coherence (ImCoh) between PL, RSC and HPC.
#
# Reads the already preprocessed broadband LFP (PreprocessedData, 30-min trial
# files), the sleep scoring (Scoring/*eegstates.mat, one state per second) and
# the stored artifact intervals (Artifact_detection_results). No filtering and no
# re-preprocessing is done here. Epochs are cut inside single NREM bouts of
# single trial files, so no epoch crosses a recording discontinuity.
#
# Used by notebooks/event_coupling/ImCoh_delta.ipynb.

import json
import pickle
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

REGIONS = ["PL", "RSC", "HPC"]
PAIR_INDICES = (np.array([0, 0, 1]), np.array([1, 2, 2]))
REGION_PAIRS = ["PL-RSC", "PL-HPC", "RSC-HPC"]

SUBGROUP_DIRS = {
    "R1-4": ("R1_8_root", "Rat_HM_Ephys_TD_Analysis_R1_8/R1-4", range(1, 5)),
    "R5-8": ("R1_8_root", "Rat_HM_Ephys_TD_Analysis_R1_8/R5-8", range(5, 9)),
    "R9-12": ("R9_16_root", "Rat_HM_Ephys_TD_Analysis_R9_16/R9-12", range(9, 13)),
    "R13-16": ("R9_16_root", "Rat_HM_Ephys_TD_Analysis_R9_16/R13-16", range(13, 17)),
}
PIPELINE_FS = 1000.0  # ds_fs in pipeline/02_preprocessing/*/01_basic_preprocessing.py

_FILE_RE = re.compile(r"chan(\d+)(?:_(\d+))?\.mat$")


# --------------------------------------------------------------------------- paths
def analysis_dir(roots, rat):
    """roots: {"R1_8_root": Path, "R9_16_root": Path}."""
    for root_key, sub, rats in SUBGROUP_DIRS.values():
        if rat in rats:
            return Path(roots[root_key]) / sub
    raise ValueError(f"rat {rat} not in any sub-group")


def experimental_group(rat):
    return "Build-up" if rat <= 8 else "Update"


def list_sessions(roots, rats, sleep_period):
    """One row per rat-date that has a PreprocessedData folder for the sleep period
    in at least one region; `regions_present` says which."""
    rows = []
    for rat in rats:
        base = analysis_dir(roots, rat) / "PreprocessedData"
        dates = set()
        for reg in REGIONS:
            d = base / reg / str(rat)
            if d.exists():
                dates |= {p.name for p in d.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}", p.name)}
        for date in sorted(dates):
            present = [reg for reg in REGIONS if (base / reg / str(rat) / date / sleep_period).exists()]
            rows.append({"rat_id": rat, "date": pd.Timestamp(date), "regions_present": ",".join(present)})
    return pd.DataFrame(rows)


def trial_files(folder):
    """{trial: (path, channel)} for one region folder. trial is None for an
    unsplit recording (chanXXX.mat)."""
    out = {}
    if not folder.exists():
        return out
    for p in sorted(folder.glob("*.mat")):
        m = _FILE_RE.search(p.name)
        if not m:
            continue
        trial = int(m.group(2)) if m.group(2) else None
        if trial in out:
            raise ValueError(f"two files for trial {trial} in {folder}")
        out[trial] = (p, int(m.group(1)))
    return out


def scoring_file(folder, trial):
    """Same matching rule as the preprocessing / detection pipeline:
    one scoring file -> use it; otherwise the file containing _NN_ (trial)."""
    if not folder.exists():
        return None
    files = sorted(f for f in folder.iterdir() if f.suffix == ".mat")
    if len(files) == 1:
        return files[0]
    if trial is None:
        return None
    pat = re.compile(rf"_{trial:02d}_")
    hits = [f for f in files if pat.search(f.name)]
    return hits[0] if len(hits) == 1 else None


def read_artifacts(path):
    """Artifact intervals (start, end) in samples of the trial file.
    Returns None if the file does not exist."""
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return np.zeros((0, 2), dtype=np.int64)
    if df.empty:
        return np.zeros((0, 2), dtype=np.int64)
    return df[["artifact_start_index", "artifact_end_index"]].to_numpy(np.int64)


# --------------------------------------------------------------------------- epoching
def state_bouts(states, fs, codes):
    """Contiguous runs of scoring seconds whose state is in `codes`, as
    (start_sample, end_sample) pairs (end exclusive)."""
    is_t = np.isin(np.asarray(states), list(codes)).astype(int)
    d = np.diff(is_t, prepend=0, append=0)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(int(round(s * fs)), int(round(e * fs))) for s, e in zip(starts, ends)]


def make_epochs(data, bouts, bad_mask, fs, epoch_sec, overlap):
    """Cut (n_regions, n_samples) data into epochs inside each bout.
    Returns epochs (n_epochs, n_regions, L) and counts of dropped epochs."""
    L = int(round(epoch_sec * fs))
    step = max(1, int(round(L * (1 - overlap))))
    n = data.shape[1]
    keep, starts, n_art, n_bad = [], [], 0, 0
    for s, e in bouts:
        e = min(e, n)
        for st in range(s, e - L + 1, step):
            if bad_mask[st:st + L].any():
                n_art += 1
                continue
            seg = data[:, st:st + L]
            if not np.isfinite(seg).all() or (seg.std(axis=1) == 0).any():
                n_bad += 1
                continue
            keep.append(seg)
            starts.append(st)
    ep = np.stack(keep) if keep else np.zeros((0, data.shape[0], L))
    return ep, {"n_dropped_artifact": n_art, "n_dropped_nonfinite_or_flat": n_bad}, np.asarray(starts, dtype=np.int64)


def load_session_epochs(roots, rat, date, sleep_period, state_codes, epoch_sec, overlap, files_per_hour=2):
    """All valid epochs of one rat-day. Returns epochs, fs, and a QC dict.
    Trial files are processed separately (no concatenation across files).

    qc["epoch_hour"] gives the hour of each epoch, counted from the start of the
    sleep-period recording: for 30-min trial files, hour = (trial - first trial)
    // files_per_hour + 1; for an unsplit recording (chanXXX.mat), hour =
    epoch midpoint // 3600 s + 1."""
    base = analysis_dir(roots, rat)
    dstr = pd.Timestamp(date).strftime("%Y%m%d")
    files = {reg: trial_files(base / "PreprocessedData" / reg / str(rat) / dstr / sleep_period) for reg in REGIONS}
    score_dir = base / "Scoring" / str(rat) / dstr / sleep_period
    all_trials = sorted(set().union(*[set(f) for f in files.values()]), key=lambda t: (t is None, t))

    qc = {"trials": [], "problems": []}
    epochs, hours, fs_seen = [], [], set()
    numeric = [t for t in all_trials if t is not None]
    first_trial = min(numeric) if numeric else None
    for trial in all_trials:
        tq = {"trial": trial}
        missing = [reg for reg in REGIONS if trial not in files[reg]]
        if missing:
            qc["problems"].append(f"trial {trial}: no file for {','.join(missing)}")
            continue
        sf = scoring_file(score_dir, trial)
        if sf is None:
            qc["problems"].append(f"trial {trial}: no unique scoring file")
            continue
        states = loadmat(sf)["states"].squeeze()
        sig = [loadmat(files[reg][trial][0])["data"].squeeze().astype(np.float64) for reg in REGIONS]
        lens = {len(x) for x in sig}
        if len(lens) != 1:
            qc["problems"].append(f"trial {trial}: region lengths differ {sorted(lens)} -> skipped")
            continue
        n = lens.pop()
        fs = n / len(states)  # samples per scored second
        if abs(fs - PIPELINE_FS) > 0.01 * PIPELINE_FS:
            qc["problems"].append(f"trial {trial}: {n} samples / {len(states)} scored s = {fs:.1f} Hz -> skipped")
            continue
        fs = PIPELINE_FS
        fs_seen.add(fs)
        data = np.vstack(sig)

        bad = np.zeros(n, dtype=bool)
        art_missing = []
        for reg in REGIONS:
            p, ch = files[reg][trial]
            a = read_artifacts(base / "Artifact_detection_results" / reg / str(rat) / dstr / sleep_period
                               / f"{p.stem}_artifact_time_intervals.csv")
            if a is None:
                art_missing.append(reg)
                continue
            for s, e in a:
                bad[max(0, s):min(n, e)] = True
        if art_missing:
            qc["problems"].append(f"trial {trial}: no artifact file for {','.join(art_missing)} (none masked there)")

        bouts = state_bouts(states, fs, state_codes)
        ep, drop, starts = make_epochs(data, bouts, bad, fs, epoch_sec, overlap)
        epochs.append(ep)
        if trial is None:
            hours.append(((starts + ep.shape[-1] / 2) // (3600 * fs)).astype(int) + 1)
        else:
            hours.append(np.full(len(ep), (trial - first_trial) // files_per_hour + 1, dtype=int))
        tq.update({
            "channels": {reg: files[reg][trial][1] for reg in REGIONS},
            "n_samples": n,
            "state_sec": float(np.isin(states, list(state_codes)).sum()),
            "artifact_sec": float(bad.sum() / fs),
            "n_epochs": len(ep),
            **drop,
        })
        qc["trials"].append(tq)

    if len(fs_seen) > 1:
        raise ValueError(f"rat {rat} {dstr}: sampling rates differ across trials {fs_seen}")
    fs = fs_seen.pop() if fs_seen else np.nan
    L = int(round(epoch_sec * (fs if np.isfinite(fs) else PIPELINE_FS)))
    ep = np.concatenate(epochs) if epochs else np.zeros((0, len(REGIONS), L))
    qc["epoch_hour"] = np.concatenate(hours) if hours else np.zeros(0, dtype=int)
    return ep, fs, qc


# --------------------------------------------------------------------------- ImCoh
def compute_delta_imcoh(epochs, fs, fmin=0.5, fmax=4.0, mt_bandwidth=0.3,
                        method="imcoh", mode="multitaper", faverage=False):
    """Cross- and auto-spectra are averaged over all epochs inside
    spectral_connectivity_epochs; ImCoh is computed once from those averages.
    |ImCoh| is taken per frequency before averaging over the band."""
    from mne_connectivity import spectral_connectivity_epochs

    con = spectral_connectivity_epochs(
        epochs,
        names=REGIONS,
        method=method,
        indices=PAIR_INDICES,
        sfreq=fs,
        mode=mode,
        fmin=fmin,
        fmax=fmax,
        faverage=faverage,
        mt_bandwidth=mt_bandwidth,
        n_jobs=1,
        verbose=False,
    )
    freqs = np.asarray(con.freqs)
    imcoh_signed = con.get_data()  # (n_pairs, n_freqs)
    imcoh_absolute = np.abs(imcoh_signed)
    return {
        "freqs": freqs,
        "imcoh_signed": imcoh_signed,
        "imcoh_absolute": imcoh_absolute,
        "delta_imcoh": np.mean(imcoh_absolute, axis=-1),
        "n_epochs": len(epochs),
    }


def compute_connectivity(epochs, fs, fmin=0.5, fmax=4.0, mt_bandwidth=0.3,
                         method="imcoh", mode="multitaper", faverage=False):
    """Like compute_delta_imcoh, plus coherency from the same call (same
    cross-spectra): coherence = |coherency|, phase = its angle.
    Band values: coherence = mean of |coherency| over the band bins;
    phase = angle of the band-mean coherency (deg). Positive phase: the first
    region of the pair leads (checked with simulated signals in the notebook)."""
    from mne_connectivity import spectral_connectivity_epochs

    con_im, con_cohy = spectral_connectivity_epochs(
        epochs, names=REGIONS, method=[method, "cohy"], indices=PAIR_INDICES, sfreq=fs, mode=mode,
        fmin=fmin, fmax=fmax, faverage=faverage, mt_bandwidth=mt_bandwidth, n_jobs=1, verbose=False,
    )
    imcoh_signed = con_im.get_data()
    cohy = con_cohy.get_data()
    assert np.allclose(cohy.imag, imcoh_signed, atol=1e-10)
    return {
        "freqs": np.asarray(con_im.freqs),
        "imcoh_signed": imcoh_signed,
        "imcoh_absolute": np.abs(imcoh_signed),
        "delta_imcoh": np.mean(np.abs(imcoh_signed), axis=-1),
        "coherence": np.abs(cohy),
        "phase_deg": np.degrees(np.angle(cohy)),
        "delta_coherence": np.mean(np.abs(cohy), axis=-1),
        "delta_phase_deg": np.degrees(np.angle(np.mean(cohy, axis=-1))),
        "n_epochs": len(epochs),
    }


def taper_spectra(epochs, fs, freqs, mt_bandwidth):
    """Multitaper Fourier coefficients at `freqs`, with the same DPSS tapers and
    weights as mne_connectivity: (n_epochs, n_regions, n_tapers, n_freqs), weights."""
    from mne.time_frequency.multitaper import _compute_mt_params

    L = epochs.shape[-1]
    win, eig, _ = _compute_mt_params(L, fs, mt_bandwidth, True, False, verbose=False)
    fidx = np.round(np.asarray(freqs) * L / fs).astype(int)
    out = np.empty((len(epochs), epochs.shape[1], len(win), len(fidx)), dtype=np.complex128)
    for c in range(0, len(epochs), 25):
        x = epochs[c:c + 25]
        x = x - x.mean(axis=-1, keepdims=True)
        out[c:c + 25] = np.fft.rfft(x[:, :, None, :] * win[None, None], axis=-1)[..., fidx]
    return out, eig  # mne weights tapers by sqrt(eigenvalue): weight^2 = eig


def imcoh_from_spectra(X, w2, pairs_ij=((0, 1), (0, 2), (1, 2)), partner=None):
    """Band-mean |ImCoh| per pair from taper spectra. partner (optional): for each
    epoch, which epoch of the second region to pair it with (shuffle)."""
    wn = w2 / w2.sum()
    out = []
    for i, j in pairs_ij:
        xi = X[:, i]
        xj = X[:, j] if partner is None else X[partner, j]
        sxy = np.einsum("etf,t->f", xi * np.conj(xj), wn) / len(X)
        sxx = np.einsum("etf,t->f", np.abs(X[:, i]) ** 2, wn) / len(X)
        syy = np.einsum("etf,t->f", np.abs(X[:, j]) ** 2, wn) / len(X)
        out.append(np.mean(np.abs(sxy.imag / np.sqrt(sxx * syy))))
    return np.array(out)


def shuffle_floor(epochs, fs, freqs, mt_bandwidth, n_shuffles=200, percentile=95, seed=0, n_sub=None):
    """Noise floor of band-mean |ImCoh| for this set of epochs: epochs of the
    second region are re-paired with other epochs (random derangement), which keeps
    each region's spectra but removes any real phase relation. With n_sub, each
    shuffle first draws n_sub epochs (floor for the subsampled control).
    Returns (floor at `percentile`, mean floor), each one value per pair."""
    n = len(epochs)
    if n < 2 or (n_sub is not None and n < n_sub):
        return None, None
    X, w2 = taper_spectra(epochs, fs, freqs, mt_bandwidth)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_shuffles):
        Xs = X if n_sub is None else X[np.sort(rng.choice(n, n_sub, replace=False))]
        m = len(Xs)
        p = rng.permutation(m)
        partner = np.empty(m, dtype=int)
        partner[p] = np.roll(p, 1)  # no epoch is paired with itself
        vals.append(imcoh_from_spectra(Xs, w2, partner=partner))
    vals = np.array(vals)
    return np.percentile(vals, percentile, axis=0), vals.mean(axis=0)


def subsampled_delta_imcoh(epochs, fs, n_sub, n_repeats, seed, **kw):
    """Mean band |ImCoh| over `n_repeats` random draws of `n_sub` epochs
    (without replacement). Repeats are NOT independent observations; only
    their mean is kept, as one value per session."""
    if len(epochs) < n_sub:
        return None
    rng = np.random.default_rng(seed)
    vals = [compute_delta_imcoh(epochs[np.sort(rng.choice(len(epochs), n_sub, replace=False))], fs, **kw)["delta_imcoh"]
            for _ in range(n_repeats)]
    return np.mean(vals, axis=0)


def process_session(roots, rat, date, params, cache_dir):
    """Compute (or load from cache) the results of one rat-day."""
    cache = Path(cache_dir) / f"rat{rat}_{pd.Timestamp(date):%Y%m%d}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    ep, fs, qc = load_session_epochs(roots, rat, date, params["SLEEP_PERIOD"], params["STATE_CODES"],
                                     params["EPOCH_DURATION"], params["EPOCH_OVERLAP"], params["FILES_PER_HOUR"])
    res = {"rat_id": rat, "date": pd.Timestamp(date), "fs": fs, "n_epochs": len(ep),
           # summed epoch length; with EPOCH_OVERLAP > 0 overlapping time counts twice
           "valid_duration_sec": len(ep) * params["EPOCH_DURATION"],
           "qc": qc, "status": "ok", "con": None, "delta_imcoh_sub": None,
           "floor": None, "floor_sub": None, "hours": {}}
    kw = dict(fmin=params["DELTA_LOW"], fmax=params["DELTA_HIGH"], mt_bandwidth=params["MT_BANDWIDTH"],
              method=params["METHOD"], mode=params["MODE"], faverage=params["FAVERAGE"])
    date_int = int(pd.Timestamp(date).strftime("%Y%m%d"))
    fkw = dict(mt_bandwidth=params["MT_BANDWIDTH"], n_shuffles=params["FLOOR_SHUFFLES"],
               percentile=params["FLOOR_PERCENTILE"])
    if len(ep) < params["MIN_EPOCHS"]:
        res["status"] = f"insufficient ({len(ep)} < {params['MIN_EPOCHS']} epochs)"
    else:
        res["con"] = compute_connectivity(ep, fs, **kw)
        res["floor"] = shuffle_floor(ep, fs, res["con"]["freqs"], seed=[params["FLOOR_SEED"], rat, date_int], **fkw)
        if params["SUBSAMPLE"]:
            seed = [params["SUBSAMPLE_SEED"], rat, date_int]
            res["delta_imcoh_sub"] = subsampled_delta_imcoh(ep, fs, params["SUBSAMPLE_N_EPOCHS"],
                                                            params["SUBSAMPLE_REPEATS"], seed, **kw)
            res["floor_sub"] = shuffle_floor(ep, fs, res["con"]["freqs"], n_sub=params["SUBSAMPLE_N_EPOCHS"],
                                             seed=[params["FLOOR_SEED"], rat, date_int, 1], **fkw)
    # post-sleep hours (hour counted from the start of the recording)
    for h in range(1, params["N_HOURS"] + 1):
        eh = ep[qc["epoch_hour"] == h]
        hr = {"n_epochs": len(eh), "valid_duration_sec": len(eh) * params["EPOCH_DURATION"], "con": None,
              "floor": None, "status": "ok"}
        if len(eh) < params["HOUR_MIN_EPOCHS"]:
            hr["status"] = f"insufficient ({len(eh)} < {params['HOUR_MIN_EPOCHS']} epochs)"
        else:
            hr["con"] = compute_connectivity(eh, fs, **kw)
            hr["floor"] = shuffle_floor(eh, fs, hr["con"]["freqs"], seed=[params["FLOOR_SEED"], rat, date_int, 10 + h],
                                        **fkw)
        res["hours"][h] = hr
    with open(cache, "wb") as f:
        pickle.dump(res, f)
    return res


# --------------------------------------------------------------------------- simulation
def simulate_epochs(fs, n_epochs, epoch_sec, lag_ms, coupling, seed=0, band=(0.5, 4.0)):
    """Three channels: X = band-limited source (default: delta, 0.5-4 Hz) + noise, Y = coupling * source shifted by
    lag_ms + noise, Z = independent noise. Returns (n_epochs, 3, L)."""
    from scipy.signal import butter, sosfiltfilt

    rng = np.random.default_rng(seed)
    L = int(round(epoch_sec * fs))
    lag = int(round(lag_ms * fs / 1000))
    sos = butter(4, list(band), btype="band", fs=fs, output="sos")
    out = np.empty((n_epochs, 3, L))
    for i in range(n_epochs):
        src = sosfiltfilt(sos, rng.standard_normal(L + abs(lag) + 2 * L))[L:L + L + abs(lag)]
        src /= src.std()
        x = src[abs(lag):abs(lag) + L] if lag >= 0 else src[:L]
        y = src[:L] if lag >= 0 else src[abs(lag):abs(lag) + L]
        out[i, 0] = x + rng.standard_normal(L)
        out[i, 1] = coupling * y + rng.standard_normal(L)
        out[i, 2] = rng.standard_normal(L)
    return out


# --------------------------------------------------------------------------- saving
def save_table(df, path):
    """Write a table without overwriting a different existing result: if the
    newest existing version matches, keep it; if it differs, write a timestamped
    copy. Returns the path that holds this table."""
    path = Path(path)
    # versions: the plain file plus timestamped copies <stem>_YYYYMMDD_HHMMSS<suffix>; compare with the newest
    versions = sorted(path.parent.glob(f"{path.stem}_[0-9]*_[0-9]*{path.suffix}"))
    latest = versions[-1] if versions else (path if path.exists() else None)
    if latest is not None:
        old = pd.read_csv(latest)
        new = pd.read_csv(pd.io.common.StringIO(df.to_csv(index=False)))
        if old.shape == new.shape and old.equals(new):
            print(f"unchanged, kept: {latest.name}")
            return latest
        path = path.with_name(f"{path.stem}_{pd.Timestamp.now():%Y%m%d_%H%M%S}{path.suffix}")
        print(f"existing {path.name.split('_20')[0]}.csv differs -> new file {path.name}")
    df.to_csv(path, index=False)
    print(f"saved: {path}")
    return path


def software_versions():
    import matplotlib
    import mne
    import mne_connectivity
    import scipy

    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "mne": mne.__version__,
            "mne_connectivity": mne_connectivity.__version__, "matplotlib": matplotlib.__version__}


def save_params(params, path):
    """Like save_table: keep the newest existing parameter file if the parameters
    match; otherwise write a timestamped new one (never overwrite)."""
    path = Path(path)
    blob = {"params": params, "software": software_versions()}
    versions = sorted(path.parent.glob(f"{path.stem}_[0-9]*_[0-9]*{path.suffix}"))
    latest = versions[-1] if versions else (path if path.exists() else None)
    if latest is not None:
        old = json.loads(latest.read_text())
        if old["params"] == json.loads(json.dumps(params)):
            if old["software"] != blob["software"]:
                print("note: software versions differ from the first run:", old["software"])
            print(f"parameters unchanged, kept: {latest.name}")
            return latest
        path = path.with_name(f"{path.stem}_{pd.Timestamp.now():%Y%m%d_%H%M%S}{path.suffix}")
    path.write_text(json.dumps(blob, indent=2, default=str))
    print(f"saved: {path}")
    return path
