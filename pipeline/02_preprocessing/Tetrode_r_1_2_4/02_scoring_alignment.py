"""Compare preprocessed signals with the one-second scores beside the raw .rec files."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat, savemat, whosmat

from modules.project_config import get_path


DIR_RAW_ROOT = {
    rat: get_path(f"Tetrode_R{rat}_Raw_root") for rat in (1, 2, 4)
}
dir_R1_2_4_Preprec_withartifacts = get_path("Tetrode_R_1_2_4_root") / "Preprec_withartifacts"
dir_R1_2_4_Scoring = get_path("Tetrode_R_1_2_4_root") / "Scoring"
dir_R1_2_4_Scoring = get_path("Tetrode_R_1_2_4_root") / "Scoring"
REGIONS = ("HPC", "PL")
FS = 1000
MINIMUM_MINUTES = {"presleep": 60, "postsleep": 120}
FULL_LENGTH_SECONDS = {"presleep": 3600, "postsleep": 14400}
CONTINUOUS_DATES = {"20200904", "20200905"}
CONTINUOUS_WINDOWS_S = {"presleep": (0, 3600), "postsleep": (5400, 19800)}
SPLIT_POSTSLEEP_DATE = "20201116"


def scoring_counts(folder, source=None):
    """Read each scorer's epoch count beside the matching .rec."""
    recordings = sorted(folder.rglob("*.rec"))
    if source:
        recordings = [p for p in recordings if p.stem.casefold() == source.casefold()]
    if len(recordings) != 1:
        raise ValueError(f"{folder}: expected one matching .rec, found {len(recordings)}")

    recording = recordings[0]
    candidates = sorted(
        p for p in recording.parent.iterdir()
        if p.is_file() and p.name.lower().endswith(("eegstates.mat", "-states.mat"))
    )
    named = [p for p in candidates if p.name.casefold().startswith(recording.stem.casefold())]
    if not named and len(list(recording.parent.glob("*.rec"))) > 1:
        raise ValueError(f"{recording}: no scoring file named for this recording")

    counts = {}
    for path in named or candidates:
        states = loadmat(path, variable_names=["states"]).get("states")
        if states is None or not states.size or states.squeeze().ndim > 1:
            print(f"[WARNING] {path}: no nonempty 'states' vector")
            continue
        counts[path] = states.size

    if not counts:
        raise ValueError(f"no usable scoring file beside {recording}")
    return counts


def agreed_length(counts):
    lengths = set(counts.values())
    if len(lengths) != 1:
        details = ", ".join(f"{p.name}={count} s" for p, count in counts.items())
        raise ValueError(f"scoring files disagree on duration ({details})")
    return lengths.pop()


def save_mat(path, data):
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp_path = Path(temp_dir) / path.name
        savemat(temp_path, data)
        temp_path.replace(path)


def score_plan(counts, end, pad_short_scoring, dry_run):
    """Choose how many epochs to copy from each scorer."""
    targets = {path: min(count, end) for path, count in counts.items()}
    if pad_short_scoring and min(targets.values()) == end - 1:
        for path, count in targets.items():
            if count == end - 1:
                action = "would append" if dry_run else "appending"
                print(f"[PAD] {path}: {action} one wake epoch (1) in the final copy")
        targets = dict.fromkeys(counts, end)
    return targets


def period_scoring_plan(day_dir, day, period, source, limit, dry_run, pad_short_scoring):
    """Get source files and score ranges for one preprocessed sleep period."""
    if day in CONTINUOUS_DATES:
        start, end = CONTINUOUS_WINDOWS_S[period]
        counts = scoring_counts(day_dir, source)
        agreed_length(counts)
        targets = score_plan(counts, end, pad_short_scoring and limit is not None, dry_run)
        length = max(0, agreed_length(targets) - start)
        return length, max(counts.values()) > end, [{path: (start, stop) for path, stop in targets.items()}]

    period_names = [period]
    if day == SPLIT_POSTSLEEP_DATE and period == "postsleep":
        period_names.append("postsleep_2")

    total = 0
    capped = False
    parts = []
    for index, name in enumerate(period_names):
        folders = [p for p in day_dir.iterdir() if p.is_dir() and p.name.lower().endswith(name)]
        if len(folders) != 1:
            raise ValueError(f"{day_dir}: expected one {name} folder, found {len(folders)}")
        counts = scoring_counts(folders[0], source if index == 0 else None)
        targets = counts
        if limit is not None:
            remaining = limit - total
            pad = pad_short_scoring and index == len(period_names) - 1
            targets = score_plan(counts, remaining, pad, dry_run)
            capped |= any(count > remaining for count in counts.values())
        total += agreed_length(targets)
        parts.append({path: (0, stop) for path, stop in targets.items()})
    return total, capped, parts


def save_period_scoring(output_dir, parts, saved_scoring):
    """Save one period vector per scorer, combining recording parts if needed."""
    groups = {path.name: [(path, bounds)] for path, bounds in parts[0].items()}
    if len(parts) == 2:
        if len(parts[0]) == len(parts[1]) == 1:
            groups[next(iter(groups))].append(next(iter(parts[1].items())))
        else:
            second = {path.name.rsplit("_", 1)[-1]: (path, bounds) for path, bounds in parts[1].items()}
            first_keys = {name.rsplit("_", 1)[-1] for name in groups}
            if len(first_keys) != len(groups) or len(second) != len(parts[1]) or first_keys != second.keys():
                raise ValueError("could not pair scorers across the two post-sleep recordings")
            for name, sources in groups.items():
                sources.append(second[name.rsplit("_", 1)[-1]])

    for name, sources in groups.items():
        destination = output_dir / name
        if destination in saved_scoring:
            if saved_scoring[destination] != sources:
                raise ValueError(f"regions disagree on the scoring to save at {destination}")
            continue

        vectors = []
        for source, (start, stop) in sources:
            scoring = loadmat(source)
            states = scoring["states"]
            epochs = states.reshape(-1)
            vector = epochs[start:stop]
            if stop > epochs.size:
                vector = np.append(vector, epochs.dtype.type(1))
            vectors.append(vector)

        if len(vectors) == 1 and sources[0][1][0] == 0:
            orientation = (1, -1) if states.shape[0] == 1 else (-1, 1)
            scoring["states"] = vectors[0].reshape(orientation)
        else:
            scoring = {"states": np.concatenate(vectors).reshape(1, -1)}

        output_dir.mkdir(parents=True, exist_ok=True)
        save_mat(destination, scoring)
        saved_scoring[destination] = sources


def compare_signal(path, day_dir, day, period, dry_run, pad_short_scoring,
                   output_dir, saved_scoring):
    shapes = {name: shape for name, shape, _ in whosmat(path)}
    rows, columns = shapes["data"]
    if min(rows, columns) != 1:
        raise ValueError("expected a nonempty signal vector")
    n_samples = rows * columns

    metadata = loadmat(path, variable_names=["fs", "source"])
    if "fs" in metadata and metadata["fs"].item() != FS:
        raise ValueError(f"expected a {FS} Hz signal, found {metadata['fs'].item()} Hz")

    minimum = MINIMUM_MINUTES[period]
    signal_s = n_samples / FS
    if signal_s < minimum * 60:
        print(f"[SHORT] {path}: signal {signal_s:.3f} s is below {minimum} min")

    source = metadata["source"].item() if "source" in metadata else None
    full_length = FULL_LENGTH_SECONDS[period]
    scoring_s, scoring_capped, parts = period_scoring_plan(
        day_dir, day, period, source,
        limit=full_length if n_samples == full_length * FS else None,
        dry_run=dry_run,
        pad_short_scoring=pad_short_scoring,
    )
    if scoring_s < minimum * 60:
        print(f"[SHORT] {path}: scoring {scoring_s} s is below {minimum} min")

    if not dry_run:
        save_period_scoring(output_dir, parts, saved_scoring)

    target = scoring_s * FS
    excess = n_samples - target
    comparison = f"signal {signal_s:.3f} s, scoring {scoring_s} s"
    if 0 < excess < FS:
        if not dry_run:
            signal = loadmat(path)
            data = signal["data"]
            signal["data"] = data[:, :target] if data.shape[0] == 1 else data[:target, :]
            save_mat(path, signal)
        action = "would trim" if dry_run else "trimmed"
        print(f"[TRIM] {path}: {comparison}, {action} {excess} samples")
    elif excess:
        direction = "shorter" if excess < 0 else "longer"
        print(f"[MISMATCH] {path}: {comparison}, signal {abs(excess) / FS:.3f} s {direction}")
    elif not scoring_capped:
        print(f"[MATCH] {path}: {comparison}")


# ---- Compare each preprocessed signal with its sleep scoring ----
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dry-run", action="store_true", help="Report comparisons and proposed trims.")
parser.add_argument(
    "--pad-short-scoring", action="store_true",
    help="Append a wake epoch (1) when scoring is one second short of a full-length signal.",
)
args = parser.parse_args()
saved_scoring = {}
for rat, raw_root in DIR_RAW_ROOT.items():
    raw_days = {}
    for folder in sorted(raw_root.iterdir()) if raw_root.is_dir() else []:
        if folder.is_dir():
            raw_days.setdefault(folder.name[-8:], []).append(folder)
    for region in REGIONS:
        signal_root = dir_R1_2_4_Preprec_withartifacts / region / str(rat)
        if not signal_root.is_dir():
            print(f"[WARNING] Signal folder missing: {signal_root}")
            continue
        for day_dir in sorted(p for p in signal_root.iterdir() if p.is_dir()):
            day = day_dir.name
            for period in MINIMUM_MINUTES:
                for path in sorted((day_dir / period).glob("*.mat")):
                    try:
                        folders = raw_days.get(day, [])
                        if len(folders) != 1:
                            raise ValueError(f"expected one raw study-day folder, found {len(folders)}")
                        output_dir = dir_R1_2_4_Scoring / str(rat) / day / period
                        compare_signal(path, folders[0], day, period, args.dry_run,
                                       args.pad_short_scoring, output_dir, saved_scoring)
                    except (OSError, ValueError, KeyError, NotImplementedError) as exc:
                        print(f"[WARNING] {path}: {exc}")
