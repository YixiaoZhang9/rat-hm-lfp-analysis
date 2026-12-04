"""
shift_null.py
Fast circular-shift null for first -> second event coupling (e.g. delta -> spindle).

Same null as `surrogate.py` with scope="recording": within each recording
(rat, date, trial) the NREM bouts are put end to end, the second event train is
moved forward by a random amount (at least `min_shift_ms` from either end) and
wrapped around, and events are mapped back into whichever bout they land in.
Pairs are only formed within a bout, as in `lag_histogram.collect_lags`.

The difference is speed: all shifts of one recording are done at once with
numpy, so a 1000-shift null for every recording takes minutes instead of hours.

Because every recording is shifted independently in every iteration, nulls for
larger units (a day, a rat, the whole dataset) are the sums of the per-recording
nulls, iteration by iteration. `shift_null_by_recording` therefore returns one
row per recording and `combine` adds them up for any grouping.

Two measures are tracked, both with lag = second peak - first peak (ms):
    n_unique : second events with at least one first event at lag in [lo, hi]
               (each second event counted once, as `count_sequences_unique`)
    n_pairs  : first-second pairs with lag in [lo, hi)  (as `lag_histogram.summarise`)
plus the lag histogram (observed, and the mean and variance of the null).
"""

import numpy as np
import pandas as pd

REC_KEYS = ["rat", "date", "trial"]
BOUT_COLS = ["nrem_bout_index", "nrem_bout_start_index", "nrem_bout_end_index"]


def _bout_table(*dfs):
    """Bouts of one recording, sorted by start: (index, lo, hi) arrays."""
    bouts = (
        pd.concat([d[BOUT_COLS] for d in dfs if not d.empty])
        .dropna()
        .drop_duplicates("nrem_bout_index")
        .sort_values("nrem_bout_start_index")
    )
    return (
        bouts["nrem_bout_index"].to_numpy(),
        bouts["nrem_bout_start_index"].to_numpy(dtype=float),
        bouts["nrem_bout_end_index"].to_numpy(dtype=float),
    )


def _positions(df, peak_col, idx, lo, starts, gap):
    """Event times -> (gapless NREM offset, position on a timeline with `gap`
    between bouts so that pairs never form across bouts)."""
    order = {b: i for i, b in enumerate(idx)}
    k = df["nrem_bout_index"].map(order).to_numpy(dtype=float)
    ok = ~np.isnan(k)
    k = k[ok].astype(int)
    t = df[peak_col].to_numpy(dtype=float)[ok]
    offset = starts[k] + (t - lo[k])
    return offset, offset + k * gap


def _counts(first_pos, second_pos, window_ms, edges, max_lag_ms):
    """Counts for one or many second-event trains.

    first_pos  : sorted 1-D first-event positions
    second_pos : (n_trains, n_second) second-event positions
    Returns n_unique (n_trains,), n_pairs (n_trains,), hist (n_trains, n_bins).
    """
    lo, hi = window_ms
    n_trains = second_pos.shape[0]
    n_bins = len(edges) - 1

    # unique: latest first event at or before s - lo lies at or after s - hi
    k = np.searchsorted(first_pos, second_pos - lo, side="right") - 1
    prev = np.where(k >= 0, first_pos[np.clip(k, 0, None)], -np.inf)
    n_unique = (prev >= second_pos - hi).sum(axis=1)

    # pairs with lag in [lo, hi): first events in (s - hi, s - lo]
    a = np.searchsorted(first_pos, second_pos - hi, side="right")
    b = np.searchsorted(first_pos, second_pos - lo, side="right")
    n_pairs = (b - a).sum(axis=1)

    # lag histogram: all pairs with |lag| <= max_lag_ms
    a = np.searchsorted(first_pos, second_pos - max_lag_ms, side="left").ravel()
    b = np.searchsorted(first_pos, second_pos + max_lag_ms, side="right").ravel()
    n = b - a
    hist = np.zeros((n_trains, n_bins))
    if n.sum():
        s_flat = second_pos.ravel()
        train = np.repeat(np.arange(n_trains), second_pos.shape[1])
        cum = np.cumsum(n) - n
        f_idx = np.arange(n.sum()) - np.repeat(cum, n) + np.repeat(a, n)
        lags = np.repeat(s_flat, n) - first_pos[f_idx]
        bins = np.searchsorted(edges, lags, side="right") - 1
        inside = (bins >= 0) & (bins < n_bins)
        flat = np.repeat(train, n)[inside] * n_bins + bins[inside]
        hist = np.bincount(flat, minlength=n_trains * n_bins).reshape(n_trains, n_bins)
    return n_unique, n_pairs, hist


def shifted_counts(first_df, second_df, first_col, second_col, shifts, window_ms,
                   edges, max_lag_ms):
    """Counts for one recording with the second train shifted by each value in
    `shifts` (ms on the gapless NREM timeline). shift 0 = observed data."""
    idx, lo, hi = _bout_table(first_df, second_df)
    lengths = hi - lo
    starts = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    total = float(lengths.sum())
    gap = 10.0 * max(max_lag_ms, window_ms[1]) + 1.0

    _, f_pos = _positions(first_df, first_col, idx, lo, starts, gap)
    s_off, _ = _positions(second_df, second_col, idx, lo, starts, gap)
    f_pos = np.sort(f_pos)

    new_off = np.mod(s_off[None, :] + np.asarray(shifts, dtype=float)[:, None], total)
    j = np.clip(np.searchsorted(starts, new_off, side="right") - 1, 0, len(starts) - 1)
    return _counts(f_pos, new_off + j * gap, window_ms, edges, max_lag_ms)


def observed_counts(first_df, second_df, first_col, second_col, window_ms, edges,
                    max_lag_ms):
    """Counts for one recording without shifting (events stay in their own bout)."""
    idx, lo, hi = _bout_table(first_df, second_df)
    starts = np.concatenate([[0.0], np.cumsum(hi - lo)[:-1]])
    gap = 10.0 * max(max_lag_ms, window_ms[1]) + 1.0
    _, f_pos = _positions(first_df, first_col, idx, lo, starts, gap)
    _, s_pos = _positions(second_df, second_col, idx, lo, starts, gap)
    return _counts(np.sort(f_pos), s_pos[None, :], window_ms, edges, max_lag_ms)


def shift_null_by_recording(first_df, second_df, first_col, second_col, window_ms,
                            edges, max_lag_ms, n_iter=1000, min_shift_ms=1000,
                            seed=0, verbose=True):
    """Observed counts and circular-shift null for every recording.

    Returns a DataFrame with one row per recording that has both event types:
        rat, date, trial, n_first, n_second, nrem_s,
        obs_unique, obs_pairs, null_unique (array), null_pairs (array),
        obs_hist, null_hist_mean, null_hist_var (arrays over lag bins)
    Recordings with <= 2 * min_shift_ms of NREM cannot be shifted and get NaN nulls.
    The random shifts of each recording depend only on `seed` and the recording,
    so results do not change when other recordings are added or removed.
    """
    f_groups = dict(tuple(first_df.groupby(REC_KEYS)))
    s_groups = dict(tuple(second_df.groupby(REC_KEYS)))
    keys = sorted(set(f_groups) & set(s_groups))
    rows = []
    for i, key in enumerate(keys):
        fg, sg = f_groups[key], s_groups[key]
        _, lo, hi = _bout_table(fg, sg)
        total = float((hi - lo).sum())
        obs_u, obs_p, obs_h = observed_counts(
            fg, sg, first_col, second_col, window_ms, edges, max_lag_ms
        )
        row = {
            "rat": key[0], "date": key[1], "trial": key[2],
            "n_first": len(fg), "n_second": len(sg), "nrem_s": total / 1000,
            "obs_unique": int(obs_u[0]), "obs_pairs": int(obs_p[0]), "obs_hist": obs_h[0],
        }
        if total > 2 * min_shift_ms:
            date_int = int(pd.Timestamp(key[1]).strftime("%Y%m%d"))
            rng = np.random.default_rng([seed, int(key[0]), date_int, int(key[2])])
            shifts = rng.uniform(min_shift_ms, total - min_shift_ms, n_iter)
            nu, npairs, nh = shifted_counts(
                fg, sg, first_col, second_col, shifts, window_ms, edges, max_lag_ms
            )
            row.update(null_unique=nu.astype(float), null_pairs=npairs.astype(float),
                       null_hist_mean=nh.mean(axis=0), null_hist_var=nh.var(axis=0))
        else:
            nan_iter = np.full(n_iter, np.nan)
            nan_bins = np.full(len(edges) - 1, np.nan)
            row.update(null_unique=nan_iter, null_pairs=nan_iter,
                       null_hist_mean=nan_bins, null_hist_var=nan_bins)
        rows.append(row)
        if verbose and (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(keys)} recordings")
    return pd.DataFrame(rows)


def combine(rec, by, keep_null=False):
    """Sum per-recording results over groups (`by` = list of columns, [] = all).

    Works for any table with obs_<m> / null_<m> columns (here: unique and pairs;
    in `overlap_null`: ripple and spindle). Count columns (n_*) are summed.
    Recordings without a null (too short to shift) are left out entirely, so
    observed and null always cover the same recordings.

    Returns one row per group with, for each measure m: obs_m, chance_m (null
    mean), ratio_m (observed / null mean), z_m, and the one-sided
    p_m = (1 + #null >= observed) / (1 + n_iter). keep_null=True also returns
    the summed null distribution as null_m.
    """
    measures = [c[4:] for c in rec.columns if c.startswith("obs_") and c != "obs_hist"]
    counts = [c for c in rec.columns if c.startswith("n_")]
    rec = rec[rec[f"null_{measures[0]}"].map(lambda a: np.isfinite(a).all())]
    groups = rec.groupby(by[0] if len(by) == 1 else by) if by else [((), rec)]
    rows = []
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        out = dict(zip(by, key))
        out["n_recordings"] = len(g)
        out.update({c: int(g[c].sum()) for c in counts})
        out["nrem_min"] = g["nrem_s"].sum() / 60
        for m in measures:
            obs = g[f"obs_{m}"].sum()
            null = np.vstack(g[f"null_{m}"].to_numpy()).sum(axis=0)
            mu, sd = null.mean(), null.std()
            out[f"obs_{m}"] = int(obs)
            out[f"chance_{m}"] = mu
            out[f"ratio_{m}"] = obs / mu if mu > 0 else np.nan
            out[f"z_{m}"] = (obs - mu) / sd if sd > 0 else np.nan
            out[f"p_{m}"] = (1 + np.sum(null >= obs)) / (1 + len(null))
            if keep_null:
                out[f"null_{m}"] = null
        rows.append(out)
    return pd.DataFrame(rows)


def combine_hist(rec):
    """Observed lag histogram and null mean / SD, summed over all recordings
    (recordings are shifted independently, so variances add)."""
    rec = rec[rec["null_unique"].map(lambda a: np.isfinite(a).all())]
    obs = np.vstack(rec["obs_hist"].to_numpy()).sum(axis=0)
    mu = np.vstack(rec["null_hist_mean"].to_numpy()).sum(axis=0)
    sd = np.sqrt(np.vstack(rec["null_hist_var"].to_numpy()).sum(axis=0))
    return obs, mu, sd


# ---------------------------------------------------------------------------
# self test, run with: python -m modules.event_coupling.shift_null
def _self_test():
    """Check against coupling_unique / lag_histogram / surrogate on synthetic data."""
    from . import lag_histogram as lh
    from .coupling_unique import count_sequences_unique
    from .surrogate import _shift_within_recording

    rng = np.random.default_rng(3)
    rows_d, rows_s = [], []
    t0 = 0
    for b in range(5):  # 5 bouts, 60-120 s each, every bout has both events
        length = rng.uniform(60_000, 120_000)
        lo, hi = t0, t0 + length
        d = np.sort(rng.uniform(lo, hi, int(length / 1000)))
        s = np.sort(np.concatenate([rng.uniform(lo, hi, 8), d[::12] + 400]))
        s = s[s < hi]
        common = {"rat": 1, "date": pd.Timestamp("2024-01-01"), "trial": 1,
                  "nrem_bout_index": b, "nrem_bout_start_index": lo,
                  "nrem_bout_end_index": hi}
        rows_d += [{**common, "delta_peak_index": x} for x in np.round(d)]
        rows_s += [{**common, "spindle_peak_index": x} for x in np.round(s)]
        t0 = hi + rng.uniform(5_000, 30_000)
    dlt, spn = pd.DataFrame(rows_d), pd.DataFrame(rows_s)
    window, edges, max_lag = (100, 1300), np.arange(-1600, 1620, 20), 1600

    def reference(spn_df):
        u = count_sequences_unique(dlt, spn_df, "delta", "spindle", window_ms=window)
        lags = lh.collect_lags(dlt, spn_df, "delta", "spindle", max_lag_ms=max_lag)
        h, _ = np.histogram(lags, bins=edges)
        n_pairs = int(np.sum((lags >= window[0]) & (lags < window[1])))
        return int(u["n_sequences"].sum()), n_pairs, h

    # observed
    u, p, h = observed_counts(dlt, spn, "delta_peak_index", "spindle_peak_index",
                              window, edges, max_lag)
    ru, rp, rh = reference(spn)
    assert (u[0], p[0]) == (ru, rp) and np.array_equal(h[0], rh), "observed mismatch"

    # shifted, with the same shift as surrogate._shift_within_recording
    class FixedShift:
        def __init__(self, v):
            self.v = v

        def uniform(self, a, b):
            return self.v

    for shift in [1500.0, 77_777.0, 250_000.0]:
        shifted = _shift_within_recording(spn, "spindle_peak_index", FixedShift(shift), 1000)
        ru, rp, rh = reference(shifted)
        u, p, h = shifted_counts(dlt, spn, "delta_peak_index", "spindle_peak_index",
                                 [shift], window, edges, max_lag)
        assert (u[0], p[0]) == (ru, rp), f"shift {shift}: {(u[0], p[0])} vs {(ru, rp)}"
        assert np.array_equal(h[0], rh), f"shift {shift}: histogram mismatch"
    print("shift_null self-test passed")


if __name__ == "__main__":
    _self_test()
