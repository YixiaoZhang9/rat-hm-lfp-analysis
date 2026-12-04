"""
overlap_null.py
Fast circular-shift null for ripple-spindle overlap ("ripple inside a spindle").

Same null as `spindle_ripple.surrogate_overlap`: within each recording
(rat, date, trial) the NREM bouts are put end to end, the ripple train is moved
forward by a random amount (at least `min_shift_ms` from either end) and
wrapped around, and each ripple is mapped back into whichever bout it lands in
(keeping its duration). Ripples and spindles are only compared within a bout,
as in `spindle_ripple.count_overlap`.

The difference is speed: all shifts of one recording are done at once with
numpy. Because every recording is shifted independently, nulls for a day, a
rat or the whole dataset are sums of the per-recording nulls, iteration by
iteration; `shift_null.combine` adds them up for any grouping.

Two counts are tracked (same as `count_overlap`):
    ripple  : ripples inside at least one spindle      (n_coupled)
    spindle : spindles with at least one ripple inside (n_spindle_coupled, Navarro Lobato)

rule="any_overlap"      ripple interval [start, end] overlaps the spindle
rule="peak_in_spindle"  ripple peak lies between spindle start and end

NREM time of a recording = the union of the bouts that hold a ripple or a
spindle (`surrogate_overlap` uses only the bouts that hold a ripple).
"""

import numpy as np
import pandas as pd

from .shift_null import REC_KEYS, _bout_table, combine  # noqa: F401  (combine re-exported)

__all__ = ["combine", "overlap_null_by_recording", "recording_counts"]

GAP_MS = 1e7  # spacing between bouts on the internal timeline, so bouts never touch


def _ripple_cols(rule):
    if rule == "any_overlap":
        return "ripple_start_index", "ripple_end_index"
    if rule == "peak_in_spindle":
        return "ripple_peak_index", "ripple_peak_index"
    raise ValueError(f"unknown rule: {rule}")


def _place(df, lo_col, hi_col, order, lo, starts):
    """Events -> (gapless NREM offset of the interval start, duration, bout position)."""
    k = df["nrem_bout_index"].map(order).to_numpy(dtype=float)
    ok = ~np.isnan(k)
    k = k[ok].astype(int)
    a = df[lo_col].to_numpy(dtype=float)[ok]
    b = df[hi_col].to_numpy(dtype=float)[ok]
    return starts[k] + (a - lo[k]), b - a, k


def _counts(s_lo, s_hi, r_lo, r_hi):
    """Overlap counts for one or many ripple trains.

    s_lo, s_hi : spindle intervals (1-D, sorted by s_lo)
    r_lo, r_hi : (n_trains, n_ripple) ripple intervals
    Returns n_ripple_coupled (n_trains,), n_spindle_coupled (n_trains,).
    """
    n_trains, n_rip = r_lo.shape
    if len(s_lo) == 0 or n_rip == 0:
        return np.zeros(n_trains, int), np.zeros(n_trains, int)

    # ripple level: among spindles starting at or before the ripple end,
    # does any end at or after the ripple start? (running max is exact here)
    s_hi_max = np.maximum.accumulate(s_hi)
    i = np.searchsorted(s_lo, r_hi, side="right")
    hit_r = (i > 0) & (s_hi_max[np.clip(i - 1, 0, None)] >= r_lo)

    # spindle level: ripples overlapping a spindle = #(r_lo <= s_hi) - #(r_hi < s_lo)
    # (every ripple ending before the spindle also starts before its end).
    # All trains searched at once by giving each row its own stretch of the axis.
    span = 2.0 * (max(r_hi.max(), s_hi.max()) - min(r_lo.min(), s_lo.min()) + 1.0)
    row = (np.arange(n_trains) * span)[:, None]
    lo_sorted = (np.sort(r_lo, axis=1) + row).ravel()
    hi_sorted = (np.sort(r_hi, axis=1) + row).ravel()
    n_start_before_end = np.searchsorted(lo_sorted, s_hi[None, :] + row, side="right")
    n_end_before_start = np.searchsorted(hi_sorted, s_lo[None, :] + row, side="left")
    hit_s = n_start_before_end > n_end_before_start

    return hit_r.sum(axis=1), hit_s.sum(axis=1)


def recording_counts(spindles, ripples, rule="any_overlap", shifts=None):
    """Overlap counts for one recording.

    shifts=None : observed data (each event stays in its own bout)
    shifts=array: ripple train shifted by each value (ms on the gapless NREM
                  timeline), one count per shift
    Returns (n_ripple_coupled, n_spindle_coupled, total_nrem_ms).
    """
    r_lo_col, r_hi_col = _ripple_cols(rule)
    idx, lo, hi = _bout_table(spindles, ripples)
    lengths = hi - lo
    starts = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    total = float(lengths.sum())
    order = {b: i for i, b in enumerate(idx)}

    s_off, s_dur, s_k = _place(spindles, "spindle_start_index", "spindle_end_index",
                               order, lo, starts)
    s_lo = s_off + s_k * GAP_MS
    srt = np.argsort(s_lo)
    s_lo, s_hi = s_lo[srt], (s_lo + s_dur)[srt]

    r_off, r_dur, r_k = _place(ripples, r_lo_col, r_hi_col, order, lo, starts)
    if shifts is None:
        r_lo = (r_off + r_k * GAP_MS)[None, :]
    else:
        new_off = np.mod(r_off[None, :] + np.asarray(shifts, float)[:, None], total)
        j = np.clip(np.searchsorted(starts, new_off, side="right") - 1, 0, len(starts) - 1)
        r_lo = new_off + j * GAP_MS
    r_hi = r_lo + r_dur[None, :]
    n_r, n_s = _counts(s_lo, s_hi, r_lo, r_hi)
    return n_r, n_s, total


def overlap_null_by_recording(spindles, ripples, rule="any_overlap", n_iter=1000,
                              min_shift_ms=1000, seed=0, verbose=True):
    """Observed overlap counts and circular-shift null for every recording.

    Returns a DataFrame with one row per recording that has both event types:
        rat, date, trial, n_spindle, n_ripple, nrem_s,
        obs_ripple, obs_spindle, null_ripple (array), null_spindle (array)
    Recordings with <= 2 * min_shift_ms of NREM cannot be shifted and get NaN nulls.
    The shifts of each recording depend only on `seed` and the recording, so
    results do not change when other recordings are added or removed.
    """
    r_lo_col, r_hi_col = _ripple_cols(rule)
    bout = ["nrem_bout_index", "nrem_bout_start_index", "nrem_bout_end_index"]
    spindles = spindles.dropna(subset=bout + ["spindle_start_index", "spindle_end_index"])
    ripples = ripples.dropna(subset=bout + [r_lo_col, r_hi_col])

    s_groups = dict(tuple(spindles.groupby(REC_KEYS)))
    r_groups = dict(tuple(ripples.groupby(REC_KEYS)))
    keys = sorted(set(s_groups) & set(r_groups))
    rows = []
    for i, key in enumerate(keys):
        sg, rg = s_groups[key], r_groups[key]
        obs_r, obs_s, total = recording_counts(sg, rg, rule)
        row = {
            "rat": key[0], "date": key[1], "trial": key[2],
            "n_spindle": len(sg), "n_ripple": len(rg), "nrem_s": total / 1000,
            "obs_ripple": int(obs_r[0]), "obs_spindle": int(obs_s[0]),
        }
        if total > 2 * min_shift_ms:
            date_int = int(pd.Timestamp(key[1]).strftime("%Y%m%d"))
            rng = np.random.default_rng([seed, int(key[0]), date_int, int(key[2])])
            shifts = rng.uniform(min_shift_ms, total - min_shift_ms, n_iter)
            null_r, null_s, _ = recording_counts(sg, rg, rule, shifts)
            row.update(null_ripple=null_r.astype(float), null_spindle=null_s.astype(float))
        else:
            row.update(null_ripple=np.full(n_iter, np.nan),
                       null_spindle=np.full(n_iter, np.nan))
        rows.append(row)
        if verbose and (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(keys)} recordings")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# self test, run with: python -m modules.event_coupling.overlap_null
def _self_test():
    """Check against spindle_ripple.count_overlap and its circular shift."""
    from . import spindle_ripple as sr

    rng = np.random.default_rng(5)
    S, R = [], []
    t0 = 0.0
    for b in range(6):  # 6 bouts, 40-90 s each, with gaps between them
        length = rng.uniform(40_000, 90_000)
        lo, hi = t0, t0 + length
        s_lo = np.sort(rng.uniform(lo, hi - 1500, 25))
        s_dur = rng.uniform(400, 1500, 25)
        r_pk = rng.uniform(lo, hi, 40)
        r_pk[:8] = s_lo[:8] + 0.5 * s_dur[:8]  # some planted coupling
        common = {"rat": 1, "date": pd.Timestamp("2024-01-01"), "trial": 1,
                  "nrem_bout_index": b, "nrem_bout_start_index": lo,
                  "nrem_bout_end_index": hi}
        S.append(pd.DataFrame({**common, "spindle_start_index": s_lo,
                               "spindle_end_index": s_lo + s_dur}))
        R.append(pd.DataFrame({**common, "ripple_peak_index": r_pk,
                               "ripple_start_index": r_pk - 30,
                               "ripple_end_index": r_pk + 30}))
        t0 = hi + rng.uniform(5_000, 30_000)
    spn, rip = pd.concat(S, ignore_index=True), pd.concat(R, ignore_index=True)

    class FixedShift:
        def __init__(self, v):
            self.v = v

        def uniform(self, a, b):
            return self.v

    for rule in ["any_overlap", "peak_in_spindle"]:
        lo_col, hi_col = _ripple_cols(rule)
        ref = sr.count_overlap(spn, rip, rule=rule)
        n_r, n_s, _ = recording_counts(spn, rip, rule)
        want = (ref["n_coupled"].sum(), ref["n_spindle_coupled"].sum())
        assert (n_r[0], n_s[0]) == want, f"{rule} observed: {(n_r[0], n_s[0])} vs {want}"

        for shift in [1500.0, 123_456.0, 300_000.0]:
            sh = sr._shift_within_recording(rip, lo_col, hi_col, FixedShift(shift), 1000)
            ref = sr.count_overlap(spn, sh, rule=rule)
            n_r, n_s, _ = recording_counts(spn, rip, rule, [shift])
            want = (ref["n_coupled"].sum(), ref["n_spindle_coupled"].sum())
            assert (n_r[0], n_s[0]) == want, f"{rule} shift {shift}: {(n_r[0], n_s[0])} vs {want}"
    print("overlap_null self-test passed")


if __name__ == "__main__":
    _self_test()
