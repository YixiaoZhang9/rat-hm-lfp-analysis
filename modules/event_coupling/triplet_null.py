"""
triplet_null.py
Fast circular-shift null for delta -> ripple -> spindle triplets (D->R->S),
anchored on the ripple.

A ripple is a D->R->S ripple when, in the same NREM bout,
    a delta peak lies dr_window ms before the ripple peak
        (ripple peak - delta peak in [dr_lo, dr_hi], inclusive), and
    a spindle starts rs_window ms after the ripple end
        (spindle start - ripple end in [rs_lo, rs_hi], inclusive).

Null: within each recording (rat, date, trial) the NREM bouts are put end to
end (bouts that hold a delta, ripple or spindle), and the delta train and the
spindle train are each moved by their own random amount (at least
`min_shift_ms` from either end), wrapped around and mapped back into the bout
they land in. Ripples stay in place. Both trains keep their rate and rhythm;
only their timing relative to the ripples (and to each other) is broken. Same
scheme as `shift_null`, with two trains shifted independently.

All shifts of one recording are done at once with numpy. Recordings are
shifted independently, so nulls for a day, a rat or the whole dataset are sums
of the per-recording nulls; `shift_null.combine` adds them up for any grouping.

Measure tracked: DRS = ripples with both a delta before and a spindle after.
The observed counts of DR (delta before) and RS (spindle after) ripples are
returned as well.
"""

import numpy as np
import pandas as pd

from .shift_null import REC_KEYS, _bout_table, combine  # noqa: F401  (combine re-exported)

__all__ = ["combine", "recording_counts", "triplet_null_by_recording"]


def _offsets(df, col, order, lo, starts):
    """Event times -> (gapless NREM offset, bout position)."""
    k = df["nrem_bout_index"].map(order).to_numpy(dtype=float)
    ok = ~np.isnan(k)
    k = k[ok].astype(int)
    t = df[col].to_numpy(dtype=float)[ok]
    return starts[k] + (t - lo[k]), k


def _any_in_window(events, refs, lo, hi):
    """events: (n_trains, n_events) positions, refs: (n_ref,) positions.
    For each train and reference: is there an event in [ref + lo, ref + hi]?
    Returns (n_trains, n_ref) bool."""
    n_trains, n_ev = events.shape
    if n_ev == 0 or len(refs) == 0:
        return np.zeros((n_trains, len(refs)), bool)
    span = 2.0 * (max(events.max(), refs.max()) - min(events.min(), refs.min())
                  + abs(lo) + abs(hi) + 1.0)
    row = (np.arange(n_trains) * span)[:, None]
    flat = (np.sort(events, axis=1) + row).ravel()
    a = np.searchsorted(flat, refs[None, :] + lo + row, side="left")
    b = np.searchsorted(flat, refs[None, :] + hi + row, side="right")
    return b > a


def _timeline(dfs, dr_window, rs_window):
    """Gapless NREM timeline of one recording from the bouts of all `dfs`."""
    idx, lo, hi = _bout_table(*dfs)
    lengths = hi - lo
    starts = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    gap = 10.0 * max(abs(v) for v in (*dr_window, *rs_window)) + 1.0
    return {b: i for i, b in enumerate(idx)}, lo, starts, float(lengths.sum()), gap


def _place(df, col, tl, shifts):
    """Positions (n_trains, n_events) on the gapped timeline, optionally shifted."""
    order, lo, starts, total, gap = tl
    off, k = _offsets(df, col, order, lo, starts)
    if shifts is None:
        return (off + k * gap)[None, :]
    new = np.mod(off[None, :] + np.asarray(shifts, float)[:, None], total)
    j = np.clip(np.searchsorted(starts, new, side="right") - 1, 0, len(starts) - 1)
    return new + j * gap


def _ripple_pos(ripples, tl, r_peak_col, r_end_col):
    order, lo, starts, _, gap = tl
    r_pk, k = _offsets(ripples, r_peak_col, order, lo, starts)
    r_end, k2 = _offsets(ripples, r_end_col, order, lo, starts)
    assert np.array_equal(k, k2)
    return r_pk + k * gap, r_end + k * gap


def recording_counts(deltas, ripples, spindles, dr_window, rs_window,
                     d_col="delta_peak_index", r_peak_col="ripple_peak_index",
                     r_end_col="ripple_end_index", s_col="spindle_start_index",
                     shifts_d=None, shifts_s=None):
    """D->R->S counts for one recording and one delta/spindle train.

    shifts_d / shifts_s = None: observed data (events stay in their own bout).
    Arrays of equal length: delta and spindle trains shifted by those values
    (ms on the gapless NREM timeline), one count per pair of shifts.
    Returns (n_DR, n_RS, n_DRS) arrays and the total NREM time (ms).
    """
    tl = _timeline([deltas, ripples, spindles], dr_window, rs_window)
    r_pk, r_end = _ripple_pos(ripples, tl, r_peak_col, r_end_col)
    dr = _any_in_window(_place(deltas, d_col, tl, shifts_d), r_pk, -dr_window[1], -dr_window[0])
    rs = _any_in_window(_place(spindles, s_col, tl, shifts_s), r_end, rs_window[0], rs_window[1])
    return dr.sum(axis=1), rs.sum(axis=1), (dr & rs).sum(axis=1), tl[3]


def triplet_null_by_recording(deltas, ripples, spindles, dr_window, rs_window,
                              n_iter=1000, min_shift_ms=1000, seed=0, verbose=True,
                              d_col="delta_peak_index", r_peak_col="ripple_peak_index",
                              r_end_col="ripple_end_index", s_col="spindle_start_index"):
    """Observed D->R->S counts and circular-shift null for every recording and
    every delta area x spindle area pair.

    deltas, spindles : dict area -> events of that area
    ripples          : events (one ripple area)

    The NREM timeline of a recording is made of the bouts holding any of these
    events (all areas), so every pair of a recording shares one timeline. Each
    area's train gets its own random shifts (independent across areas), so the
    flags of each area are computed once and combined for all pairs.

    Returns one row per recording x pair that has all three event types:
        rat, date, trial, delta_area, spindle_area, n_delta, n_ripple, n_spindle,
        nrem_s, count_DR, count_RS (observed only), obs_DRS, null_DRS (array)
    Recordings with <= 2 * min_shift_ms of NREM get a NaN null. Shifts depend
    only on `seed`, the recording and the area, so results do not change when
    other recordings or areas are added or removed.
    """
    r_groups = dict(tuple(ripples.groupby(REC_KEYS)))
    d_groups = {a: dict(tuple(df.groupby(REC_KEYS))) for a, df in deltas.items()}
    s_groups = {a: dict(tuple(df.groupby(REC_KEYS))) for a, df in spindles.items()}
    rows = []
    for i, key in enumerate(sorted(r_groups)):
        rg = r_groups[key]
        dg = {a: g[key] for a, g in d_groups.items() if key in g}
        sg = {a: g[key] for a, g in s_groups.items() if key in g}
        if not dg or not sg:
            continue
        tl = _timeline([rg, *dg.values(), *sg.values()], dr_window, rs_window)
        total = tl[3]
        can_shift = total > 2 * min_shift_ms
        date_int = int(pd.Timestamp(key[1]).strftime("%Y%m%d"))

        def shifts(kind, area):
            tag = sum(ord(c) * 31 ** n for n, c in enumerate(f"{kind}{area}"))
            rng = np.random.default_rng([seed, int(key[0]), date_int, int(key[2]), tag])
            return rng.uniform(min_shift_ms, total - min_shift_ms, n_iter)

        r_pk, r_end = _ripple_pos(rg, tl, r_peak_col, r_end_col)
        obs_d, null_d, obs_s, null_s = {}, {}, {}, {}
        for a, g in dg.items():
            obs_d[a] = _any_in_window(_place(g, d_col, tl, None), r_pk, -dr_window[1], -dr_window[0])[0]
            if can_shift:
                null_d[a] = _any_in_window(_place(g, d_col, tl, shifts("d", a)), r_pk,
                                           -dr_window[1], -dr_window[0])
        for a, g in sg.items():
            obs_s[a] = _any_in_window(_place(g, s_col, tl, None), r_end, rs_window[0], rs_window[1])[0]
            if can_shift:
                null_s[a] = _any_in_window(_place(g, s_col, tl, shifts("s", a)), r_end,
                                           rs_window[0], rs_window[1])
        for da in dg:
            for sa in sg:
                rows.append({
                    "rat": key[0], "date": key[1], "trial": key[2],
                    "delta_area": da, "spindle_area": sa,
                    "n_delta": len(dg[da]), "n_ripple": len(rg), "n_spindle": len(sg[sa]),
                    "nrem_s": total / 1000,
                    "count_DR": int(obs_d[da].sum()), "count_RS": int(obs_s[sa].sum()),
                    "obs_DRS": int((obs_d[da] & obs_s[sa]).sum()),
                    "null_DRS": ((null_d[da] & null_s[sa]).sum(axis=1).astype(float)
                                 if can_shift else np.full(n_iter, np.nan)),
                })
        if verbose and (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(r_groups)} recordings")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# self test, run with: python -m modules.event_coupling.triplet_null
def _brute(deltas, ripples, spindles, dr_window, rs_window, shift_d=None, shift_s=None):
    """Loop version of the same definition (slow, for checking)."""
    bouts = (pd.concat([d[["nrem_bout_index", "nrem_bout_start_index", "nrem_bout_end_index"]]
                        for d in (deltas, ripples, spindles)])
             .drop_duplicates("nrem_bout_index").sort_values("nrem_bout_start_index"))
    lo = dict(zip(bouts["nrem_bout_index"], bouts["nrem_bout_start_index"]))
    length = dict(zip(bouts["nrem_bout_index"],
                      bouts["nrem_bout_end_index"] - bouts["nrem_bout_start_index"]))
    order = list(bouts["nrem_bout_index"])
    start, acc = {}, 0.0
    for b in order:
        start[b] = acc
        acc += length[b]
    total = acc

    def events(df, col, shift):
        out = []
        for b, t in zip(df["nrem_bout_index"], df[col]):
            if shift is None:
                out.append((b, t))
                continue
            off = (start[b] + t - lo[b] + shift) % total
            nb = [x for x in order if start[x] <= off][-1]
            out.append((nb, lo[nb] + off - start[nb]))
        return out

    d = events(deltas, "delta_peak_index", shift_d)
    s = events(spindles, "spindle_start_index", shift_s)
    n = 0
    for b, pk, end in zip(ripples["nrem_bout_index"], ripples["ripple_peak_index"],
                          ripples["ripple_end_index"]):
        has_d = any(db == b and dr_window[0] <= pk - dt <= dr_window[1] for db, dt in d)
        has_s = any(sb == b and rs_window[0] <= st - end <= rs_window[1] for sb, st in s)
        n += has_d and has_s
    return n


def _self_test():
    rng = np.random.default_rng(7)
    D, R, S = [], [], []
    t0 = 0.0
    for b in range(5):
        length = rng.uniform(30_000, 70_000)
        lo, hi = t0, t0 + length
        common = {"rat": 1, "date": pd.Timestamp("2024-01-01"), "trial": 1,
                  "nrem_bout_index": b, "nrem_bout_start_index": lo,
                  "nrem_bout_end_index": hi}
        d = np.round(np.sort(rng.uniform(lo, hi, int(length / 900))))
        r = np.round(np.sort(np.concatenate([rng.uniform(lo, hi, 30), d[::6] + 150])))
        r = r[r < hi - 100]
        s = np.round(np.sort(np.concatenate([rng.uniform(lo, hi, 15), r[::4] + 400])))
        s = s[s < hi]
        D.append(pd.DataFrame({**common, "delta_peak_index": d}))
        R.append(pd.DataFrame({**common, "ripple_peak_index": r, "ripple_end_index": r + 40}))
        S.append(pd.DataFrame({**common, "spindle_start_index": s}))
        t0 = hi + rng.uniform(5_000, 20_000)
    dlt, rip, spn = (pd.concat(x, ignore_index=True) for x in (D, R, S))
    dr, rs = (50, 400), (2, 1000)

    _, _, n, _ = recording_counts(dlt, rip, spn, dr, rs)
    want = _brute(dlt, rip, spn, dr, rs)
    assert n[0] == want, f"observed {n[0]} vs {want}"
    for sd, ss in [(1500.0, 90_000.0), (77_777.0, 3_000.0), (150_000.0, 150_000.0)]:
        _, _, n, _ = recording_counts(dlt, rip, spn, dr, rs, shifts_d=[sd], shifts_s=[ss])
        want = _brute(dlt, rip, spn, dr, rs, sd, ss)
        assert n[0] == want, f"shift {(sd, ss)}: {n[0]} vs {want}"
    rec = triplet_null_by_recording({"A": dlt}, rip, {"B": spn}, dr, rs, n_iter=50, verbose=False)
    _, _, n, _ = recording_counts(dlt, rip, spn, dr, rs)
    assert rec["obs_DRS"].iloc[0] == n[0], "multi-area observed mismatch"
    assert np.isfinite(rec["null_DRS"].iloc[0]).all()
    print(f"triplet_null self-test passed (observed {want} at last shift)")


if __name__ == "__main__":
    _self_test()
