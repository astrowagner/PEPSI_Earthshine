#!/usr/bin/env python3
"""Trace the fiber slices of PEPSI orders on a summed bright-limb (BL) image.

The PEPSI image slicers place about 28 slices across each order (four groups
of slices, one group per fiber). The "traces" calibration frames of this night
fill the slicer field continuously and show no slice peaks, so the slices are
traced on the sum of the eight 15-s BL frames, which illuminate every slice.
Peaks are found at a reference row and followed in steps of STEP rows: each
order's shift between steps comes from a cross-correlation of its profile,
searched within +/-4 px of the previous step's shift (the traces move up to
~9 px per 100 rows, more than half the ~19 px slice spacing), then each slice
is re-centroided. Each slice is fit with a polynomial in t = (row - T0) / TS.
Peaks closer than MIN_SEP pixels are merged (the fainter is dropped). Slices
are grouped into orders at gaps wider than ORDER_GAP pixels (see below) and numbered by slot 0..NSLOT-1
across the order; a partial order at the left detector edge gets the last
slots, so a slot means the same slicer position in every order. Which fiber
each slot belongs to is not determined here.

Usage
-----
python3 pepsi_trace.py ARM [ORDER_GAP]

Parameters
----------
ARM : str
    "r" or "b"; reads work/blsum_<ARM>.npy and writes work/traces_<ARM>.npz.
ORDER_GAP : float, default 27 for "r", 60 for "b"
    Minimum gap in px between the last slice of one order and the first slice
    of the next. In the blue arm the last 7-8 slices of an order sit behind a
    ~45 px gap and orders are 75 px or more apart; in the red arm slices are
    evenly spaced at ~19 px and orders are 34 px or more apart.

Returns
-------
None
    Writes work/traces_<ARM>.npz with ``coef`` (slice polynomial coefficients,
    shape (s, DEG+1); s is the number of slices), ``order`` and ``group``
    (order index and slot 0..NSLOT-1 per slice), ``rms`` (fit rms per slice in px),
    ``rows``/``xs`` (tracked positions; xs has shape (s, number of sample rows))
    and ``T0``/``TS`` (row normalization of the polynomials).
"""
import sys
import numpy as np
from scipy.signal import find_peaks

REF_ROW, STEP, HALF = 4500, 50, 12
T0, TS = 4000.0, 4000.0          # row normalization for the polynomial fits: t = (row - T0) / TS
MIN_SEP, NSLOT, DEG = 10.0, 28, 4


def profile(img, r):
    """Return the median cross-dispersion profile over rows r-HALF..r+HALF, NaN set to 0.

    Parameters
    ----------
    img : ndarray, shape (n, m)
        Image; n rows along the dispersion, m columns.
    r : int
        Central row.

    Returns
    -------
    ndarray, shape (m,)
        Profile.
    """
    return np.nan_to_num(np.nanmedian(img[max(r - HALF, 0):r + HALF + 1], axis=0))


def centroid(p, x0, w=4):
    """Return the flux-weighted centroid of p within x0 +/- w after removing the local minimum.

    Parameters
    ----------
    p : ndarray, shape (m,)
        Profile.
    x0 : float
        Starting position in px.
    w : int, default 4
        Half-width of the window in px.

    Returns
    -------
    float
        Centroid in px, or x0 if the window holds no flux.
    """
    i0 = int(round(x0))
    seg = p[i0 - w:i0 + w + 1]
    if seg.size < 2 * w + 1:
        return x0
    seg = seg - seg.min()
    s = seg.sum()
    return x0 if s <= 0 else i0 - w + float(np.sum(np.arange(2 * w + 1) * seg) / s)


def main(arm, order_gap=None):
    """Trace, fit and organize all slices of one arm.

    Parameters
    ----------
    arm : str
        "r" or "b".
    order_gap : float or None, default None
        Order gap in px; None means 27 for "r" and 60 for "b".
    """
    gap_limit = float(order_gap) if order_gap is not None else (27.0 if arm == "r" else 60.0)
    img = np.load(f"work/blsum_{arm}.npy")
    nrow = img.shape[0]
    p0 = profile(img, REF_ROW)
    pk, _ = find_peaks(p0, distance=7, prominence=0.02 * np.percentile(p0, 99.5))
    pk = np.array([centroid(p0, x) for x in pk])
    keep = np.ones(pk.size, bool)
    for i in range(1, pk.size):
        if pk[i] - pk[i - 1] < MIN_SEP:
            weaker = i if p0[int(round(pk[i]))] < p0[int(round(pk[i - 1]))] else i - 1
            keep[weaker] = False
    pk = pk[keep]
    gaps = np.diff(pk)
    order = np.r_[0, np.cumsum(gaps > gap_limit)]
    group = np.zeros_like(order)
    for o in np.unique(order):
        idx = np.flatnonzero(order == o)
        group[idx] = np.arange(idx.size) + (NSLOT - idx.size if (o == 0 and idx.size < NSLOT) else 0)
    rows = np.arange(REF_ROW % STEP + HALF, nrow - HALF, STEP)
    iref = int(np.argmin(np.abs(rows - REF_ROW)))
    xs = np.full((pk.size, rows.size), np.nan)
    xs[:, iref] = pk
    for direction in (+1, -1):
        prev = pk.copy()
        rng = range(iref + 1, rows.size) if direction > 0 else range(iref - 1, -1, -1)
        last_p = p0
        lag = {o: 0 for o in np.unique(order)}
        for j in rng:
            p = profile(img, rows[j])
            cur = prev.copy()
            for o in np.unique(order):
                idx = np.flatnonzero(order == o)
                if not np.isfinite(prev[idx]).any():
                    continue
                lo, hi = int(np.nanmin(prev[idx])) - 20, int(np.nanmax(prev[idx])) + 21
                if lo < 30 or hi > p.size - 30:
                    cur[idx] = np.nan
                    continue
                ref = last_p[lo:hi] - np.median(last_p[lo:hi])
                best, bs = lag[o], -np.inf
                for s in range(lag[o] - 4, lag[o] + 5):
                    seg = p[lo + s:hi + s] - np.median(p[lo + s:hi + s])
                    c = float(np.dot(ref, seg))
                    if c > bs:
                        bs, best = c, s
                lag[o] = best
                cur[idx] = [centroid(p, x + best) if np.isfinite(x) else np.nan for x in prev[idx]]
            xs[:, j] = cur
            prev, last_p = cur, p
    coef = np.zeros((pk.size, DEG + 1)); rms = np.zeros(pk.size)
    t = (rows - T0) / TS
    for k in range(pk.size):
        ok = np.isfinite(xs[k])
        if ok.sum() < DEG + 5:
            coef[k] = np.nan; rms[k] = np.nan
            continue
        c = np.polyfit(t[ok], xs[k, ok], DEG)
        res = xs[k, ok] - np.polyval(c, t[ok])
        good = np.abs(res) < 5 * max(1.4826 * np.median(np.abs(res)), 0.05)
        c = np.polyfit(t[ok][good], xs[k, ok][good], DEG)
        coef[k] = c
        rms[k] = np.std(xs[k, ok][good] - np.polyval(c, t[ok][good]))
    np.savez(f"work/traces_{arm}.npz", coef=coef, order=order, group=group, rms=rms, rows=rows, xs=xs, ref_x=pk, T0=T0, TS=TS)
    n_per_order = np.bincount(order)
    print(f"{arm}: {pk.size} slices in {order.max() + 1} orders; slices per order {n_per_order.tolist()}")
    print(f"{arm}: fit rms median {np.nanmedian(rms):.3f} px, 95th pct {np.nanpercentile(rms, 95):.3f} px, max {np.nanmax(rms):.3f} px; "
          f"rows tracked per slice median {int(np.median(np.isfinite(xs).sum(1)))} of {rows.size}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
