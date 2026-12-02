#!/usr/bin/env python3
"""Assign every image-slicer slice to its fiber group from the ThAr spectrum, and measure its offset.

pepsi_extract.py originally put slot k of an order in fiber group k // 7. In
some orders the traced slots are displaced by one at a group boundary (for
example blue order 8, slot 20 carries the group-3 fiber), so that group's
spectrum mixed in one slice of the neighboring fiber, whose wavelength zero
point is ~75 rows away. For each order this script builds a reference ThAr
spectrum per group from its three central slots (7g+2 to 7g+4; square root of
the positive part of the high-passed spectrum), cross-correlates every slice
with each reference over lags of +-LAG rows, and assigns the slice to the
group with the highest peak if that peak is at least PEAK_MIN (0.6) and no
other group's peak exceeds SECOND_MAX (0.4; unrelated groups give 0.1-0.3,
so a higher second peak means the slice mixes two fibers); otherwise the
slice is excluded (group -1). The lag of
the peak (parabola-refined) is the slice's first offset from its group's
center, with the sign used by pepsi_extract.py (sample slice k at
row + shift[k]). The offsets are then refined NITER times against a
leave-one-out reference made of the group's other slices aligned with the
current offsets, keeping the median offset of the three central slots fixed;
slices with |offset| > MAXSHIFT rows are excluded. These offsets replace the
``intra`` values of work/slice_shifts_<arm>.npz in pepsi_extract.py: they agree
with them in CD6, but in CD3 the old values missed the ~1.7-row-per-slot
staircase, which had blurred the blue spectra by up to +-4 rows.

Usage
-----
python3 slice_groups.py ARM THAR_CAL_NPZ

Parameters
----------
ARM : str
    "r" or "b".
THAR_CAL_NPZ : str
    Per-slice ThAr extraction (work/extract_cal/<frame>.npz with ``flux``,
    ``order`` and ``slot``), made with the traces of pepsi_extract.centers.

Returns
-------
None
    Writes work/slice_groups_<ARM>.npz with ``order``, ``slot``, ``group``
    (assigned group, -1 = excluded), ``shift`` (refined offset, rows) and
    ``peak`` (shape (s, 4): first-pass correlation peak with each group's
    reference; s slices), and prints every slice whose assignment differs
    from slot // 7 and the comparison with the old offsets.
"""
import os
import sys
import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pepsi_extract as PE  # noqa: E402

LAG = 25
PEAK_MIN = 0.6
SECOND_MAX = 0.4
NITER = 3
MAXSHIFT = 15.0


def hp(x):
    """Return sqrt of the positive part of a ThAr spectrum minus its 101-row running median.

    Parameters
    ----------
    x : ndarray, shape (n,)
        Slice spectrum.

    Returns
    -------
    ndarray, shape (n,)
        Transformed spectrum (lines kept, brightest lines damped).
    """
    x = np.nan_to_num(x)
    return np.sqrt(np.clip(x - median_filter(x, 101, mode="nearest"), 0, None))


def xcorr(a, b, maxlag=LAG):
    """Return the normalized cross-correlation peak of b against a and its lag.

    Parameters
    ----------
    a, b : ndarray, shape (n,)
        Reference and slice spectra (hp-transformed).
    maxlag : int, default LAG
        Largest lag tried, rows.

    Returns
    -------
    peak : float
        Highest normalized correlation.
    lag : float
        Lag L (parabola-refined) at which b(row) matches a(row + L); the
        extraction samples the slice at row - L to align it with a.
    """
    lags = np.arange(-maxlag, maxlag + 1)
    cc = np.array([np.dot(a[max(0, L):a.size + min(0, L)], b[max(0, -L):b.size - max(0, L)]) for L in lags])
    cc /= np.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-30
    j = int(np.argmax(cc))
    lag = float(lags[j])
    if 0 < j < cc.size - 1:
        den = cc[j - 1] - 2 * cc[j] + cc[j + 1]
        if den < 0:
            lag += 0.5 * (cc[j - 1] - cc[j + 1]) / den
    return float(cc[j]), lag


def main(arm, cal):
    """Assign the slices; see the module docstring.

    Parameters
    ----------
    arm : str
        "r" or "b".
    cal : str
        Per-slice ThAr extraction.
    """
    xc, order, slot = PE.centers(arm)
    z = np.load(cal)
    assert np.array_equal(z["order"], order) and np.array_equal(z["slot"], slot), "slice list differs from the traces"
    F = z["flux"]
    ns = order.size
    group = np.full(ns, -1); shift = np.zeros(ns); peak = np.zeros((ns, 4))
    old = np.load(f"work/slice_shifts_{arm}.npz")["intra"]
    for o in np.unique(order):
        idx = np.flatnonzero(order == o)
        refs = []
        for g in range(4):
            k = idx[(slot[idx] >= 7 * g + 2) & (slot[idx] <= 7 * g + 4)]
            refs.append(hp(np.nansum(F[k], axis=0)) if k.size else None)
        for k in idx:
            b = hp(F[k])
            res = [xcorr(r, b) if r is not None else (0.0, 0.0) for r in refs]
            pk = np.array([r[0] for r in res])
            peak[k] = pk
            srt = np.sort(pk)[::-1]
            g = int(np.argmax(pk))
            if srt[0] >= PEAK_MIN and srt[1] <= SECOND_MAX:
                group[k] = g
                shift[k] = -res[g][1]
    # refine the offsets: leave-one-out reference of all the group's slices, aligned with the current offsets
    rows = np.arange(F.shape[1], dtype=float)
    def aligned(k, sh):
        """Return slice k's spectrum sampled at row + sh (aligned to its group)."""
        return np.interp(rows + sh, rows, np.nan_to_num(F[k]), left=0.0, right=0.0)
    for it in range(NITER):
        new_shift = shift.copy()
        for o in np.unique(order):
            idx = np.flatnonzero(order == o)
            for g in range(4):
                members = idx[group[idx] == g]
                if members.size < 3:
                    continue
                al = {k: aligned(k, shift[k]) for k in members}
                tot = np.sum([al[k] for k in members], axis=0)
                for k in members:
                    pk, lag = xcorr(hp(tot - al[k]), hp(F[k]))
                    new_shift[k] = -lag
                # zero point: the median offset of the three central slots stays where it was
                cen = members[(slot[members] >= 7 * g + 2) & (slot[members] <= 7 * g + 4)]
                if cen.size:
                    new_shift[members] += np.median(shift[cen]) - np.median(new_shift[cen])
        change = np.abs(new_shift - shift)[group >= 0]
        shift = new_shift
        print(f"   refinement {it + 1}: median |change| {np.median(change):.3f} rows, max {change.max():.2f}")
    wild = (group >= 0) & (np.abs(shift) > MAXSHIFT)
    if wild.any():
        print(f"   {wild.sum()} slices with |shift| > {MAXSHIFT} rows excluded")
        group[wild] = -1
    moved = np.flatnonzero(group != slot // 7)
    print(f"{arm}: {ns} slices; {np.sum(group == slot // 7)} keep slot // 7, {np.sum((group >= 0) & (group != slot // 7))} reassigned, "
          f"{np.sum(group < 0)} excluded")
    for k in moved:
        print(f"   order {order[k]:2d} slot {slot[k]:2d}: slot//7 = {slot[k] // 7} -> group {group[k]:2d}; peaks with groups 0-3 "
              f"{np.round(peak[k], 2)}; shift {shift[k]:+.2f} rows")
    same = (group == slot // 7)
    d = shift[same] - old[same]
    print(f"   shifts of unchanged slices vs slice_shifts_{arm}.npz intra: median {np.median(d):+.3f}, rms {np.std(d):.3f} rows")
    np.savez(f"work/slice_groups_{arm}.npz", order=order, slot=slot, group=group, shift=shift, peak=peak)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
