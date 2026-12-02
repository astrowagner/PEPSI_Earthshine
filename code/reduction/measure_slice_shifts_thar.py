#!/usr/bin/env python3
"""Measure each slice's offset along the dispersion from an extracted ThAr frame.

The 28 slices of a PEPSI D100 order form four groups of seven (one group per
fiber; slots 7g..7g+6 for group g). The groups' spectra are offset from one
another along the dispersion by tens to hundreds of rows, and in the red arm
the slices within a group are also staggered by ~2 rows per slot. This
measures, per order, (1) the shift of every slot against the middle slot of
its group (lags up to +/-15 rows) and (2) the shift of each group's middle slot
against slot 3 (lags up to +/-MAXLAG rows), from FFT cross-correlations of
sqrt-compressed, continuum-subtracted ThAr slice spectra over cropped rows
300-7800 with a parabolic peak. A slice's shift is the sum of the two. Values
with a weak correlation (peak below PMIN) are replaced by the median over
orders for that slot.

Usage
-----
python3 measure_slice_shifts_thar.py ARM EXTRACTED_THAR_NPZ

Parameters
----------
ARM : str
    "r" or "b".
EXTRACTED_THAR_NPZ : str
    Output of pepsi_extract.py for a ThAr (comp) frame, extracted without shifts.

Returns
-------
None
    Writes work/slice_shifts_<ARM>.npz with ``shift`` (rows per slice; slice k
    is sampled at row + shift[k] to align it with slot 3 of its order),
    ``intra``/``inter`` (the two parts), ``peak_intra``/``peak_inter``,
    ``order`` and ``slot``; prints the per-slot medians and scatter.
"""
import sys
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import fftconvolve

MAXLAG, R0, R1, PMIN = 600, 300, 7800, 0.3
arm, path = sys.argv[1], sys.argv[2]
d = np.load(path)
flux, order, slot = d["flux"].astype(np.float64), d["order"], d["slot"]
hp = np.empty_like(flux)
for k in range(flux.shape[0]):
    f = np.nan_to_num(flux[k])
    c = median_filter(f, size=101, mode="nearest")
    hp[k] = np.sqrt(np.clip(f - c, 0, None))


def xshift(ref, sig, maxlag):
    """Return (shift, peak): rows to add to sig's row index to align it with ref.

    Parameters
    ----------
    ref, sig : ndarray, shape (n,)
        High-passed spectra; n detector rows.
    maxlag : int
        Largest lag searched, in rows.

    Returns
    -------
    shift : float
        Parabola-refined lag in rows.
    peak : float
        Normalized correlation at the peak.
    """
    a = ref[R0:R1]; b = sig[R0:R1]
    a = (a - a.mean()) / (a.std() + 1e-30); b = (b - b.mean()) / (b.std() + 1e-30)
    cc = fftconvolve(b, a[::-1], mode="full") / a.size
    mid = a.size - 1
    w = cc[mid - maxlag:mid + maxlag + 1]
    i = int(np.argmax(w))
    dd = 0.5 * (w[i - 1] - w[i + 1]) / (w[i - 1] - 2 * w[i] + w[i + 1]) if 0 < i < w.size - 1 else 0.0
    return (i - maxlag) + dd, w[i]


ns = flux.shape[0]
intra = np.full(ns, np.nan); inter = np.full(ns, np.nan); p_in = np.zeros(ns); p_gr = np.zeros(ns)
for o in np.unique(order):
    idx = np.flatnonzero(order == o)
    by_slot = {int(slot[k]): k for k in idx}
    if 3 not in by_slot:
        continue
    for g in range(4):
        r = by_slot.get(7 * g + 3)
        if r is None:
            continue
        s_g, pk_g = (0.0, 1.0) if g == 0 else xshift(hp[by_slot[3]], hp[r], MAXLAG)
        for s in range(7 * g, 7 * g + 7):
            k = by_slot.get(s)
            if k is None:
                continue
            si, pi = xshift(hp[r], hp[k], 15)
            intra[k], p_in[k] = si, pi
            inter[k], p_gr[k] = s_g, pk_g
med_in = np.array([np.nanmedian(intra[(slot == s) & (p_in > PMIN)]) if ((slot == s) & (p_in > PMIN)).sum() >= 3 else np.nan for s in range(28)])
grp = slot // 7
med_gr = np.array([np.nanmedian(inter[(grp == g) & (slot % 7 == 3) & (p_gr > PMIN)]) if ((grp == g) & (slot % 7 == 3) & (p_gr > PMIN)).sum() >= 3 else np.nan for g in range(4)])
sl = np.clip(slot, 0, 27)
use_in = np.where((p_in > PMIN) & np.isfinite(intra), intra, med_in[sl])
use_gr = np.where((p_gr > PMIN) & np.isfinite(inter), inter, med_gr[np.clip(grp, 0, 3)])
shift = np.nan_to_num(use_in + use_gr)
np.savez(f"work/slice_shifts_{arm}.npz", shift=shift, intra=use_in, inter=use_gr, peak_intra=p_in, peak_inter=p_gr, order=order, slot=slot)
print(f"{arm}: intra-group median shift by slot (rows):", np.round(med_in, 2).tolist())
print(f"{arm}: group offsets vs group 0, median over orders (rows):", np.round(med_gr, 1).tolist())
for g in range(4):
    m = (grp == g) & (slot % 7 == 3)
    print(f"   group {g}: per-order offsets", np.round(inter[m], 1).tolist(), "peaks", np.round(p_gr[m], 2).tolist())
