#!/usr/bin/env python3
"""Measure each slice's offset along the dispersion from the summed bright-limb frames (superseded).

SUPERSEDED by measure_slice_shifts_thar.py, whose output pepsi_extract.py
uses. The bright-limb solar lines gave low correlation peaks and shifts
clipped at the lag limit, and could not see the ~70-row offsets between fiber
groups. Kept for the record; it now writes work/slice_shifts_<ARM>_blsum.npz
so it cannot overwrite the ThAr-based file.

Image-slicer slices of one order are separate spectra that need not share a
wavelength zero point. This extracts every slice from work/blsum_<ARM>.npy
(the mean of the eight 15-s BL frames, ADU/s) with the same background and
boxcar as pepsi_extract.py, high-passes each slice spectrum (divide by a 301-row
running median), and cross-correlates it with the median high-passed spectrum
of its order over cropped rows 500-7600. The peak of the cross-correlation,
refined with a parabola, is the slice's shift in rows; its sign is such that
pepsi_extract.py samples slice k at row + shift[k] to align it with the order.

Usage
-----
python3 measure_slice_shifts.py ARM

Parameters
----------
ARM : str
    "r" or "b".

Returns
-------
None
    Writes work/slice_shifts_<ARM>_blsum.npz with ``shift`` (rows, one per slice
    kept by pepsi_extract.centers), ``order``, ``slot`` and ``peak`` (the
    normalized cross-correlation peak); prints a summary.
"""
import os
import sys
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pepsi_extract import centers, background, boxcar, HW
from pepsi_io import NROW

arm = sys.argv[1]
img = np.load(f"work/blsum_{arm}.npy")
xc, order, slot = centers(arm)
bg = background(img, xc)
sub = np.nan_to_num(img - bg)
cum = np.zeros((sub.shape[0], sub.shape[1] + 1)); np.cumsum(sub, axis=1, out=cum[:, 1:])
flux = np.array([boxcar(cum, x + 0.5 - HW, x + 0.5 + HW) for x in xc])
r0, r1, maxlag = 500, 7600, 6
hp = np.empty_like(flux)
for k in range(flux.shape[0]):
    cont = median_filter(flux[k], size=301, mode="nearest")
    hp[k] = np.where(cont > 0, flux[k] / np.where(cont > 0, cont, 1) - 1, 0)
shift = np.zeros(flux.shape[0]); peak = np.zeros(flux.shape[0])
lags = np.arange(-maxlag, maxlag + 1)
for o in np.unique(order):
    idx = np.flatnonzero(order == o)
    ref = np.median(hp[idx], axis=0)[r0:r1]
    ref = ref - ref.mean()
    for k in idx:
        cc = np.array([np.dot(ref, hp[k, r0 + L:r1 + L] - hp[k, r0 + L:r1 + L].mean()) for L in lags])
        cc /= (np.linalg.norm(ref) * np.linalg.norm(hp[k, r0:r1] - hp[k, r0:r1].mean()) + 1e-30)
        i = int(np.argmax(cc))
        if 0 < i < lags.size - 1:
            d = 0.5 * (cc[i - 1] - cc[i + 1]) / (cc[i - 1] - 2 * cc[i] + cc[i + 1])
        else:
            d = 0.0
        shift[k] = lags[i] + d; peak[k] = cc[i]
np.savez(f"work/slice_shifts_{arm}_blsum.npz", shift=shift, order=order, slot=slot, peak=peak)
good = peak > 0.5
print(f"{arm}: {flux.shape[0]} slices; cc peak median {np.median(peak):.3f} (>0.5: {good.sum()}); "
      f"shift rows: median {np.median(shift[good]):+.3f}, rms {np.std(shift[good]):.3f}, range {shift[good].min():+.2f}..{shift[good].max():+.2f}")
for o in np.unique(order)[1:4]:
    idx = np.flatnonzero(order == o)
    print(f"  order {o}: shifts by slot", np.round(shift[idx], 2).tolist())
