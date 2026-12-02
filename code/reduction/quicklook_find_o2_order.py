#!/usr/bin/env python3
"""Find the CD6 order with the densest absorption-line forest (the O2 A band) in a BL frame.

Traces every order found at trimmed row 6000 of the bright-limb frame, sums
each order across its slices at every row, and scores the order by the median
absolute high-pass residual relative to its smooth level over rows 2000-9000.
Prints the scores and the trace-center column at row 6000 of the best order.

Usage
-----
python3 quicklook_find_o2_order.py BL_FILE

Parameters
----------
BL_FILE : str
    Raw PEPSI red-arm bright-limb frame.

Returns
-------
None
    Prints the score per order; writes nothing.
"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from quicklook_earthshine import trimmed, segments

bl, _ = trimmed(sys.argv[1])
prof = np.convolve(np.median(bl[5980:6020], axis=0), np.ones(61) / 61, mode="same")
segs = segments(prof, 0.3 * np.percentile(prof, 99))
rows = np.arange(2000, 9000)
for s, e in segs:
    c0 = 0.5 * (s + e); half = 0.5 * (e - s)
    centers = {}
    c = c0
    for r in list(range(6000, 9050, 50)) + list(range(5950, 1950, -50)):
        if r == 5950:
            c = centers[6000]
        p = np.median(bl[r - 10:r + 10], axis=0)
        lo, hi = max(int(c - half - 60), 0), min(int(c + half + 60), 10560)
        w = np.clip(p[lo:hi] - np.median(p[lo:hi]), 0, None)
        if w.sum() > 0:
            c = lo + np.sum(np.arange(hi - lo) * w) / np.sum(w)
        centers[r] = c
    rr = np.array(sorted(centers)); coef = np.polyfit(rr, [centers[r] for r in rr], 3)
    xc = np.round(np.polyval(coef, rows)).astype(int)
    hw = int(half)
    spec = np.array([bl[y, max(x - hw, 0):x + hw + 1].sum() for y, x in zip(rows, xc)])
    smooth = np.convolve(spec, np.ones(201) / 201, mode="same")
    good = (rows < 5230) | (rows > 5330)
    score = np.median(np.abs(spec - smooth)[good][200:-200] / smooth[good][200:-200])
    print(f"order at col {c0:7.1f} (row 6000): score {score:.4f}  trace x(2000)={xc[0]} x(8999)={xc[-1]}")
