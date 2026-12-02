#!/usr/bin/env python3
"""Bound the earthshine share of DL - SKY from the depth of Earth's O2 A band.

DL - SKY = scattered moonlight (BL spectrum, LBT telluric O2 only) + earthshine
(which also carries Earth's own, much stronger O2 absorption). Between the
telluric lines (normalized BL > BLMIN), the ratio (DL - SKY)/BL inside the
band, relative to the same ratio just outside it, is q = (1 - f_E) + f_E T_E,
where T_E is Earth's own O2 transmission there. Since 0 <= T_E <= 1,
f_E >= 1 - q, and f_E = 1 - q where Earth's O2 absorbs the earthshine
completely. Uses the DL - SKY co-add and the mean BL of red order m = 80,
per fiber, with in-band window IN and continuum window OUT (vacuum Angstrom);
the error of each median comes from 200 bootstrap resamples of the pixels.

Usage
-----
python3 diag_o2_floor.py OUTCSV

Parameters
----------
OUTCSV : str
    Output table (fiber, window, q, q_err, f_E lower bound).

Returns
-------
None
    Writes OUTCSV and prints it.
"""
import csv
import os
import sys
import numpy as np
from scipy.ndimage import percentile_filter, uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

WINDOWS = {"P branch 7630-7665": (7630.0, 7665.0), "R branch 7596-7628": (7596.0, 7628.0)}
OUT = (7672.0, 7705.0)
BLMIN = 0.85


def main(outcsv):
    """Compute q per fiber and window; see the module docstring.

    Parameters
    ----------
    outcsv : str
        Output table path.
    """
    rng = np.random.default_rng(1)
    rows = E.frame_log()
    arm = "r"
    wc = E.wavecal(arm)
    i = int(np.flatnonzero(wc["m"] == 80)[0])
    bl = np.mean([x["flux"] for x in E.visits(rows, arm, "BL")], axis=0)[i]
    co = np.load(f"{E.ROOT}/work/products_{arm}.npz")["coadd"][i]
    out = []
    for k in range(4):
        g = E.FIBER_INDEX[arm][k]
        w = wc["wave"][i, g]
        b = bl[g]
        bn = b / percentile_filter(np.nan_to_num(b), 98, size=1201, mode="nearest")
        r = uniform_filter1d(np.nan_to_num(co[g]), 9) / uniform_filter1d(np.nan_to_num(b), 9)
        sel_out = (w > OUT[0]) & (w < OUT[1]) & (bn > BLMIN) & np.isfinite(r)
        for name, (lo, hi) in WINDOWS.items():
            sel_in = (w > lo) & (w < hi) & (bn > BLMIN) & np.isfinite(r)
            q = np.median(r[sel_in]) / np.median(r[sel_out])
            boots = [np.median(rng.choice(r[sel_in], sel_in.sum())) / np.median(rng.choice(r[sel_out], sel_out.sum()))
                     for _ in range(200)]
            qe = float(np.std(boots))
            out.append(dict(fiber=f"F{k + 1}", window=name, n_in=int(sel_in.sum()), n_out=int(sel_out.sum()),
                            q=f"{q:.3f}", q_err=f"{qe:.3f}", f_E_lower_bound=f"{1 - q:.3f}"))
            print(f"F{k + 1} {name}: q = {q:.3f} +- {qe:.3f} (n_in {sel_in.sum()}, n_out {sel_out.sum()})  ->  f_E >= {1 - q:.3f}")
    with open(outcsv, "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(out[0].keys())); wtr.writeheader(); wtr.writerows(out)


if __name__ == "__main__":
    main(sys.argv[1])
