#!/usr/bin/env python3
"""Test the faint-frame velocity offsets for a readout (charge-transfer) origin.

The cropped rows below 3780 are read by the lower amplifiers and the rows
above by the upper ones, so charge is transferred in opposite directions along
the dispersion in the two halves of every order; a charge-transfer effect
shifts faint-frame lines in opposite directions there. This script repeats
the SKY vs BL(t) and DL vs BL(t) template fits of measure_velocities.py
separately on rows 200-3700 and 3860-ROWS[arm][1], per arm and fiber,
combining orders and frames, and prints both halves with their difference.

Usage
-----
python3 diag_halves.py OUTCSV

Parameters
----------
OUTCSV : str
    Output table (arm, kind, fiber, lower-half and upper-half velocities and
    errors, difference).

Returns
-------
None
    Writes OUTCSV and prints it.
"""
import csv
import os
import sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import measure_velocities as MV  # noqa: E402

HALVES = {"lower": (200, 3700), "upper": (3860, None)}
_G = {}


def _task(key):
    """Fit one (job, order, group, half) in a worker.

    Parameters
    ----------
    key : tuple
        (job index, order index, group, half name).

    Returns
    -------
    tuple of float
        Velocity and error (m/s), NaN if unusable.
    """
    j, i, g, half = key
    D, Dv, T, Tv = _G["jobs"][j][2:6]
    lnw = _G["lnw"][i, g]
    lo, hi = HALVES[half]
    hi = hi or MV.ROWS[_G["arm"]][1]
    m = np.zeros(E.NROW, bool); m[lo:hi] = True
    m &= ~_G["tell"][i, g]
    if m.sum() < 500 or not np.all(np.isfinite(lnw)):
        return np.nan, np.nan
    r = MV.fit_velocity(lnw, D[i, g], Dv[i, g], T[i, g], Tv[i, g], m)
    return r["v"], r["err"]


def main(outcsv):
    """Run the split fits; see the module docstring.

    Parameters
    ----------
    outcsv : str
        Output table path.
    """
    rows = E.frame_log()
    out = []
    for arm in ("r", "b"):
        wc = E.wavecal(arm)
        tell = np.zeros(wc["wave"].shape, bool)
        for lo, hi in E.TELLURIC[arm]:
            tell |= (wc["wave"] >= lo) & (wc["wave"] <= hi)
        bl = E.visits(rows, arm, "BL")
        jobs = []
        for r in rows:
            if r["arm_key"] == arm and r["target"] in ("SKY", "DL"):
                T, Tv, _, _ = E.interp_time(r["mjd"], [x["mjd"] for x in bl], [x["flux"] for x in bl], [x["var"] for x in bl])
                fl, va = E.load_spec(r["name"])
                jobs.append((r["target"], r["name"], fl, va, T, Tv))
        _G.update(jobs=jobs, lnw=np.log(wc["wave"]), tell=tell, arm=arm)
        keys = [(j, i, g, h) for j in range(len(jobs)) for i in range(15) for g in range(4) for h in HALVES]
        with Pool(2) as pool:
            res = dict(zip(keys, pool.map(_task, keys, chunksize=8)))
        for kind in ("SKY", "DL"):
            for k in range(4):
                g = E.FIBER_INDEX[arm][k]
                vals = {}
                for h in HALVES:
                    v = np.array([res[(j, i, g, h)][0] for j in range(len(jobs)) if jobs[j][0] == kind for i in range(15)])
                    e = np.array([res[(j, i, g, h)][1] for j in range(len(jobs)) if jobs[j][0] == kind for i in range(15)])
                    vals[h] = MV.combine(v, e)
                d = vals["upper"][0] - vals["lower"][0]
                de = np.hypot(vals["upper"][1], vals["lower"][1])
                out.append(dict(arm=E.ARMS[arm], kind=f"{kind} vs BL(t)", fiber=f"F{k + 1}",
                                lower_rows_ms=f"{vals['lower'][0]:.1f}", lower_err_ms=f"{vals['lower'][1]:.1f}",
                                upper_rows_ms=f"{vals['upper'][0]:.1f}", upper_err_ms=f"{vals['upper'][1]:.1f}",
                                upper_minus_lower_ms=f"{d:.1f}", diff_err_ms=f"{de:.1f}"))
                print(f"{E.ARMS[arm]:4s} {kind:3s} vs BL  F{k + 1}: rows 200-3700 {vals['lower'][0]:7.1f} +- {vals['lower'][1]:5.1f}   "
                      f"rows 3860-end {vals['upper'][0]:7.1f} +- {vals['upper'][1]:5.1f}   upper - lower {d:7.1f} +- {de:5.1f} m/s", flush=True)
    with open(outcsv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main(sys.argv[1])
