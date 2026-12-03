#!/usr/bin/env python3
"""Tabulate the scattered-moonlight levels, the near/far-sky scaling and the bright-limb count rates.

For each arm and fiber image, from the v0.5 extracted spectra (as in
turnbull_earthshine.py: BL and SKY interpolated to each DL mid-time, FAR
airglow rows removed), this script computes band levels B (sum over orders
of the mean over rows 2000-6000 outside the telluric windows, averaged over
the five DL frames; turnbull_earthshine.order_bands) of BL, DL, SKY, FAR,
DL - SKY, SKY - FAR and E = (DL - SKY) - (f - 1)(SKY - FAR), with the
adopted f of turnbull_f.csv, and the ratios that describe the scattered
moonlight:

- FAR / SKY: the dark-sky signal relative to the off-limb sky;
- (SKY - FAR) / BL: the scattered moonlight at the SKY position relative to
  the bright limb;
- f - 1: the excess of the scattered moonlight at the DL position over that
  at the SKY position, 60" farther out (f from turnbull_f.csv);
- f (SKY - FAR) / E: the scattered moonlight at the DL position relative to
  the earthshine, and (f (SKY - FAR) + FAR) / DL: the fraction of the DL
  signal that is not earthshine;
- (SKY - FAR) per SKY frame relative to the first SKY frame (time trend);
- BL per visit relative to the first visit (both 15 s frames of a visit
  averaged): changes of the bright-limb count rate between visits.

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 diag_scattered_light_levels.py TURNBULL_DIR OUT_CSV

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder (environment variable ES_ROOT, read by es_common.py).
TURNBULL_DIR : str
    Folder with turnbull_f.csv (turnbull_earthshine.py).
OUT_CSV : str
    Output table.

Returns
-------
None
    Writes OUT_CSV (columns arm, fiber, quantity, value) and prints it.
"""
import csv
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402


def band(x, tm, g):
    """Return the band level of one fiber group: sum over orders of the mean over rows 2000-6000 outside the telluric windows.

    Parameters
    ----------
    x : ndarray, shape (o, 4, n)
        Spectrum of o orders, 4 fiber groups and n rows (NaN where removed).
    tm : ndarray of bool, shape (o, 4, n)
        Telluric rows.
    g : int
        Fiber group.

    Returns
    -------
    float
        Band level (count rate, ADU/s), over the orders with at least 500
        finite rows.
    """
    s = 0.0
    for i in range(x.shape[0]):
        v, t = x[i, g, T.ROWS_C], tm[i, g, T.ROWS_C]
        ok = np.isfinite(v) & ~t
        if ok.sum() >= 500:
            s += float(np.mean(v[ok]))
    return s


def main(tdir, out_csv):
    """Compute the table; see the module docstring.

    Parameters
    ----------
    tdir : str
        Folder with turnbull_f.csv.
    out_csv : str
        Output table.

    Returns
    -------
    None
        Writes out_csv (columns arm, fiber, quantity, value) and prints its
        rows.
    """
    rows = E.frame_log()
    fcsv = list(csv.DictReader(open(os.path.join(tdir, "turnbull_f.csv"))))
    out = []

    def add(arm, fib, q, v):
        """Append one output row.

        Parameters
        ----------
        arm, fib, q : str
            Arm, fiber image and quantity.
        v : float or str
            Value (a float is written with 5 significant digits).

        Returns
        -------
        None
            Appends a dict to the enclosing list ``out``.
        """
        out.append(dict(arm=arm, fiber=fib, quantity=q, value=v if isinstance(v, str) else f"{v:.5g}"))

    for arm in ("b", "r"):
        A = E.ARMS[arm]
        frames, far = T.load_frames(rows, arm)
        ag = T.airglow_rows(far["flux"], far["var"])
        tm = T.telluric_mask(E.wavecal(arm)["wave"], arm)
        mean = lambda key: np.where(ag, np.nan, np.mean([fr[key] for fr in frames], axis=0))   # noqa: E731
        BL, DL, SKY = mean("bl"), mean("dl"), mean("sky")
        FAR = np.where(ag, np.nan, far["flux"])
        sky_frames = E.visits(rows, arm, "SKY")
        bl_visits = E.visits(rows, arm, "BL")
        for k, fib in enumerate(("F1", "F2", "F3", "F4")):
            g = E.FIBER_INDEX[arm][k]
            f = float([r for r in fcsv if r["arm"] == A and r["fiber"] == fib and r["what"] == "all frames"][0]["f"])
            b = {n: band(x, tm, g) for n, x in (("BL", BL), ("DL", DL), ("SKY", SKY), ("FAR", FAR), ("DL-SKY", DL - SKY),
                                                 ("SKY-FAR", SKY - FAR))}
            b["E"] = b["DL-SKY"] - (f - 1.0) * b["SKY-FAR"]
            add(A, fib, "f (adopted)", f)
            add(A, fib, "FAR / SKY", b["FAR"] / b["SKY"])
            add(A, fib, "(SKY - FAR) / BL", b["SKY-FAR"] / b["BL"])
            add(A, fib, "(DL - SKY) / BL", b["DL-SKY"] / b["BL"])
            add(A, fib, "(DL - SKY) / DL", b["DL-SKY"] / b["DL"])
            add(A, fib, "E / BL (no phase correction)", b["E"] / b["BL"])
            add(A, fib, "E / DL", b["E"] / b["DL"])
            add(A, fib, "scattered moonlight at DL, f (SKY - FAR), / E", f * b["SKY-FAR"] / b["E"])
            add(A, fib, "non-earthshine fraction of DL, (f (SKY - FAR) + FAR) / DL", (f * b["SKY-FAR"] + b["FAR"]) / b["DL"])
            skf = [band(np.where(ag, np.nan, s["flux"] - far["flux"]), tm, g) for s in sky_frames]
            add(A, fib, "(SKY - FAR) per SKY frame / first SKY frame", ", ".join(f"{x / skf[0]:.3f}" for x in skf))
            blv = [band(np.where(ag, np.nan, v["flux"]), tm, g) for v in bl_visits]
            add(A, fib, "BL per visit / first visit", ", ".join(f"{x / blv[0]:.3f}" for x in blv))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "fiber", "quantity", "value"]); w.writeheader(); w.writerows(out)
    for o in out:
        print(f"{o['arm']:5s} {o['fiber']} | {o['quantity']} | {o['value']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
