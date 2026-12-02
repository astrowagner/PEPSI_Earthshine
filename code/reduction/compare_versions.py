#!/usr/bin/env python3
"""Compare the headline results of two runs of the reduction (e.g. v0.3 with v0.5).

v0.3 used the median background, v0.4 the amplifier-wise background
(pepsi_extract.py), and v0.5 adds the registration of F1, F3 and F4 to F2
(wavecal_register.py).

Reads the products of two reduction folders (each with work/ and
reduced_local/ as written by run_reduction_20261130.sh) and tabulates,
for each arm:

1. Every row of reduced_local/velocity_global.csv (stacked velocities of
   DL - SKY, DL and SKY against BL(t), the earthshine fraction f_E for all
   frames and each half of the night, per-frame f_E and the linear f_E(t)
   fit), with values and errors from both runs.
2. The O2 A-band lower bounds on f_E (reduced_local/diag_o2_floor.csv).
3. The median measured S/N of the DL - SKY spectra per fiber
   (reduced_local/sn_table.csv, rows with target DL-SKY).
4. The broad-band co-added (DL - SKY)/BL ratio in 50-row bins
   (work/products_<arm>.npz, ratio_binned[-1], fibers F1-F4 averaged with
   inverse-variance weights): the robust scatter (1.4826 MAD) of each order
   normalized by its median, and the median |ln(r1/r2)| where adjacent
   orders overlap in wavelength, on a 1 A grid.

Usage
-----
python3 compare_versions.py ROOT_A ROOT_B OUT_CSV

Parameters
----------
ROOT_A, ROOT_B : str
    Reduction folders of the two runs (labeled "A" and "B" in the table).
OUT_CSV : str
    Output table.

Returns
-------
None
    Writes OUT_CSV (columns arm, quantity, detail, A, B) and prints it.
"""
import csv
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402


def read_csv(path):
    """Return the rows of a CSV file as dictionaries.

    Parameters
    ----------
    path : str
        CSV file.

    Returns
    -------
    list of dict
        Rows.
    """
    with open(path) as fh:
        return list(csv.DictReader(fh))


def robust_scatter(x):
    """Return 1.4826 times the median absolute deviation of the finite values.

    Parameters
    ----------
    x : ndarray
        Values.

    Returns
    -------
    float
        Robust scatter (NaN without finite values).
    """
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


def ratio_metrics(root, arm):
    """Return the scatter and order-overlap consistency of the binned co-added (DL - SKY)/BL ratio.

    Parameters
    ----------
    root : str
        Reduction folder.
    arm : str
        "r" or "b".

    Returns
    -------
    scatter : float
        Median over orders of the robust scatter of the fiber-averaged,
        order-normalized ratio (bins 3 to n - 4, n bins per order).
    overlap : float
        Median |ln(r1/r2)| over 1 A bins shared by adjacent orders.
    """
    z = np.load(f"{root}/work/products_{arm}.npz")
    r, e, w = z["ratio_binned"][-1], z["ratio_err_binned"][-1], z["wave_binned"]     # (15, 4, nbin)
    wt = np.where(np.isfinite(r) & np.isfinite(e) & (e > 0), 1.0 / np.where(e > 0, e, 1.0) ** 2, 0.0)
    rf = np.sum(np.where(wt > 0, r, 0.0) * wt, axis=1) / np.where(wt.sum(axis=1) > 0, wt.sum(axis=1), np.nan)
    wf = np.nanmean(w, axis=1)
    sc = [robust_scatter(rf[o, 3:-3] / np.nanmedian(rf[o, 3:-3])) for o in range(rf.shape[0])]
    logs = []
    for o in range(rf.shape[0] - 1):
        a, b = wf[o, 3:-3], wf[o + 1, 3:-3]
        lo, hi = max(np.nanmin(a), np.nanmin(b)), min(np.nanmax(a), np.nanmax(b))
        if not hi > lo + 2:
            continue
        grid = np.arange(np.ceil(lo), np.floor(hi) + 1e-9, 1.0)
        ya, yb = rf[o, 3:-3], rf[o + 1, 3:-3]
        ka, kb = np.isfinite(a) & np.isfinite(ya), np.isfinite(b) & np.isfinite(yb)
        if ka.sum() < 2 or kb.sum() < 2:
            continue
        ia, ib = np.argsort(a[ka]), np.argsort(b[kb])
        ra = np.interp(grid, a[ka][ia], ya[ka][ia], left=np.nan, right=np.nan)    # finite bins only; no extrapolation
        rb = np.interp(grid, b[kb][ib], yb[kb][ib], left=np.nan, right=np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            logs += list(np.abs(np.log(ra / rb)))
    logs = np.array(logs)
    return float(np.nanmedian(sc)), float(np.nanmedian(logs)) if np.isfinite(logs).any() else np.nan


def main(root_a, root_b, out_csv):
    """Build the comparison table; see the module docstring.

    Parameters
    ----------
    root_a, root_b : str
        Reduction folders.
    out_csv : str
        Output table.
    """
    rows = []
    va = read_csv(f"{root_a}/reduced_local/velocity_global.csv")
    vb = {(r["arm"], r["kind"], r["frames"]): r for r in read_csv(f"{root_b}/reduced_local/velocity_global.csv")}
    for r in va:
        b = vb.get((r["arm"], r["kind"], r["frames"]))
        fmt = lambda x: f"{x['stacked_ms']} +- {x['err_ms']}" if x else "missing"   # noqa: E731
        rows.append(dict(arm=r["arm"], quantity=r["kind"], detail=r["frames"], A=fmt(r), B=fmt(b)))
    oa = read_csv(f"{root_a}/reduced_local/diag_o2_floor.csv")
    ob = {(r["fiber"], r["window"]): r for r in read_csv(f"{root_b}/reduced_local/diag_o2_floor.csv")}
    for r in oa:
        b = ob.get((r["fiber"], r["window"]))
        rows.append(dict(arm="Red", quantity="O2 A-band lower bound on f_E", detail=f"{r['fiber']} {r['window']}",
                         A=r["f_E_lower_bound"], B=b["f_E_lower_bound"] if b else "missing"))
    for arm_name in ("Red", "Blue"):
        for k in range(1, 5):
            vals = {}
            for lab, root in (("A", root_a), ("B", root_b)):
                v = [float(r[f"F{k}_sn_measured"]) for r in read_csv(f"{root}/reduced_local/sn_table.csv")
                     if r["arm"] == arm_name and r["target"] == "DL-SKY" and r[f"F{k}_sn_measured"] not in ("", "nan")]
                vals[lab] = f"{np.median(v):.1f}" if v else "n/a"
            rows.append(dict(arm=arm_name, quantity="median measured S/N of DL-SKY", detail=f"F{k}", A=vals["A"], B=vals["B"]))
    for arm in ("r", "b"):
        ma, mb = ratio_metrics(root_a, arm), ratio_metrics(root_b, arm)
        rows.append(dict(arm=E.ARMS[arm], quantity="co-added (DL-SKY)/BL, binned: order-normalized robust scatter", detail="median over orders",
                         A=f"{ma[0]:.4f}", B=f"{mb[0]:.4f}"))
        rows.append(dict(arm=E.ARMS[arm], quantity="co-added (DL-SKY)/BL, binned: overlap median |ln(r1/r2)|", detail="adjacent orders",
                         A=f"{ma[1]:.4f}", B=f"{mb[1]:.4f}"))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "quantity", "detail", "A", "B"]); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['arm']:4s} | {r['quantity'][:58]:58s} | {r['detail'][:24]:24s} | A {r['A']:>22s} | B {r['B']:>22s}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
