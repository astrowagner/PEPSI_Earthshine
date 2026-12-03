#!/usr/bin/env python3
"""Summarize the S/N of the DL frames, of DL - SKY and of the earthshine, per resolution element and per 1 A.

Collects the per-frame, per-fiber S/N of sn_table.csv (qa_plots.py; "model":
median over orders, rows 2000-6000, of flux / sqrt(variance) from the
photon + read noise model; "measured": from the residuals of the template
fits; both per resolution element of 2.15 rows, c/R = 1.2 km/s at R =
250,000), recomputes the S/N of the DL - SKY co-add from
dl_minus_sky/coadd_dlsky_<arm>.fits for single fibers and for fibers summed
(sum of the per-fiber median count rates over the square root of the sum of
the per-fiber median variances, per order, then the median over orders), and
converts it to the earthshine E with the earthshine fraction of
velocity_global.py, S/N(E) = f_E S/N(DL - SKY), since E is f_E of DL - SKY
while its noise is that of DL - SKY. The measured S/N of DL - SKY scales the
model values by the median measured/model ratio of the single DL - SKY frames
(fibers F1-F3). Per 1 A: S/N per resolution element times
sqrt(n_res), with n_res = rows per A / 2.15 at the order centers (row 4050),
from the wavelength solution in the co-add file.

Usage
-----
python3 snr_summary.py PRODDIR OUT_CSV

Parameters
----------
PRODDIR : str
    Product folder of a reduction (reduced_local/) holding sn_table.csv,
    velocity_global.csv and dl_minus_sky/coadd_dlsky_<arm>.fits.
OUT_CSV : str
    Output table, one row per arm and quantity.

Returns
-------
None
    Writes OUT_CSV and prints it.
"""
import csv
import os
import sys
import numpy as np
from astropy.io import fits

RES_ROWS = 2.15                       # rows per resolution element (qa_plots.py)
FIBER_INDEX = {"Red": [0, 1, 2, 3], "Blue": [3, 2, 1, 0]}   # group holding F1..F4 (es_common.py)
ROWS = slice(2000, 6000)              # order centers, as in sn_table.csv
F13 = ["F1", "F2", "F3"]              # fibers of the f_E measurement (velocity_global.py)


def fe_all(path, arm):
    """Return the all-frame earthshine fraction f_E of one arm and its error.

    Parameters
    ----------
    path : str
        velocity_global.csv.
    arm : str
        "Red" or "Blue".

    Returns
    -------
    tuple of float
        f_E and its 1-sigma error.
    """
    for r in csv.DictReader(open(path)):
        if r["arm"] == arm and r["kind"].startswith("f_E = ") and r["frames"] == "all":
            return float(r["stacked_ms"]), float(r["err_ms"])
    raise ValueError(f"no f_E row for {arm} in {path}")


def coadd_sn(path, arm, fibers):
    """Return the S/N per resolution element of the DL - SKY co-add for a set of fibers summed.

    Parameters
    ----------
    path : str
        coadd_dlsky_<arm>.fits (make_products.py).
    arm : str
        "Red" or "Blue".
    fibers : list of str
        Fiber labels to sum, e.g. ["F2"] or ["F1", "F2", "F3"].

    Returns
    -------
    sn : float
        Median over orders of sum(median flux) / sqrt(sum(median variance))
        over rows 2000-6000, times sqrt(2.15).
    rows_per_A : float
        Median over orders of the rows per A at row 4050 (first fiber).
    """
    with fits.open(path) as h:
        fl, va, wv = h["FLUX"].data.astype(float), h["VAR"].data.astype(float), h["WAVE"].data.astype(float)
    gs = [FIBER_INDEX[arm][int(f[1]) - 1] for f in fibers]
    sn = []
    for i in range(fl.shape[0]):
        s = sum(np.nanmedian(fl[i, g, ROWS]) for g in gs)
        n = np.sqrt(sum(np.nanmedian(va[i, g, ROWS]) for g in gs))
        if np.isfinite(s) and np.isfinite(n) and n > 0:
            sn.append(s / n)
    g0 = gs[0]
    rpa = [1.0 / abs(wv[i, g0, 4051] - wv[i, g0, 4049]) * 2.0 for i in range(wv.shape[0]) if np.all(np.isfinite(wv[i, g0, 4049:4052]))]
    return float(np.median(sn) * np.sqrt(RES_ROWS)), float(np.median(rpa))


def main(proddir, out_csv):
    """Build the S/N summary; see the module docstring.

    Parameters
    ----------
    proddir : str
        Product folder.
    out_csv : str
        Output table.
    """
    tab = list(csv.DictReader(open(os.path.join(proddir, "sn_table.csv"))))
    out = []

    def add(arm, quantity, fibers, value, note):
        """Append one output row.

        Parameters
        ----------
        arm : str
            "Red" or "Blue".
        quantity : str
            What the S/N refers to.
        fibers : str
            Fiber(s) concerned.
        value : str
            S/N value or range.
        note : str
            How the value was obtained.
        """
        out.append(dict(arm=arm, quantity=quantity, fibers=fibers, sn=value, note=note))

    for arm in ("Red", "Blue"):
        dl = [r for r in tab if r["arm"] == arm and r["target"] == "DL"]
        ds = [r for r in tab if r["arm"] == arm and r["target"] == "DL-SKY"]
        for f in ("F1", "F2", "F3", "F4"):
            mo = [float(r[f"{f}_sn_model"]) for r in dl]
            me = [float(r[f"{f}_sn_measured"]) for r in dl]
            add(arm, "DL single 600 s frame, per resolution element", f,
                f"model {min(mo):.0f}-{max(mo):.0f}; measured {min(me):.0f}-{max(me):.0f}", "range over the 5 DL frames (sn_table.csv)")
        ratio = np.median([float(r[f"{f}_sn_measured"]) / float(r[f"{f}_sn_model"]) for r in ds for f in F13])
        add(arm, "DL - SKY single frames, measured / model", "F1-F3", f"{ratio:.2f}", "median over the 5 frames and 3 fibers (sn_table.csv)")
        path = os.path.join(proddir, "dl_minus_sky", f"coadd_dlsky_{'r' if arm == 'Red' else 'b'}.fits")
        for fib in (["F2"], ["F3"], F13, ["F1", "F2", "F3", "F4"]):
            sn, rpa = coadd_sn(path, arm, fib)
            lab = "-".join([fib[0], fib[-1]]) if len(fib) > 1 else fib[0]
            add(arm, "DL - SKY co-add (5 frames), per resolution element", lab,
                f"model {sn:.1f}; measured {sn * ratio:.1f}", "recomputed from the co-add file; measured = model x measured/model")
        fe, fee = fe_all(os.path.join(proddir, "velocity_global.csv"), arm)
        sn13, rpa = coadd_sn(path, arm, F13)
        nres = rpa / RES_ROWS
        add(arm, "earthshine fraction f_E of DL - SKY", "F1-F3", f"{fe:.3f} +- {fee:.3f}", "velocity_global.csv, all frames")
        add(arm, "earthshine E = f_E (DL - SKY), co-add, per resolution element", "F1-F3",
            f"model {fe * sn13:.1f}; measured {fe * sn13 * ratio:.1f}", "f_E x S/N of the summed co-add")
        add(arm, "earthshine E, co-add, per 1 A bin", "F1-F3",
            f"model {fe * sn13 * np.sqrt(nres):.0f}; measured {fe * sn13 * ratio * np.sqrt(nres):.0f}",
            f"x sqrt({nres:.0f} resolution elements per A; {rpa:.0f} rows per A at the order centers)")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for r in out:
        print(f"{r['arm']:5s} {r['fibers']:6s} {r['quantity']:62s} {r['sn']:28s} [{r['note']}]")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
