#!/usr/bin/env python3
"""Look for detector fixed patterns that do not cancel between the faint (SKY, DL) and the bright (BL) frames.

Strassmeier, Ilyin & Steffen (2018, A&A 612, A44, Sects. 3.3 and 4.4)
report for the PEPSI STA1600 CCDs a pixel response that depends on the
exposure level in some amplifiers, with a pattern of 38-pixel spacing, and
a bussing pattern every 165 pixel rows (up to 5% in the red) and every 330
pixels along the columns; SDS4PEPSI divides by a super master flat built at
many illumination levels. Our reduction applies no flat field, relying on
the ratios to cancel the pixel response; a level-dependent response would
leave the pattern in faint/bright ratios. The extracted rows are detector
rows (ROW0 + row index, pepsi_io), along the dispersion.

For each arm, target fiber group (F2, F3) and faint frame (each SKY visit,
and each DL frame), delta = faint / (r BL(t)) - 1 with r the ratio smoothed
along the order (diag_sky_model.smooth_ratio) and BL interpolated to the
frame's time (es_common.interp_time). delta is folded on the detector row
modulo each period P of PERIODS (and of the control periods CONTROL) over
rows ROWS of all orders, outside the telluric windows and the airglow rows,
in NBIN phase bins (inverse-variance weighted means, pooled over orders,
fiber groups and frames). Per period: the half range of the bin means
(amplitude), the chi^2 of the bin means about their weighted mean over
NBIN - 1 degrees of freedom, and its probability. A fine scan over SCAN
gives the period of largest chi^2 and the median chi^2 more than 3 rows
from it: a strictly periodic pattern gives a sharp peak, smooth leftover
structure a broad rise toward long periods.

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 diag_fixed_pattern.py OUT_CSV

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder (environment variable ES_ROOT, read by es_common.py).
OUT_CSV : str
    Output table (columns arm, frames, period_rows, kind, n_rows,
    amplitude, chi2, dof, p).

Returns
-------
None
    Writes OUT_CSV and prints its rows.
"""
import csv
import os
import sys
import warnings
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402
import diag_sky_model as SM  # noqa: E402
from pepsi_io import ROW0  # noqa: E402

PERIODS = (165.0, 330.0, 38.0)           # rows, patterns reported by Strassmeier et al. (2018)
CONTROL = (41.0, 153.0, 177.0, 307.0, 353.0)   # rows, control periods (my picks)
NBIN = 12                                # phase bins (my pick)
ROWS = slice(300, 7800)                  # rows used (my pick; the order ends are dropped)
SCAN = np.arange(140.0, 190.5, 0.5)      # rows, fine period scan around the 165-row bussing period (my pick)


def fold(delta, w, rows, period):
    """Return the inverse-variance weighted mean of delta in NBIN phase bins of the detector row modulo a period.

    Parameters
    ----------
    delta, w : ndarray, shape (m,)
        Values and weights (1 / variance), with m the number of rows used.
    rows : ndarray of int, shape (m,)
        Detector rows of the values.
    period : float
        Period in rows.

    Returns
    -------
    mean, err : ndarray, shape (NBIN,)
        Weighted mean and its error per phase bin.
    """
    k = np.floor((rows % period) / period * NBIN).astype(int)
    sw = np.bincount(k, weights=w, minlength=NBIN)
    swy = np.bincount(k, weights=w * delta, minlength=NBIN)
    return swy / sw, 1.0 / np.sqrt(sw)


def main(out_csv):
    """Fold the faint/bright ratios on the periods of the module docstring and write the table.

    Parameters
    ----------
    out_csv : str
        Output table.

    Returns
    -------
    None
        Writes out_csv and prints its rows.
    """
    rows_log = E.frame_log()
    out = []
    for arm in ("r", "b"):
        wave = E.wavecal(arm)["wave"]
        tm = T.telluric_mask(wave, arm)
        gs = T.es_groups(arm)
        frames, far = T.load_frames(rows_log, arm)
        ag = T.airglow_rows(far["flux"], far["var"])
        sky_v = E.visits(rows_log, arm, "SKY")
        bl_v = E.visits(rows_log, arm, "BL")
        faint = {"SKY": [(sv["mjd"], sv["flux"], sv["var"]) for sv in sky_v], "DL": [(fr["mjd"], fr["dl"], fr["dl_var"]) for fr in frames]}
        for kind_f, items in faint.items():
            D, W, R = [], [], []
            with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                for mjd, fl, va in items:
                    bl = E.interp_time(mjd, [x["mjd"] for x in bl_v], [x["flux"] for x in bl_v], [x["var"] for x in bl_v])[0]
                    rs = SM.smooth_ratio(fl / bl, tm | ag)
                    m = rs * bl
                    d = fl / m - 1.0
                    w = m ** 2 / va
                    for i in range(wave.shape[0]):
                        for g in gs:
                            sel = np.zeros(E.NROW, bool)
                            sel[ROWS] = True
                            sel &= ~tm[i, g] & ~ag[i, g] & np.isfinite(d[i, g]) & np.isfinite(w[i, g]) & (w[i, g] > 0)
                            r = np.flatnonzero(sel)
                            D.append(d[i, g, r]); W.append(w[i, g, r]); R.append(ROW0 + r)
            D, W, R = map(np.concatenate, (D, W, R))
            chi_scan = []
            for P in SCAN:
                mu, er = fold(D, W, R, P)
                wm = np.sum(mu / er ** 2) / np.sum(1.0 / er ** 2)
                chi_scan.append(float(np.sum(((mu - wm) / er) ** 2)))
            chi_scan = np.array(chi_scan)
            kmax = int(np.argmax(chi_scan))
            off = np.abs(SCAN - SCAN[kmax]) > 3.0
            mu, er = fold(D, W, R, SCAN[kmax])
            out.append(dict(arm=E.ARMS[arm], frames=f"{kind_f}/BL ({len(items)} frames, F2 and F3)", period_rows=f"{SCAN[kmax]:g}",
                            kind=f"scan peak {SCAN[0]:g}-{SCAN[-1]:g}; median chi2 away from it {np.median(chi_scan[off]):.1f}",
                            n_rows=int(D.size), amplitude=f"{(mu.max() - mu.min()) / 2:.2e}", chi2=f"{chi_scan[kmax]:.1f}", dof=NBIN - 1,
                            p=f"{stats.chi2.sf(chi_scan[kmax], NBIN - 1):.2g}"))
            for kind_p, plist in (("reported", PERIODS), ("control", CONTROL)):
                for P in plist:
                    mu, er = fold(D, W, R, P)
                    wm = np.sum(mu / er ** 2) / np.sum(1.0 / er ** 2)
                    chi2 = float(np.sum(((mu - wm) / er) ** 2))
                    out.append(dict(arm=E.ARMS[arm], frames=f"{kind_f}/BL ({len(items)} frames, F2 and F3)", period_rows=f"{P:g}",
                                    kind=kind_p, n_rows=int(D.size), amplitude=f"{(mu.max() - mu.min()) / 2:.2e}",
                                    chi2=f"{chi2:.1f}", dof=NBIN - 1, p=f"{stats.chi2.sf(chi2, NBIN - 1):.2g}"))
    with open(out_csv, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=list(out[0]))
        w_.writeheader()
        w_.writerows(out)
    for r in out:
        print(f"{r['arm']:4s} {r['frames']:28s} P = {r['period_rows']:>4s} ({r['kind']:8s}) amplitude {r['amplitude']}  "
              f"chi2 {r['chi2']:>7s}/{r['dof']}  p = {r['p']}")


if __name__ == "__main__":
    main(sys.argv[1])
