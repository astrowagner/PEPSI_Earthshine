#!/usr/bin/env python3
"""Estimate the S/N gain of optimal (profile-weighted) extraction over our boxcar extraction for the faint DL and SKY frames.

SDS4PEPSI (Strassmeier, Ilyin & Steffen 2018, A&A 612, A44, Sect. 3.6)
weights every pixel by the spatial profile, derived from the image and
smoothed along the dispersion, and combines the slices with their
variances; pepsi_extract.py sums each slice in a boxcar of 2 HW pixels and
adds the seven slices of a fiber group with equal weights. For a known
profile P (summing to 1 over the box), slice fluxes F_k and pixel variances
v_kj (slice k, pixel j), the S/N of the group flux is

    boxcar, equal weights:   sum_k F_k / sqrt(sum_k sum_j v_kj)
    optimal within slices:   sum_k F_k / sqrt(sum_k 1 / sum_j (P_kj^2 / v_kj))
    optimal, slices weighted: sqrt(sum_k F_k^2 sum_j P_kj^2 / v_kj)

(Horne 1986, PASP 98, 609, for the profile weighting). This script
evaluates these expected S/N values with the frame's own noise model, so
noise in the faint frames does not enter the comparison:

- P_kj from the BL frame BL_FRAME of the arm: bias- and background-
  subtracted pixels (pepsi_io.load_trimmed, pepsi_extract.background_amp)
  in a box of NPIX integer pixels around the rounded trace center
  (pepsi_extract.centers), averaged over PROF_ROWS rows, negative values set
  to 0, normalized to sum 1;
- F_k from the faint frame: the box sum, averaged over F_ROWS rows and
  floored at 1 ADU;
- v_kj = RN^2 + (F_k P_kj + b_kj) / GAIN, with b_kj the faint frame's
  background (pepsi_extract.background_amp), the variance model of
  pepsi_extract.py.

For the slices of the target fiber groups (F2, F3) and rows ROWS of all
orders, the per-row S/N ratios to the boxcar are summarized by their
median; the read-noise share of the boxcar variance is given alongside.

Usage
-----
python3 diag_optimal_extraction.py WORK_PARENT RAW_DIR OUT_CSV

Parameters
----------
WORK_PARENT : str
    Folder holding work/ with traces_<arm>.npz and blsum_<arm>.npy (read by
    pepsi_extract.py from the current folder; the script changes into it).
RAW_DIR : str
    Folder with the raw frames pepsi[br].20261130.NNN.fits.gz.
OUT_CSV : str
    Output table (columns arm, frame, fiber, quantity, value).

Returns
-------
None
    Writes OUT_CSV and prints its rows.
"""
import csv
import os
import sys
import numpy as np
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import pepsi_extract as PX  # noqa: E402
from pepsi_io import load_trimmed, GAIN, READ_NOISE_ADU  # noqa: E402

FRAMES = {"BL": "001", "DL": "005", "SKY": "004"}   # frame numbers of 2026-11-30 (both arms): BL visit 1, DL 2, SKY 1
NPIX = 19                    # integer pixels in the box (2 HW of the boxcar)
PROF_ROWS = 5                # rows averaged for the profile (my pick)
F_ROWS = 51                  # rows averaged for the expected faint flux (my pick)
ROWS = slice(2000, 6000)     # rows used (order centers, as turnbull_earthshine.ROWS_C)


def windows(img, xc_rows, rows):
    """Return the box pixels of every slice at the given rows.

    Parameters
    ----------
    img : ndarray, shape (n, m)
        Image (n rows, m columns).
    xc_rows : ndarray, shape (s, r)
        Trace centers of s slices at the r rows used.
    rows : ndarray of int, shape (r,)
        Rows used.

    Returns
    -------
    ndarray, shape (s, r, NPIX), float64
        Pixel values in a box of NPIX columns centered on the rounded trace
        center (columns clipped to the image).
    """
    c0 = np.rint(xc_rows).astype(int) - NPIX // 2
    cols = np.clip(c0[:, :, None] + np.arange(NPIX)[None, None, :], 0, img.shape[1] - 1)
    return img[rows[None, :, None], cols].astype(np.float64)


def frame_boxes(path, arm, xc, order, slot, sel, rows):
    """Return the background-subtracted box pixels and the background of the selected slices of one frame.

    Parameters
    ----------
    path : str
        Raw frame.
    arm : str
        "r" or "b".
    xc, order, slot : ndarray
        From pepsi_extract.centers().
    sel : ndarray of int
        Indices of the slices used.
    rows : ndarray of int
        Rows used.

    Returns
    -------
    sub, bg : ndarray, shape (len(sel), len(rows), NPIX)
        Bias- and background-subtracted pixels, and the background, ADU.
    exptime : float
        Exposure time, s.
    """
    img, hdr = load_trimmed(path)
    bg = PX.background_amp(img, arm, xc, order, slot)
    xr = xc[sel][:, rows]
    sub = windows(img - bg, xr, rows)
    b = windows(bg, xr, rows)
    return sub, b, float(hdr["EXPTIME"])


def main(work_parent, raw_dir, out_csv):
    """Compute the expected S/N ratios of the module docstring and write the table.

    Parameters
    ----------
    work_parent, raw_dir, out_csv : str
        See the module docstring.

    Returns
    -------
    None
        Writes out_csv and prints its rows.
    """
    import turnbull_earthshine as T
    os.chdir(work_parent)
    out = []
    rows = np.arange(E.NROW)[ROWS]
    for arm in ("b", "r"):
        xc, order, slot, shifts, group = PX.slice_setup(arm)
        gs = T.es_groups(arm)
        sel = np.flatnonzero(np.isin(group, gs))
        pre = f"pepsi{arm}.20261130."
        sub_bl, _, _ = frame_boxes(os.path.join(raw_dir, pre + FRAMES["BL"] + ".fits.gz"), arm, xc, order, slot, sel, rows)
        valid_bl = np.isfinite(sub_bl)                                                                   # bad columns are NaN
        prof0 = np.clip(uniform_filter1d(np.where(valid_bl, sub_bl, 0.0), PROF_ROWS, axis=1, mode="nearest"), 0.0, None)
        del sub_bl
        for kind in ("DL", "SKY"):
            sub, bgw, t = frame_boxes(os.path.join(raw_dir, pre + FRAMES[kind] + ".fits.gz"), arm, xc, order, slot, sel, rows)
            valid = valid_bl & np.isfinite(sub) & np.isfinite(bgw)                                       # pixels used by both methods
            prof = np.where(valid, prof0, 0.0)
            prof /= np.clip(prof.sum(axis=2, keepdims=True), 1e-12, None)
            F = np.maximum(uniform_filter1d(np.where(valid, sub, 0.0).sum(axis=2), F_ROWS, axis=1, mode="nearest"), 1.0)   # shape (s, r)
            v = READ_NOISE_ADU ** 2 + np.clip(F[:, :, None] * prof + np.where(valid, bgw, 0.0), 0.0, None) / GAIN            # shape (s, r, NPIX)
            vbox = np.where(valid, v, 0.0).sum(axis=2)                                                   # boxcar variance per slice
            iopt = np.where(valid, prof ** 2 / v, 0.0).sum(axis=2)                                       # 1 / variance of optimal F_k
            nval = valid.sum(axis=2)
            for g in gs:
                k = np.flatnonzero(group[sel] == g)
                ords = order[sel][k]
                ratios = {"optimal within slices": [], "optimal, slices weighted": []}
                rn_share = []
                for o in np.unique(ords):
                    kk = k[ords == o]
                    if kk.size < 5:
                        continue
                    Fs = F[kk]
                    full = (nval[kk] == NPIX).all(axis=0) & (iopt[kk] > 0).all(axis=0)          # rows where every box is complete
                    with np.errstate(invalid="ignore", divide="ignore"):
                        sn_box = Fs.sum(axis=0) / np.sqrt(vbox[kk].sum(axis=0))
                        sn_ws = Fs.sum(axis=0) / np.sqrt((1.0 / iopt[kk]).sum(axis=0))
                        sn_opt = np.sqrt((Fs ** 2 * iopt[kk]).sum(axis=0))
                    ratios["optimal within slices"].append((sn_ws / sn_box)[full])
                    ratios["optimal, slices weighted"].append((sn_opt / sn_box)[full])
                    rn_share.append((kk.size * NPIX * READ_NOISE_ADU ** 2 / vbox[kk].sum(axis=0))[full])
                fib = f"F{E.FIBER_INDEX[arm].index(g) + 1}"
                name = pre + FRAMES[kind]
                for q, vals in ratios.items():
                    allv = np.concatenate(vals)
                    out.append(dict(arm=E.ARMS[arm], frame=f"{kind} {name}", fiber=fib, quantity=f"S/N ratio to boxcar, {q} (median over rows)",
                                    value=f"{np.nanmedian(allv):.4f} ({np.isfinite(allv).sum()} order-rows)"))
                out.append(dict(arm=E.ARMS[arm], frame=f"{kind} {name}", fiber=fib, quantity="read-noise share of the boxcar variance (median)",
                                value=f"{np.nanmedian(np.concatenate(rn_share)):.4f}"))
            del sub, bgw, v
        del prof
    with open(out_csv, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["arm", "frame", "fiber", "quantity", "value"])
        w_.writeheader()
        w_.writerows(out)
    for r in out:
        print(f"{r['arm']:4s} {r['frame']:26s} {r['fiber']} {r['quantity']}: {r['value']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
