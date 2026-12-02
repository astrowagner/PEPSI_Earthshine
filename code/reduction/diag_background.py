#!/usr/bin/env python3
"""Compare two extractions of the science frames that differ only in the background model.

Built to test whether the scattered-light background causes the localized
deficits of the faint frames relative to BL and the order-end dips of
(DL - SKY)/BL (median background of work/extract/ against the
amplifier-wise background of work/extract_bgamp/; pepsi_extract.py ES_BG).
For each arm and each extraction it measures:

1. Faint/BL by fiber: each DL and SKY frame divided by the mean of the eight
   BL frames, per order and fiber; a 101-row running median, divided by its
   median over rows 300-7800; the fraction of those rows below 0.8 and above
   1.2 and the robust scatter (1.4826 MAD), pooled over orders and frames.
2. Fiber-summed (DL - SKY)/BL(t): SKY and BL interpolated linearly in time
   to each DL mid-time (es_common.interp_time), fibers F1-F4 summed,
   numerator and denominator smoothed with a NaN-aware 401-row boxcar,
   divided, and normalized by the order median over rows 300-7800; robust
   scatter over those rows, the median over the five DL frames.
3. Order overlaps: the co-added (DL - SKY)/BL of item 2 (mean over the DL
   frames, not normalized) binned to 1 A; where adjacent orders cover the
   same wavelengths (rows 150-7950 of both), the median absolute natural log
   of their ratio, |ln(r1/r2)|, pooled over all overlaps.
4. FAR: the median FAR flux per fiber over rows 300-7800 of all orders,
   relative to the median SKY flux of the same fiber; and the FAR flux
   smoothed with a NaN-aware 401-row boxcar, divided by the order median of
   the equally smoothed mean DL - mean SKY of that fiber, with its robust
   scatter over rows 1500-6500 (center) and 300-1500 plus 6500-7800 (ends):
   the background-model error of a 300 s frame in units of the DL - SKY
   signal.
5. Frame-to-frame response: fiber-summed ratios of pairs of faint frames
   (DL 008/010, DL 013/010, SKY 009/014, DL 010 / SKY 009), each frame
   smoothed with a 401-row boxcar, normalized per order; robust scatter over
   rows 300-7800. DL - SKY is ~8% of DL, so such differences enter
   (DL - SKY)/BL about 12 times larger.

Usage
-----
python3 diag_background.py OLD_DIR NEW_DIR OUT_CSV OUT_PNG_PREFIX

Parameters
----------
OLD_DIR, NEW_DIR : str
    Extraction folders (pepsi_extract.py outputs) to compare.
OUT_CSV : str
    Output table.
OUT_PNG_PREFIX : str
    Figure path prefix; _<arm>.png is appended.

Returns
-------
None
    Writes OUT_CSV (columns arm, extraction, metric, fiber, value) and
    OUT_PNG_PREFIX_<arm>.png (normalized F4/BL of one DL frame and the
    fiber-summed (DL - SKY)/BL in four orders, both extractions), and prints
    the table.
"""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

R0, R1 = 300, 7800          # rows used for normalization and statistics
SHOW_ORDERS = (0, 5, 10, 14)


def load(folder, name):
    """Return the 15 complete orders of one extracted frame.

    Parameters
    ----------
    folder : str
        Extraction folder.
    name : str
        Frame name without extension.

    Returns
    -------
    spec, var : ndarray, shape (15, 4, n)
        Count rates (ADU/s) and variances per order, fiber group and row;
        n = 8100 rows.
    """
    z = np.load(f"{folder}/{name}.npz")
    return z["spec"][E.ORDERS].astype(np.float64), z["spec_var"][E.ORDERS].astype(np.float64)


def nan_boxcar(x, size):
    """Return a running mean along the last axis that ignores NaN.

    Parameters
    ----------
    x : ndarray, shape (..., n)
        Data; n samples along the last axis.
    size : int
        Window, samples.

    Returns
    -------
    ndarray, shape (..., n)
        Mean of the finite samples in each window; NaN where there are none.
    """
    ok = np.isfinite(x)
    s = uniform_filter1d(np.where(ok, x, 0.0), size, axis=-1, mode="nearest")
    w = uniform_filter1d(ok.astype(float), size, axis=-1, mode="nearest")
    return np.where(w > 0.2, s / np.where(w > 0, w, 1), np.nan)


def norm_median(r, size=101):
    """Return a running median of each order/fiber row normalized by its median over rows R0-R1.

    Parameters
    ----------
    r : ndarray, shape (o, g, n)
        Ratio spectra; o orders, g fiber groups, n rows.
    size : int, default 101
        Running-median window, rows.

    Returns
    -------
    ndarray, shape (o, g, n)
        Normalized smoothed ratio; NaN for rows with fewer than 1000 finite
        values.
    """
    out = np.full(r.shape, np.nan)
    for i in np.ndindex(r.shape[:-1]):
        x = r[i]
        ok = np.isfinite(x)
        if ok.sum() < 1000:
            continue
        xm = median_filter(np.where(ok, x, np.nanmedian(x)), size, mode="nearest")
        xm[~ok] = np.nan
        out[i] = xm / np.nanmedian(xm[R0:R1])
    return out


def robust_scatter(x):
    """Return 1.4826 times the median absolute deviation from the median of the finite values.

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


def analyze(folder, arm, rows):
    """Return the metrics of one extraction and arm, and arrays for the figure.

    Parameters
    ----------
    folder : str
        Extraction folder.
    arm : str
        "r" or "b".
    rows : list of dict
        Frame log (es_common.frame_log()).

    Returns
    -------
    metrics : list of (str, str, float)
        (metric, fiber, value).
    show : dict
        ``f4`` (normalized F4/BL of the first DL frame, shape (15, n)) and
        ``dls`` (normalized fiber-summed (DL - SKY)/BL of the first DL frame,
        shape (15, n)).
    """
    fr = [r for r in rows if r["arm_key"] == arm]
    sel = {t: [r for r in fr if r["target"] == t] for t in ("BL", "DL", "SKY", "FAR")}
    data = {r["name"]: load(folder, r["name"]) for r in fr if r["target"] in sel}
    bl = np.array([data[r["name"]][0] for r in sel["BL"]])
    blv = np.array([data[r["name"]][1] for r in sel["BL"]])
    blm = np.nanmean(bl, axis=0)
    out = []
    # 1. faint / BL by fiber
    q = np.array([norm_median(data[r["name"]][0] / blm) for r in sel["DL"] + sel["SKY"]])[..., R0:R1]
    for k, g in enumerate(E.FIBER_INDEX[arm]):
        x = q[:, :, g]
        ok = np.isfinite(x)
        out += [("faint_over_bl_frac_below_0.8", f"F{k + 1}", float(np.mean(x[ok] < 0.8))),
                ("faint_over_bl_frac_above_1.2", f"F{k + 1}", float(np.mean(x[ok] > 1.2))),
                ("faint_over_bl_robust_scatter", f"F{k + 1}", robust_scatter(x))]
    # 2. fiber-summed (DL - SKY) / BL(t)
    t_sky = np.array([r["mjd"] for r in sel["SKY"]]); t_bl = np.array([r["mjd"] for r in sel["BL"]])
    sky = np.array([data[r["name"]][0] for r in sel["SKY"]]); skyv = np.array([data[r["name"]][1] for r in sel["SKY"]])
    scat, num_all, den_all, show_dls = [], [], [], None
    for r in sel["DL"]:
        s_t = E.interp_time(r["mjd"], t_sky, sky, skyv)[0]
        b_t = E.interp_time(r["mjd"], t_bl, bl, blv)[0]
        num = nan_boxcar(np.sum(data[r["name"]][0] - s_t, axis=1), 401)    # sum over fibers (NaN if any fiber is missing)
        den = nan_boxcar(np.sum(b_t, axis=1), 401)
        rat = num / den
        nrm = rat / np.nanmedian(rat[:, R0:R1], axis=1, keepdims=True)
        scat.append(robust_scatter(nrm[:, R0:R1]))
        num_all.append(num); den_all.append(den)
        if show_dls is None:
            show_dls = nrm
    out.append(("dlsky_over_bl_robust_scatter", "sum", float(np.median(scat))))
    # 3. order overlaps of the co-added ratio
    co = np.nanmean(np.array(num_all), axis=0) / np.nanmean(np.array(den_all), axis=0)
    wave = E.wavecal(arm)["wave"]
    wmean = np.nanmean(wave, axis=1)                                         # (15, n), fibers averaged
    logs = []
    for o in range(14):
        a, b = wmean[o, 150:7950], wmean[o + 1, 150:7950]
        lo, hi = max(np.nanmin(a), np.nanmin(b)), min(np.nanmax(a), np.nanmax(b))
        if not hi > lo + 2:
            continue
        edges = np.arange(np.ceil(lo), np.floor(hi) + 1e-9, 1.0)
        ra = [np.nanmean(co[o, 150:7950][(a >= e) & (a < e + 1)]) for e in edges[:-1]]
        rb = [np.nanmean(co[o + 1, 150:7950][(b >= e) & (b < e + 1)]) for e in edges[:-1]]
        with np.errstate(invalid="ignore", divide="ignore"):
            logs += list(np.abs(np.log(np.array(ra) / np.array(rb))))
    logs = np.array(logs)
    out.append(("overlap_median_abs_ln_ratio", "sum", float(np.nanmedian(logs)) if np.isfinite(logs).any() else np.nan))
    out.append(("overlap_n_bins", "sum", float(np.isfinite(logs).sum())))
    # 4. FAR relative to SKY
    far = data[sel["FAR"][0]["name"]][0]
    for k, g in enumerate(E.FIBER_INDEX[arm]):
        out.append(("far_over_sky_median", f"F{k + 1}", float(np.nanmedian(far[:, g, R0:R1]) / np.nanmedian(sky[:, :, g, R0:R1]))))
    dl_mean = np.nanmean(np.array([data[r["name"]][0] for r in sel["DL"]]), axis=0)
    sky_mean = np.nanmean(sky, axis=0)
    for k, g in enumerate(E.FIBER_INDEX[arm]):
        dls = nan_boxcar(dl_mean[:, g] - sky_mean[:, g], 401)
        rel = nan_boxcar(far[:, g], 401) / np.nanmedian(dls[:, R0:R1], axis=1, keepdims=True)
        out.append(("far_over_dlsky_scatter_center", f"F{k + 1}", robust_scatter(rel[:, 1500:6500])))
        out.append(("far_over_dlsky_scatter_ends", f"F{k + 1}", robust_scatter(np.concatenate([rel[:, R0:1500], rel[:, 6500:R1]], axis=1))))
    # 5. frame-to-frame response of faint frames (fibers summed)
    byname = {r["name"][-3:]: r["name"] for r in fr}
    for a, b in (("008", "010"), ("013", "010"), ("009", "014"), ("010", "009")):
        rat = nan_boxcar(np.sum(data[byname[a]][0], axis=1), 401) / nan_boxcar(np.sum(data[byname[b]][0], axis=1), 401)
        rat = rat / np.nanmedian(rat[:, R0:R1], axis=1, keepdims=True)
        out.append((f"frame_ratio_scatter_{a}_over_{b}", "sum", robust_scatter(rat[:, R0:R1])))
    f4 = norm_median(data[sel["DL"][0]["name"]][0] / blm)[:, E.FIBER_INDEX[arm][3]]
    return out, dict(f4=f4, dls=show_dls)


def main(old_dir, new_dir, out_csv, png_prefix):
    """Run the comparison; see the module docstring.

    Parameters
    ----------
    old_dir, new_dir : str
        Extraction folders.
    out_csv : str
        Output table.
    png_prefix : str
        Figure path prefix.
    """
    rows = E.frame_log()
    table = []
    for arm in ("r", "b"):
        res = {}
        for label, folder in (("median", old_dir), ("amp", new_dir)):
            m, show = analyze(folder, arm, rows)
            res[label] = show
            table += [dict(arm=arm, extraction=label, metric=a, fiber=b, value=f"{v:.4f}") for a, b, v in m]
        fig, axs = plt.subplots(len(SHOW_ORDERS), 2, figsize=(14, 2.6 * len(SHOW_ORDERS)), sharex=True)
        m_ord = E.wavecal(arm)["m"]
        for i, o in enumerate(SHOW_ORDERS):
            for j, (key, ttl) in enumerate((("f4", "F4 / Mean BL, First DL Frame"), ("dls", "Fiber-Summed (DL - SKY) / BL(t), First DL Frame"))):
                ax = axs[i, j]
                for label, color in (("median", "#440154"), ("amp", "#35b779")):
                    ax.plot(res[label][key][o], lw=0.8, color=color, label=f"Background: {'Median (v0.3)' if label == 'median' else 'Amplifier-Wise (New)'}")
                ax.axhline(1, color="0.5", lw=0.5)
                ax.set_ylim(0.3, 1.7)
                ax.set_title(f"{E.ARMS[arm]} m = {m_ord[o]}: {ttl}", fontsize=9)
                ax.set_ylabel("Normalized Ratio")
                if i == 0 and j == 0:
                    ax.legend(fontsize=7)
        for ax in axs[-1]:
            ax.set_xlabel("Row")
        fig.tight_layout()
        fig.savefig(f"{png_prefix}_{arm}.png", dpi=90)
        plt.close(fig)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys())); w.writeheader(); w.writerows(table)
    for r in table:
        print(f"{r['arm']} {r['extraction']:7s} {r['metric']:32s} {r['fiber']:4s} {r['value']}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
