#!/usr/bin/env python3
"""Shareable O2 A band and velocity-shift figures with their data (Nov 30 UT).

Redraws two QA figures of the LD-2026B-002 Nov 30 UT reduction for
distribution and writes the plotted values as CSV tables.

1. O2 A band (red arm, CD6 order m = 80, fibers F1-F4 summed; qa_plots.py item
   1). The upper panel is unchanged: BL (mean of 4 visits), DL (mean of 5
   frames), SKY (mean of 3 frames) and DL - SKY (co-add, 5-row boxcar), each
   divided by its running 95th-percentile continuum and offset. The lower panel
   shows the ratio (DL - SKY)/BL with undefined and outlying rows set to NaN:

   a. rows where BL is below BL_MIN of its continuum (saturated O2 cores, where
      the ratio is undefined);
   b. rows whose propagated 1-sigma uncertainty of the smoothed, normalized
      ratio exceeds SIG_MAX;
   c. positive outliers more than CLIP_SIGMA robust standard deviations above
      a running median of MED_ROWS rows (robust sigma from the running median
      absolute deviation over MAD_ROWS rows), grown by GROW rows on each side,
      iterated up to NITER times. Only positive outliers are clipped, so real
      earthshine absorption is kept.

   The ratio is smoothed with a NaN-aware 9-row boxcar (at least MIN_VALID
   valid rows) and divided by its running 90th-percentile continuum over 1501
   rows, as in the original figure. The O2 A band R- and P-branch windows,
   found from the BL spectrum (first row below 0.5 of the continuum, and the
   continuum gap at the band origin), are marked with labeled horizontal bars.
2. Velocity shift: the solar-line template fits against the bright limb
   (measure_velocities.py, qa/ccf_peaks_{r,b}.png), redrawn from
   work/velocity_fits.npz. The model-expectation lines are replaced by
   vertical lines at the fitted peak of each plotted curve: a parabola fit to
   the summed chi^2 within PEAK_HALF of its grid minimum.

Usage
-----
python3 share_o2_velocity_figs.py OUTDIR

Parameters
----------
OUTDIR : str
    Folder for the figures and tables (created if missing).

Returns
-------
None
    Writes OUTDIR/fig_o2_aband_m80_clean.{png,pdf}, OUTDIR/o2_aband_m80_data.csv,
    OUTDIR/fig_velocity_shift_{red,blue}.{png,pdf},
    OUTDIR/velocity_shift_curves.csv and OUTDIR/velocity_shift_peaks.csv, and
    prints the masking statistics, the window boundaries and the peaks.
"""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, percentile_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

O2 = (7593.0, 7705.0)
BL_MIN = 0.15
SIG_MAX = 0.10
CLIP_SIGMA = 5.0
MED_ROWS = 31
MAD_ROWS = 301
GROW = 2
NITER = 5
MIN_VALID = 5
PEAK_HALF = 700.0
KINDS = ["BL visit vs BL visit 1", "SKY vs BL(t)", "DL vs BL(t)", "DL-SKY vs BL(t)"]
TITLES = {"BL visit vs BL visit 1": "BL Visit vs. BL Visit 1", "SKY vs BL(t)": "SKY vs. BL(t)",
          "DL vs BL(t)": "DL vs. BL(t)", "DL-SKY vs BL(t)": "DL - SKY vs. BL(t)"}


def cont_norm(f, size=801, pct=95):
    """Return a spectrum divided by its running percentile envelope (as in qa_plots.py).

    Parameters
    ----------
    f : ndarray, shape (n,)
        Spectrum, with n the number of rows.
    size : int, default 801
        Filter width in rows.
    pct : float, default 95
        Percentile of the envelope.

    Returns
    -------
    ndarray, shape (n,)
        Normalized spectrum.
    """
    g = np.nan_to_num(f, nan=np.nanmedian(f))
    env = percentile_filter(g, pct, size=size, mode="nearest")
    return f / np.where(env != 0, env, np.nan)


def nan_envelope(f, size=1501, pct=90, step=20):
    """Return the running percentile of a spectrum that contains NaN.

    Parameters
    ----------
    f : ndarray, shape (n,)
        Spectrum with NaN at masked rows, with n the number of rows.
    size : int, default 1501
        Window width in rows.
    pct : float, default 90
        Percentile.
    step : int, default 20
        Spacing in rows of the window centers; the envelope is linearly
        interpolated between them.

    Returns
    -------
    ndarray, shape (n,)
        Envelope; NaN where a window holds no valid rows.
    """
    n = f.size
    cen = np.arange(0, n, step)
    env = np.full(cen.size, np.nan)
    for k, c in enumerate(cen):
        seg = f[max(c - size // 2, 0): c + size // 2 + 1]
        if np.isfinite(seg).sum() > 10:
            env[k] = np.nanpercentile(seg, pct)
    ok = np.isfinite(env)
    return np.interp(np.arange(n), cen[ok], env[ok])


def nan_boxcar(y, var, width=9, min_valid=MIN_VALID):
    """Return the NaN-aware boxcar mean of a spectrum and its variance.

    Parameters
    ----------
    y : ndarray, shape (n,)
        Values, NaN where masked, with n the number of rows.
    var : ndarray, shape (n,)
        Variance of ``y``.
    width : int, default 9
        Boxcar width in rows.
    min_valid : int, default MIN_VALID
        Minimum number of valid rows in a window; fewer gives NaN.

    Returns
    -------
    mean : ndarray, shape (n,)
        Mean of the valid rows in each window.
    var_mean : ndarray, shape (n,)
        Its variance (sum of the variances over the squared count).
    """
    good = np.isfinite(y) & np.isfinite(var)
    k = np.ones(width)
    cnt = np.convolve(good.astype(float), k, mode="same")
    s = np.convolve(np.where(good, y, 0.0), k, mode="same")
    sv = np.convolve(np.where(good, var, 0.0), k, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / cnt
        v = sv / cnt ** 2
    bad = cnt < min_valid
    m[bad] = np.nan
    v[bad] = np.nan
    return m, v


def clip_positive(r, sig_floor=1e-3):
    """Return a mask of positive outliers of a smoothed ratio.

    Parameters
    ----------
    r : ndarray, shape (n,)
        Normalized ratio with NaN at masked rows, with n the number of rows.
    sig_floor : float, default 1e-3
        Lower limit of the robust standard deviation.

    Returns
    -------
    ndarray of bool, shape (n,)
        True for rows clipped by criterion c (see the module docstring),
        including the grown neighbors.
    """
    clip = np.zeros(r.size, bool)
    for _ in range(NITER):
        x = np.where(clip, np.nan, r)
        fill = np.where(np.isfinite(x), x, np.nanmedian(x))
        med = median_filter(fill, size=MED_ROWS, mode="nearest")
        res = x - med
        mad = median_filter(np.nan_to_num(np.abs(res), nan=np.nanmedian(np.abs(res))), size=MAD_ROWS, mode="nearest")
        sig = np.maximum(1.4826 * mad, sig_floor)
        new = np.isfinite(res) & (res > CLIP_SIGMA * sig) & ~clip
        if not new.any():
            break
        idx = np.flatnonzero(new)
        for d in range(-GROW, GROW + 1):
            clip[np.clip(idx + d, 0, r.size - 1)] = True
    return clip


def o2_windows(w, bl_norm):
    """Return the O2 A band R- and P-branch windows found from the BL spectrum.

    Parameters
    ----------
    w : ndarray, shape (n,)
        Vacuum wavelengths in Angstrom, LBT frame, increasing, with n the
        number of rows.
    bl_norm : ndarray, shape (n,)
        BL divided by its continuum.

    Returns
    -------
    dict
        "R" and "P": (start, end) in Angstrom. R starts at the first row below
        0.5 of the continuum in 7590-7625 A and ends at the start of the
        longest run above 0.85 in 7612-7628 A (the gap at the band origin);
        P starts at the end of that run and ends at the plot limit O2[1].
    """
    s = np.convolve(np.nan_to_num(bl_norm, nan=1.0), np.ones(3) / 3, mode="same")
    sel = (w > 7590) & (w < 7625) & (s < 0.5)
    r0 = float(w[np.flatnonzero(sel)[0]])
    reg = np.flatnonzero((w > 7612) & (w < 7628))
    hi = s[reg] > 0.85
    best, cur, start, bstart = 0, 0, 0, 0
    for k, h in enumerate(hi):
        if h:
            if cur == 0:
                start = k
            cur += 1
            if cur > best:
                best, bstart = cur, start
        else:
            cur = 0
    g0, g1 = float(w[reg[bstart]]), float(w[reg[bstart + best - 1]])
    return {"R": (r0, g0), "P": (g1, O2[1]), "gap": (g0, g1)}


def o2_figure(outdir):
    """Make the cleaned O2 A band figure and its data table.

    Parameters
    ----------
    outdir : str
        Output folder.

    Returns
    -------
    None
        Writes fig_o2_aband_m80_clean.{png,pdf} and o2_aband_m80_data.csv.
    """
    arm = "r"
    rows = E.frame_log()
    wc = E.wavecal(arm)
    i = int(np.flatnonzero(wc["m"] == 80)[0])
    bl = E.visits(rows, arm, "BL"); dl = E.visits(rows, arm, "DL"); sky = E.visits(rows, arm, "SKY")
    prod = np.load(f"{E.ROOT}/work/products_{arm}.npz")
    BL = np.mean([x["flux"] for x in bl], axis=0)[i]
    BLV = np.sum([x["var"] for x in bl], axis=0)[i] / len(bl) ** 2
    DL = np.mean([x["flux"] for x in dl], axis=0)[i]
    SK = np.mean([x["flux"] for x in sky], axis=0)[i]
    CO = prod["coadd"][i]; COV = prod["coadd_var"][i]
    groups = [0, 1, 2, 3]
    w0 = wc["wave"][i, groups[0]]

    def onto(a):
        """Return a spectrum summed over F1-F4 on the wavelengths of group 0.

        Parameters
        ----------
        a : ndarray, shape (4, n)
            One order of a spectrum or variance, per group.

        Returns
        -------
        ndarray, shape (n,)
            Sum over the four groups after linear interpolation onto the
            wavelengths of group 0 (the variance is interpolated the same way,
            neglecting the correlation the interpolation introduces).
        """
        return np.nansum([np.interp(w0, wc["wave"][i, g], a[g], left=np.nan, right=np.nan) for g in groups], axis=0)

    spec = {"BL (Mean of 4 Visits)": onto(BL), "DL (Mean of 5)": onto(DL), "SKY (Mean of 3)": onto(SK),
            "DL - SKY (Co-Add)": onto(CO)}
    blv, cov = onto(BLV), onto(COV)
    num, den = spec["DL - SKY (Co-Add)"], spec["BL (Mean of 4 Visits)"]

    # original lower panel, for the table
    ratio = num / den
    rn_orig = cont_norm(np.convolve(np.nan_to_num(ratio, nan=0.0), np.ones(9) / 9, mode="same"), size=1501, pct=90)

    # cleaned ratio
    bl_norm = cont_norm(den)
    code = np.zeros(w0.size, int)
    m_a = ~(bl_norm >= BL_MIN)                                  # includes NaN
    code[m_a] |= 1
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(m_a, np.nan, num / den)
        rv = np.where(m_a, np.nan, r ** 2 * (cov / num ** 2 + blv / den ** 2))
    rs, rsv = nan_boxcar(r, rv)
    rs[m_a] = np.nan                                            # keep criterion-a rows empty after smoothing
    rsv[m_a] = np.nan
    env = nan_envelope(rs)
    rc = rs / env
    sig = np.sqrt(rsv) / env
    m_b = ~m_a & np.isfinite(rc) & (sig > SIG_MAX)
    code[m_b] |= 2
    rc[m_b] = np.nan
    m_c = clip_positive(rc) & np.isfinite(rc)
    code[m_c] |= 4
    rc[m_c] = np.nan
    code[~np.isfinite(rc) & (code == 0)] |= 8                   # too few valid rows in the boxcar window
    inwin = (w0 >= O2[0]) & (w0 <= O2[1])
    print(f"O2 figure rows in window: {inwin.sum()}; masked a (BL < {BL_MIN}): {(m_a & inwin).sum()}, "
          f"b (sigma > {SIG_MAX}): {(m_b & inwin).sum()}, c (outliers): {(m_c & inwin).sum()}, "
          f"total NaN: {(~np.isfinite(rc) & inwin).sum()}")
    win = o2_windows(w0, bl_norm)
    print(f"O2 windows (vacuum A, LBT frame): R {win['R'][0]:.2f}-{win['R'][1]:.2f}, gap {win['gap'][0]:.2f}-{win['gap'][1]:.2f}, "
          f"P {win['P'][0]:.2f}-{win['P'][1]:.2f}")

    cmap = plt.get_cmap("viridis")
    fig, axs = plt.subplots(2, 1, figsize=(15, 9.5), gridspec_kw=dict(height_ratios=[3, 1.5]), sharex=True)
    off = 0.0
    norm_cols = {}
    for k, (lab, f) in enumerate(spec.items()):
        n = cont_norm(f)
        if "DL - SKY" in lab:
            n = np.convolve(np.nan_to_num(n, nan=1.0), np.ones(5) / 5, mode="same")
        norm_cols[lab] = n
        axs[0].plot(w0, n - off, lw=0.6, color=cmap(k / 4), label=lab + (" (5-Row Boxcar)" if "DL - SKY" in lab else ""))
        off += 1.1
    axs[1].plot(w0, rc, lw=0.7, color="k")
    for ax, ybar, size in ((axs[0], 1.17, 10), (axs[1], 1.33, 9)):
        for key, lab in (("R", r"O$_2$ A Band: R Branch"), ("P", r"O$_2$ A Band: P Branch")):
            a, b = win[key]
            ax.hlines(ybar, a, b, color="0.15", lw=2.0)
            ax.vlines([a, b], ybar - 0.035 * (2 if ax is axs[0] else 1), ybar + 0.035 * (2 if ax is axs[0] else 1), color="0.15", lw=1.2)
            ax.text(0.5 * (a + b), ybar + (0.05 if ax is axs[0] else 0.03), lab, ha="center", va="bottom", fontsize=size)
    axs[0].set_xlim(*O2)
    axs[0].set_ylim(-3.6, 1.42)
    axs[0].legend(loc="lower left", fontsize=8.5, ncol=2)
    axs[0].set_ylabel("Normalized Flux (Offset)")
    axs[0].set_title(r"O$_2$ A Band, Red Order m = 80, Fibers F1-F4 Summed (LBT Frame, Vacuum Wavelengths)")
    axs[1].set_ylabel("(DL - SKY) / BL\n(9-Row Boxcar, Normalized)")
    axs[1].set_xlabel("Vacuum Wavelength, LBT Frame (Angstrom)")
    axs[1].set_ylim(0.0, 1.5)
    axs[1].text(0.995, 0.04, f"Removed (NaN): BL < {BL_MIN:.2f} of Continuum, 1-Sigma > {SIG_MAX:.2f}, "
                f"> {CLIP_SIGMA:.0f}-Sigma Positive Outliers", transform=axs[1].transAxes, ha="right", va="bottom",
                fontsize=8, color="0.3")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"fig_o2_aband_m80_clean.{ext}"), dpi=200)
    plt.close(fig)

    with open(os.path.join(outdir, "o2_aband_m80_data.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["wavelength_vac_A", "bl_sum", "bl_sum_var", "dl_sum", "sky_sum", "dlsky_sum", "dlsky_sum_var",
                     "bl_norm", "dl_norm", "sky_norm", "dlsky_norm_boxcar5", "ratio_norm_boxcar9_original",
                     "ratio_norm_boxcar9_clean", "ratio_clean_sigma", "mask_code"])
        for k in np.flatnonzero(inwin):
            wr.writerow([f"{w0[k]:.4f}", f"{den[k]:.6g}", f"{blv[k]:.6g}", f"{spec['DL (Mean of 5)'][k]:.6g}",
                         f"{spec['SKY (Mean of 3)'][k]:.6g}", f"{num[k]:.6g}", f"{cov[k]:.6g}",
                         f"{norm_cols['BL (Mean of 4 Visits)'][k]:.5f}", f"{norm_cols['DL (Mean of 5)'][k]:.5f}",
                         f"{norm_cols['SKY (Mean of 3)'][k]:.5f}", f"{norm_cols['DL - SKY (Co-Add)'][k]:.5f}",
                         f"{rn_orig[k]:.5f}", "" if not np.isfinite(rc[k]) else f"{rc[k]:.5f}",
                         "" if not np.isfinite(sig[k]) else f"{sig[k]:.5f}", int(code[k])])


def parabola_peak(v, c, half=PEAK_HALF):
    """Return the velocity of the minimum of a chi^2 curve from a parabola fit.

    Parameters
    ----------
    v : ndarray, shape (nv,)
        Velocity grid in m/s, with nv the number of grid points.
    c : ndarray, shape (nv,)
        Summed chi^2 on that grid.
    half : float, default PEAK_HALF
        Half width in m/s of the fit window around the grid minimum.

    Returns
    -------
    float
        Velocity of the parabola vertex in m/s; NaN if the vertex is not a
        minimum or falls outside the fit window.
    """
    k = int(np.nanargmin(c))
    sel = np.abs(v - v[k]) <= half
    a, b, _ = np.polyfit(v[sel], c[sel], 2)
    if a <= 0:
        return np.nan
    x = -b / (2 * a)
    return float(x) if abs(x - v[k]) <= half else np.nan


def velocity_figures(outdir):
    """Redraw the template-fit (velocity shift) figures with fitted-peak lines.

    Parameters
    ----------
    outdir : str
        Output folder.

    Returns
    -------
    None
        Writes fig_velocity_shift_{red,blue}.{png,pdf},
        velocity_shift_curves.csv and velocity_shift_peaks.csv.
    """
    z = np.load(f"{E.ROOT}/work/velocity_fits.npz")
    vg = z["vgrid"]
    table = {(r["arm"], r["kind"], r["data"]): r for r in csv.DictReader(open(f"{E.ROOT}/reduced_local/velocity_table.csv"))}
    curve_rows, peak_rows = [], []
    for arm in ("r", "b"):
        name = E.ARMS[arm]
        fig, axs = plt.subplots(1, 4, figsize=(17, 4.4), sharex=True)
        cmap = plt.get_cmap("viridis")
        use = [E.FIBER_INDEX[arm][k] for k in range(3)]          # F1-F3, as in measure_velocities.py
        for ax, kind in zip(axs, KINDS):
            idx = [j for j in range(len(z["curve_kind"])) if z["curve_arm"][j] == name and z["curve_kind"][j] == kind]
            for n, j in enumerate(idx):
                c = z["curves"][j][use].sum(0)
                d = c - np.nanmin(c)
                y = 1.0 - d / np.nanmax(d)
                col = cmap(n / max(len(idx) - 1, 1))
                vp = parabola_peak(vg, c)
                data = str(z["curve_data"][j])
                label = data.split("+")[0][-7:]
                ax.plot(vg, y, color=col, lw=1.2, label=f"{label}: {vp:+.0f} m/s")
                ax.axvline(vp, color=col, ls="--", lw=0.9)
                t = table.get((name, kind, data), {})
                peak_rows.append(dict(arm=name, panel=kind, data=data, curve_peak_ms=f"{vp:.1f}",
                                      table_measured_ms=t.get("measured_ms", ""), table_err_ms=t.get("err_ms", ""),
                                      table_model_ms=t.get("expected_model_ms", "")))
                for vv, yy in zip(vg, y):
                    curve_rows.append(dict(arm=name, panel=kind, data=data, velocity_ms=f"{vv:.0f}",
                                           one_minus_dchi2_norm=f"{yy:.5f}"))
            ax.axvline(0, color="k", lw=0.5)
            ax.set_title(TITLES[kind], fontsize=10)
            ax.set_xlabel("Velocity Relative to BL Template (m/s)")
            ax.legend(fontsize=7, loc="lower center")
            ax.set_ylim(-0.02, 1.05)
        axs[0].set_ylabel(r"1 - $\Delta\chi^2$ / Max (Fibers F1-F3, All Orders)")
        fig.suptitle(f"{name} Arm: Solar-Line Template Fits Against the Bright Limb (Dashed Lines = Fitted Peaks)")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(outdir, f"fig_velocity_shift_{name.lower()}.{ext}"), dpi=200)
        plt.close(fig)
    for fname, rws in (("velocity_shift_curves.csv", curve_rows), ("velocity_shift_peaks.csv", peak_rows)):
        with open(os.path.join(outdir, fname), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rws[0].keys())); wr.writeheader(); wr.writerows(rws)
    for r in peak_rows:
        print(f"{r['arm']:4s} {r['panel']:24s} {r['data'][:30]:30s} curve peak {float(r['curve_peak_ms']):8.1f}  "
              f"table {r['table_measured_ms']:>8s} +- {r['table_err_ms']:>6s}  model {r['table_model_ms']:>7s}")


def main(outdir):
    """Make both figures and tables; see the module docstring.

    Parameters
    ----------
    outdir : str
        Output folder (created if missing).
    """
    os.makedirs(outdir, exist_ok=True)
    o2_figure(outdir)
    velocity_figures(outdir)


if __name__ == "__main__":
    main(sys.argv[1])
