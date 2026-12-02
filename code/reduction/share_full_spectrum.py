#!/usr/bin/env python3
"""Full-spectrum version of the cleaned two-panel O2 A band figure, all orders of both arms.

Applies the processing of share_o2_velocity_figs.py (item 1) to every
echelle order of both arms: BL (mean of the 4 visits), DL (mean of the 5
frames), SKY (mean of the 3 frames) and the DL - SKY co-add, each summed over
fibers F1-F4 on the wavelengths of fiber group 0 and divided by its running
95th-percentile continuum (801 rows); and the ratio (DL - SKY)/BL with the
same cleaning (rows set to NaN where BL < BL_MIN of its continuum, where the
1-sigma uncertainty of the smoothed, normalized ratio exceeds SIG_MAX, and
positive outliers above CLIP_SIGMA robust sigma), smoothed with a NaN-aware
9-row boxcar and divided by its running 90th-percentile continuum (1501 rows).
EDGE rows at each end of an order are dropped (blaze fall-off).

Outputs per arm:

* an overview figure of the whole arm in the same two-panel form, with each
  overlap between adjacent orders cut where their BL signals cross
  (order_cuts); the lower panel also shows the ratio median-binned to BIN_A
  Angstrom so the broad structure stays visible;
* a multi-page PDF with one page per order in the exact form of the O2 A
  band figure;
* a gzipped CSV with every plotted value;

and one figure with both arms in four panels, top to bottom: blue spectra,
blue ratio, red ratio, red spectra (the red pair swapped so that the two
ratio panels sit next to each other in the middle).

The telluric windows of es_common.TELLURIC (chosen from the telluric map,
qa_telluric_map.py) are marked with labeled horizontal bars. CD3 has no
discrete telluric bands; there the bars mark the broad O2-O2 collision-induced
absorption bands at 477 and 532 nm (band centers from Thalman & Volkamer 2013,
PCCP 15, 15371; +-15 A drawn, an approximate width), and a note states that the
running continuum normalization flattens such broad absorption (and the O3
Chappuis continuum).

Usage
-----
python3 share_full_spectrum.py OUTDIR

Parameters
----------
OUTDIR : str
    Folder for the figures and tables (created if missing).

Returns
-------
None
    Writes OUTDIR/fig_full_spectrum_{red,blue}.{png,pdf},
    OUTDIR/fig_full_spectrum_{red,blue}_orders.pdf,
    OUTDIR/fig_full_spectrum_blue_red.{png,pdf} with
    OUTDIR/fig_full_spectrum_blue_red_data.csv (exactly the plotted values), and
    OUTDIR/full_spectrum_{red,blue}_data.csv.gz (column shown_in_overview
    marks the rows drawn in the overview), and prints the masking statistics
    per order.
"""
import csv
import gzip
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import percentile_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
from share_o2_velocity_figs import (cont_norm, nan_envelope, nan_boxcar, clip_positive,  # noqa: E402
                                    BL_MIN, SIG_MAX, CLIP_SIGMA)

EDGE = 150
BIN_A = 1.0
WINDOW_LABELS = {(7590.0, 7712.0): r"O$_2$ A Band", (8125.0, 8350.0): r"H$_2$O (0.82 $\mu$m Band)",
                 (8930.0, 9070.0): r"H$_2$O (0.94 $\mu$m Band)",
                 (4759.0, 4789.0): r"O$_2$-O$_2$ CIA (477 nm, Broad)", (5308.0, 5338.0): r"O$_2$-O$_2$ CIA (532 nm, Broad)"}
NOTE_BLUE = r"No Discrete Telluric Bands in CD3; Broad O$_2$-O$_2$ and O$_3$ (Chappuis) Absorption Is Flattened by the Normalization"
LABELS = ["BL (Mean of 4 Visits)", "DL (Mean of 5)", "SKY (Mean of 3)", "DL - SKY (Co-Add)"]


def order_products(arm, i, rows, prod, wc):
    """Return the plotted quantities of one order (see the module docstring).

    Parameters
    ----------
    arm : str
        "r" or "b".
    i : int
        Order index (0-14).
    rows : list of dict
        Frame log rows.
    prod : numpy NpzFile
        work/products_<arm>.npz (co-add and its variance).
    wc : dict
        es_common.wavecal(arm).

    Returns
    -------
    dict
        ``w`` (vacuum Angstrom, LBT frame), ``norm`` (dict label -> normalized
        spectrum), ``raw`` (dict label -> fiber-summed spectrum, ADU/s),
        ``ratio`` (cleaned, normalized ratio), ``sigma`` (its 1-sigma error),
        ``code`` (mask code: 1 BL low, 2 noisy, 4 outlier, 8 too few rows,
        16 order edge), all shape (n,), with n the number of rows.
    """
    BL = np.mean([x["flux"] for x in _V[arm]["BL"]], axis=0)[i]
    BLV = np.sum([x["var"] for x in _V[arm]["BL"]], axis=0)[i] / len(_V[arm]["BL"]) ** 2
    DL = np.mean([x["flux"] for x in _V[arm]["DL"]], axis=0)[i]
    SK = np.mean([x["flux"] for x in _V[arm]["SKY"]], axis=0)[i]
    CO, COV = prod["coadd"][i], prod["coadd_var"][i]
    w0 = wc["wave"][i, 0]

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
            wavelengths of group 0 (increasing-wavelength order is handled);
            NaN where any group has no data, so that the mix of fibers, which
            differs between BL and DL - SKY, is the same at every row.
        """
        out = []
        for g in range(4):
            wg = wc["wave"][i, g]
            o = np.argsort(wg)
            out.append(np.interp(w0, wg[o], a[g][o], left=np.nan, right=np.nan))
        return np.sum(out, axis=0)          # NaN where any group lacks data (order ends), so the fiber mix is constant

    raw = dict(zip(LABELS, (onto(BL), onto(DL), onto(SK), onto(CO))))
    blv, cov = onto(BLV), onto(COV)
    num, den = raw[LABELS[3]], raw[LABELS[0]]
    norm = {}
    for lab in LABELS:
        nn = cont_norm(raw[lab])
        if lab == LABELS[3]:
            nn = np.convolve(np.nan_to_num(nn, nan=1.0), np.ones(5) / 5, mode="same")
        norm[lab] = nn
    n = w0.size
    code = np.zeros(n, int)
    edge = np.zeros(n, bool); edge[:EDGE] = True; edge[n - EDGE:] = True
    bl_norm = cont_norm(den)
    m_a = ~(bl_norm >= BL_MIN)
    code[m_a] |= 1
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(m_a, np.nan, num / den)
        rv = np.where(m_a, np.nan, r ** 2 * (cov / num ** 2 + blv / den ** 2))
    rs, rsv = nan_boxcar(r, rv)
    rs[m_a] = np.nan; rsv[m_a] = np.nan
    env = nan_envelope(rs)
    rc = rs / env
    sig = np.sqrt(rsv) / env
    m_b = ~m_a & np.isfinite(rc) & (sig > SIG_MAX)
    code[m_b] |= 2; rc[m_b] = np.nan
    m_c = clip_positive(rc) & np.isfinite(rc)
    code[m_c] |= 4; rc[m_c] = np.nan
    code[~np.isfinite(rc) & (code == 0)] |= 8
    code[edge] |= 16
    rc[edge] = np.nan
    for lab in LABELS:
        norm[lab] = np.where(edge, np.nan, norm[lab])
    return dict(w=w0, norm=norm, raw=raw, ratio=rc, sigma=sig, code=code, blv=blv, cov=cov)


_V = {}


def bars(ax, lo, hi, y, dy, size, short=False):
    """Draw the labeled telluric-window bars that fall inside a wavelength range.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    lo, hi : float
        Wavelength range of the axes, Angstrom.
    y : float
        Height of the bars in data units.
    dy : float
        Half height of the end ticks.
    size : float
        Font size of the labels.
    short : bool, default False
        Unused placeholder for a shorter label style.
    """
    for (a, b), lab in WINDOW_LABELS.items():
        a2, b2 = max(a, lo), min(b, hi)
        if b2 <= a2:
            continue
        ax.hlines(y, a2, b2, color="0.15", lw=2.0)
        ax.vlines([v for v in (a, b) if lo <= v <= hi], y - dy, y + dy, color="0.15", lw=1.2)
        xm, ha = 0.5 * (a2 + b2), "center"
        if xm - lo < 0.08 * (hi - lo):          # keep labels near the panel edges inside the axes
            xm, ha = a2, "left"
        elif hi - xm < 0.08 * (hi - lo):
            xm, ha = b2, "right"
        ax.text(xm, y + dy * 1.3, lab, ha=ha, va="bottom", fontsize=size)


def binned(w, y, width):
    """Return the median of a spectrum in wavelength bins.

    Parameters
    ----------
    w, y : ndarray, shape (n,)
        Wavelengths (Angstrom) and values (NaN ignored), with n the number of
        rows.
    width : float
        Bin width in Angstrom.

    Returns
    -------
    wb, yb : ndarray, shape (k,)
        Bin centers and medians (bins with fewer than 5 valid rows dropped),
        with k the number of bins kept.
    """
    ok = np.isfinite(w) & np.isfinite(y)
    if ok.sum() < 5:
        return np.array([]), np.array([])
    edges = np.arange(np.nanmin(w[ok]), np.nanmax(w[ok]) + width, width)
    idx = np.digitize(w[ok], edges)
    wb, yb = [], []
    for k in np.unique(idx):
        s = idx == k
        if s.sum() >= 5:
            wb.append(np.median(w[ok][s])); yb.append(np.median(y[ok][s]))
    return np.array(wb), np.array(yb)


def page(ax0, ax1, d, arm, m, cmap):
    """Draw one order in the two-panel form of the O2 A band figure.

    Parameters
    ----------
    ax0, ax1 : matplotlib.axes.Axes
        Upper (spectra) and lower (ratio) axes.
    d : dict
        order_products() result.
    arm : str
        "r" or "b".
    m : int
        Echelle order number.
    cmap : matplotlib colormap
        Colormap for the four spectra.
    """
    w = d["w"]
    off = 0.0
    for k, lab in enumerate(LABELS):
        ax0.plot(w, d["norm"][lab] - off, lw=0.6, color=cmap(k / 4), rasterized=True,
                 label=lab + (" (5-Row Boxcar)" if lab == LABELS[3] else ""))
        off += 1.1
    ax1.plot(w, d["ratio"], lw=0.7, color="k", rasterized=True)
    lo, hi = np.nanmin(w[EDGE:-EDGE]), np.nanmax(w[EDGE:-EDGE])
    for ax in (ax0, ax1):
        ax.set_xlim(lo, hi)
    bars(ax0, lo, hi, 1.17, 0.07, 10)
    bars(ax1, lo, hi, 1.33, 0.035, 9)
    ax0.set_ylim(-3.6, 1.42)
    ax0.legend(loc="lower left", fontsize=8.5, ncol=2)
    ax0.set_ylabel("Normalized Flux (Offset)")
    ax0.set_title(f"{E.ARMS[arm]} Arm, Order m = {m}, Fibers F1-F4 Summed (LBT Frame, Vacuum Wavelengths)")
    ax1.set_ylabel("(DL - SKY) / BL\n(9-Row Boxcar, Normalized)")
    ax1.set_xlabel("Vacuum Wavelength, LBT Frame (Angstrom)")
    ax1.set_ylim(0.0, 1.5)
    ax1.text(0.995, 0.04, f"Removed (NaN): BL < {BL_MIN:.2f} of Continuum, 1-Sigma > {SIG_MAX:.2f}, "
             f"> {CLIP_SIGMA:.0f}-Sigma Positive Outliers, {EDGE} Rows at Each Order End", transform=ax1.transAxes,
             ha="right", va="bottom", fontsize=8, color="0.3")


def order_cuts(ords):
    """Return, for each order, the wavelength interval shown in the overview figure.

    Adjacent orders overlap at their ends. In each overlap the cut is placed
    where the BL continuum envelopes (running 95th percentile of the fiber-
    summed count rate, 801 rows) of the two orders are equal, so every
    wavelength is shown from the order with more signal; without a crossing,
    the cut is the middle of the overlap.

    Parameters
    ----------
    ords : list of tuple
        (order index, order number, order_products() result), sorted by
        median wavelength.

    Returns
    -------
    list of tuple
        (lo, hi) in Angstrom for each order, in the same sequence.
    """
    env, rng = [], []
    for _, _, d in ords:
        w = d["w"]
        e = percentile_filter(np.nan_to_num(d["raw"][LABELS[0]], nan=0.0), 95, size=801, mode="nearest")
        ok = np.isfinite(d["norm"][LABELS[0]]) & np.isfinite(w)
        o = np.argsort(w[ok])
        env.append((w[ok][o], e[ok][o]))
        rng.append([float(w[ok].min()), float(w[ok].max())])
    cuts = [list(r) for r in rng]
    for k in range(len(ords) - 1):
        (wa, ea), (wb, eb) = env[k], env[k + 1]
        lo, hi = rng[k + 1][0], rng[k][1]
        if hi <= lo:
            continue
        grid = np.linspace(lo, hi, 400)
        diff = np.interp(grid, wa, ea) - np.interp(grid, wb, eb)
        sgn = np.flatnonzero(np.diff(np.sign(diff)) != 0)
        c = float(grid[sgn[0]]) if sgn.size else 0.5 * (lo + hi)
        cuts[k][1] = c
        cuts[k + 1][0] = c
    return [tuple(c) for c in cuts]


def draw_spectra(ax, ords, cuts, cmap, legend=True):
    """Draw the four normalized, offset spectra of all orders of one arm.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    ords : list of tuple
        (order index, order number, order_products() result), sorted by
        median wavelength.
    cuts : list of tuple
        Wavelength interval shown for each order (order_cuts()).
    cmap : matplotlib colormap
        Colormap for the four spectra.
    legend : bool, default True
        Draw the legend.
    """
    for j, (i, m, d) in enumerate(ords):
        show = (d["w"] >= cuts[j][0]) & (d["w"] <= cuts[j][1])
        off = 0.0
        for k, lab in enumerate(LABELS):
            ax.plot(d["w"], np.where(show, d["norm"][lab], np.nan) - off, lw=0.35, color=cmap(k / 4), rasterized=True,
                    label=(lab + (" (5-Row Boxcar)" if lab == LABELS[3] else "")) if j == 0 else None)
            off += 1.1
    ax.set_ylim(-3.6, 1.42)
    ax.set_ylabel("Normalized Flux (Offset)")
    if legend:
        ax.legend(loc="lower left", fontsize=8.5, ncol=2)


def draw_ratio(ax, ords, cuts, legend=True, note=None):
    """Draw the cleaned ratio of all orders of one arm with its 1 A median bins.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    ords : list of tuple
        (order index, order number, order_products() result), sorted by
        median wavelength.
    cuts : list of tuple
        Wavelength interval shown for each order (order_cuts()).
    legend : bool, default True
        Draw the legend and the note on the removed rows.
    note : str or None, default None
        Extra note drawn at the lower center of the panel (used for CD3).
    """
    for j, (i, m, d) in enumerate(ords):
        show = (d["w"] >= cuts[j][0]) & (d["w"] <= cuts[j][1])
        rshow = np.where(show, d["ratio"], np.nan)
        ax.plot(d["w"], rshow, lw=0.3, color="0.6", rasterized=True, label="9-Row Boxcar" if j == 0 else None)
        wb, yb = binned(d["w"], rshow, BIN_A)
        ax.plot(wb, yb, lw=1.0, color="k", label=f"Median in {BIN_A:.0f} A Bins" if j == 0 else None)
    ax.set_ylim(0.0, 1.5)
    ax.set_ylabel("(DL - SKY) / BL\n(Normalized)")
    if legend:
        ax.legend(loc="lower left", fontsize=8.5, ncol=2)
        ax.text(0.995, 0.04, f"Removed (NaN): BL < {BL_MIN:.2f} of Continuum, 1-Sigma > {SIG_MAX:.2f}, "
                f"> {CLIP_SIGMA:.0f}-Sigma Positive Outliers, {EDGE} Rows at Each Order End", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="0.3")
    if note:
        ax.text(0.995, 0.115, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.25")


def write_figure_csv(store, path):
    """Write exactly the values drawn in the four-panel blue/red figure.

    One row per detector row drawn in the figure (row_type "row": the four
    continuum-normalized spectra before the display offsets of 0, -1.1, -2.2
    and -3.3, and the 9-row boxcar ratio drawn in gray) and one row per 1 A
    bin of the ratio drawn in black (row_type "bin_1A"; wavelength = median
    wavelength of the rows in the bin). Empty fields are NaN or not
    applicable.

    Parameters
    ----------
    store : dict
        "r" and "b" -> (ords, cuts) as built in main().
    path : str
        Output CSV.
    """
    cols = ["arm", "order_m", "row_type", "wavelength_vac_A", "bl_norm", "dl_norm", "sky_norm", "dlsky_norm_boxcar5",
            "ratio_norm_boxcar9", "ratio_median_1A"]
    fmt = lambda x: "" if not np.isfinite(x) else f"{x:.5f}"   # noqa: E731
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        for arm in ("b", "r"):
            ords, cuts = store[arm]
            for j, (i, m, d) in enumerate(ords):
                show = (d["w"] >= cuts[j][0]) & (d["w"] <= cuts[j][1])
                o = np.flatnonzero(show)
                o = o[np.argsort(d["w"][o])]
                for k in o:
                    wr.writerow([E.ARMS[arm], m, "row", f"{d['w'][k]:.4f}", *(fmt(d["norm"][lab][k]) for lab in LABELS),
                                 fmt(d["ratio"][k]), ""])
                wb, yb = binned(d["w"], np.where(show, d["ratio"], np.nan), BIN_A)
                for x, y in zip(wb, yb):
                    wr.writerow([E.ARMS[arm], m, "bin_1A", f"{x:.4f}", "", "", "", "", "", fmt(y)])


def combined_figure(store, outdir, cmap):
    """Write the four-panel figure: blue spectra, blue ratio, red ratio, red spectra (top to bottom).

    The red pair is in swapped order so that the two ratio panels sit in the
    middle, next to each other.

    Parameters
    ----------
    store : dict
        "r" and "b" -> (ords, cuts) as built in main().
    outdir : str
        Output folder.
    cmap : matplotlib colormap
        Colormap for the four spectra.

    Returns
    -------
    None
        Writes OUTDIR/fig_full_spectrum_blue_red.{png,pdf} and
        OUTDIR/fig_full_spectrum_blue_red_data.csv (write_figure_csv).
    """
    fig = plt.figure(figsize=(18, 17))
    gs = fig.add_gridspec(5, 1, height_ratios=[3, 1.5, 0.32, 1.5, 3], hspace=0.06)
    axb0 = fig.add_subplot(gs[0]); axb1 = fig.add_subplot(gs[1], sharex=axb0)
    axr1 = fig.add_subplot(gs[3]); axr0 = fig.add_subplot(gs[4], sharex=axr1)
    for arm, ax_s, ax_r in (("b", axb0, axb1), ("r", axr0, axr1)):
        ords, cuts = store[arm]
        lo = min(c[0] for c in cuts); hi = max(c[1] for c in cuts)
        draw_spectra(ax_s, ords, cuts, cmap, legend=True)
        draw_ratio(ax_r, ords, cuts, legend=True, note=NOTE_BLUE if arm == "b" else None)
        for ax in (ax_s, ax_r):
            ax.set_xlim(lo, hi)
        bars(ax_s, lo, hi, 1.17, 0.07, 10)
        bars(ax_r, lo, hi, 1.33, 0.035, 9)
    plt.setp(axb0.get_xticklabels(), visible=False)
    plt.setp(axr1.get_xticklabels(), visible=False)
    axb1.set_xlabel("Vacuum Wavelength, LBT Frame (Angstrom)")
    axr0.set_xlabel("Vacuum Wavelength, LBT Frame (Angstrom)")
    axb0.set_title("Blue Arm (CD3), All 15 Orders, Fibers F1-F4 Summed (LBT Frame, Vacuum Wavelengths)", fontsize=12)
    axr1.set_title("Red Arm (CD6), All 15 Orders, Fibers F1-F4 Summed (LBT Frame, Vacuum Wavelengths)", fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.975, bottom=0.04)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"fig_full_spectrum_blue_red.{ext}"), dpi=200)
    plt.close(fig)
    write_figure_csv(store, os.path.join(outdir, "fig_full_spectrum_blue_red_data.csv"))


def main(outdir):
    """Make the figures and tables for both arms; see the module docstring.

    Parameters
    ----------
    outdir : str
        Output folder (created if missing).
    """
    os.makedirs(outdir, exist_ok=True)
    rows = E.frame_log()
    cmap = plt.get_cmap("viridis")
    store = {}
    for arm in ("r", "b"):
        name = E.ARMS[arm].lower()
        _V[arm] = {t: E.visits(rows, arm, t) for t in ("BL", "DL", "SKY")}
        wc = E.wavecal(arm)
        prod = np.load(f"{E.ROOT}/work/products_{arm}.npz")
        ords = [(i, int(wc["m"][i]), order_products(arm, i, rows, prod, wc)) for i in range(wc["m"].size)]
        ords.sort(key=lambda x: np.nanmedian(x[2]["w"]))
        cuts = order_cuts(ords)
        store[arm] = (ords, cuts)
        # multi-page PDF, one order per page
        with PdfPages(os.path.join(outdir, f"fig_full_spectrum_{name}_orders.pdf")) as pdf:
            for i, m, d in ords:
                fig, axs = plt.subplots(2, 1, figsize=(15, 9.5), gridspec_kw=dict(height_ratios=[3, 1.5]), sharex=True)
                page(axs[0], axs[1], d, arm, m, cmap)
                fig.tight_layout(); pdf.savefig(fig, dpi=150); plt.close(fig)
                c = d["code"][EDGE:-EDGE]
                print(f"{E.ARMS[arm]:4s} m = {m:3d}  {np.nanmin(d['w'][EDGE:-EDGE]):7.1f}-{np.nanmax(d['w'][EDGE:-EDGE]):7.1f} A  "
                      f"rows {c.size}: NaN {int((c > 0).sum())} (BL low {int((c & 1 > 0).sum())}, noisy {int((c & 2 > 0).sum())}, "
                      f"outliers {int((c & 4 > 0).sum())}, few {int((c & 8 > 0).sum())})", flush=True)
        # overview of the whole arm
        fig, axs = plt.subplots(2, 1, figsize=(18, 9.5), gridspec_kw=dict(height_ratios=[3, 1.5]), sharex=True)
        lo = min(np.nanmin(d["w"][EDGE:-EDGE]) for _, _, d in ords); hi = max(np.nanmax(d["w"][EDGE:-EDGE]) for _, _, d in ords)
        for j, (i, m, d) in enumerate(ords):
            show = (d["w"] >= cuts[j][0]) & (d["w"] <= cuts[j][1])
            off = 0.0
            for k, lab in enumerate(LABELS):
                axs[0].plot(d["w"], np.where(show, d["norm"][lab], np.nan) - off, lw=0.35, color=cmap(k / 4), rasterized=True,
                            label=(lab + (" (5-Row Boxcar)" if lab == LABELS[3] else "")) if j == 0 else None)
                off += 1.1
            rshow = np.where(show, d["ratio"], np.nan)
            axs[1].plot(d["w"], rshow, lw=0.3, color="0.6", rasterized=True,
                        label="9-Row Boxcar" if j == 0 else None)
            wb, yb = binned(d["w"], rshow, BIN_A)
            axs[1].plot(wb, yb, lw=1.0, color="k", label=f"Median in {BIN_A:.0f} A Bins" if j == 0 else None)
        for ax in axs:
            ax.set_xlim(lo, hi)
        bars(axs[0], lo, hi, 1.17, 0.07, 10)
        bars(axs[1], lo, hi, 1.33, 0.035, 9)
        axs[0].set_ylim(-3.6, 1.42)
        axs[0].legend(loc="lower left", fontsize=8.5, ncol=2)
        axs[0].set_ylabel("Normalized Flux (Offset)")
        axs[0].set_title(f"{E.ARMS[arm]} Arm, All {len(ords)} Orders (Overlaps Cut Where the BL Signals Cross), "
                         f"Fibers F1-F4 Summed (LBT Frame, Vacuum Wavelengths)", fontsize=11)
        axs[1].set_ylabel("(DL - SKY) / BL\n(Normalized)")
        axs[1].set_xlabel("Vacuum Wavelength, LBT Frame (Angstrom)")
        axs[1].set_ylim(0.0, 1.5)
        axs[1].legend(loc="lower left", fontsize=8.5, ncol=2)
        axs[1].text(0.995, 0.04, f"Removed (NaN): BL < {BL_MIN:.2f} of Continuum, 1-Sigma > {SIG_MAX:.2f}, "
                    f"> {CLIP_SIGMA:.0f}-Sigma Positive Outliers, {EDGE} Rows at Each Order End", transform=axs[1].transAxes,
                    ha="right", va="bottom", fontsize=8, color="0.3")
        if arm == "b":
            axs[1].text(0.995, 0.115, NOTE_BLUE, transform=axs[1].transAxes, ha="right", va="bottom", fontsize=8, color="0.25")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(outdir, f"fig_full_spectrum_{name}.{ext}"), dpi=200)
        plt.close(fig)
        # data table
        with gzip.open(os.path.join(outdir, f"full_spectrum_{name}_data.csv.gz"), "wt", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["order_m", "wavelength_vac_A", "bl_sum", "bl_sum_var", "dl_sum", "sky_sum", "dlsky_sum", "dlsky_sum_var",
                         "bl_norm", "dl_norm", "sky_norm", "dlsky_norm_boxcar5", "ratio_norm_boxcar9_clean",
                         "ratio_clean_sigma", "mask_code", "shown_in_overview"])
            for j, (i, m, d) in enumerate(ords):
                for k in range(d["w"].size):
                    rr = d["raw"]; nn = d["norm"]
                    wr.writerow([m, f"{d['w'][k]:.4f}", f"{rr[LABELS[0]][k]:.6g}", f"{d['blv'][k]:.6g}", f"{rr[LABELS[1]][k]:.6g}",
                                 f"{rr[LABELS[2]][k]:.6g}", f"{rr[LABELS[3]][k]:.6g}", f"{d['cov'][k]:.6g}",
                                 *("" if not np.isfinite(nn[lab][k]) else f"{nn[lab][k]:.5f}" for lab in LABELS),
                                 "" if not np.isfinite(d["ratio"][k]) else f"{d['ratio'][k]:.5f}",
                                 "" if not np.isfinite(d["sigma"][k]) else f"{d['sigma'][k]:.5f}", int(d["code"][k]),
                                 int(cuts[j][0] <= d["w"][k] <= cuts[j][1])])
    combined_figure(store, outdir, cmap)
    print("wrote full-spectrum figures and tables")


if __name__ == "__main__":
    main(sys.argv[1])
