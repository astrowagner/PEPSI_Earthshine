#!/usr/bin/env python3
"""Paper figures of the Turnbull-method earthshine spectrum, drawn in the style of the version 0.5 figures.

Remakes six figures of the draft with the earthshine spectrum of
turnbull_earthshine.py, E = (DL - SKY) - (f - 1)(SKY - FAR) and
ES = (E / BL) P, in place of DL - SKY. Each figure keeps the size, layout,
fonts, line widths, legends and notes of the version 0.5 figure it replaces
(share_full_spectrum.py, share_o2_velocity_figs.py, paper_figures.py):
matplotlib's default style with the Inter font (use_v05_style), boxed axes,
centered titles and framed legends inside the axes, saved at 200 dpi. Only the
content differs: the target fibers F2 and F3 (turnbull_earthshine.FIBERS_ES;
the sky fibers F1 and F4 carry little or no earthshine) in place of F1-F4,
E in place of DL - SKY, ES in place of (DL - SKY)/BL, and an E panel in the
velocity figure.

1. fig_full_spectrum_blue_red (18 x 17 in, as
   share_full_spectrum.combined_figure): top to bottom, blue spectra, blue
   ES, red ES, red spectra, all orders, F2 and F3 summed on the
   wavelengths of fiber group 0. Spectra: BL (mean of 4 visits), DL (mean of
   5 frames), SKY (mean of 3 frames), each divided by its running
   95th-percentile continuum (801 rows), and E (mean of the 5 frames, 9-row
   boxcar) divided by its continuum (below); offsets 0, -1.1, -2.2, -3.3.
   ES panels: the frame-averaged E/BL (turnbull_es_<arm>.npz; P, a smooth
   factor, drops out in the normalization), 9-row boxcar, divided by its
   continuum, in gray, and its median in 1 A bins in black. The continuum of
   E and ES is the running 90th percentile of the 1 A bin medians over a
   window of ENV_ROWS rows, interpolated to the rows: E and ES are several
   times noisier relative to their level than DL - SKY, and a percentile
   envelope of the rows would sit high by about 1.3 times their noise (the
   90th percentile of a Gaussian). Rows are removed as in the release figure
   (plot_turnbull_es.removed_rows, judged on the f = 1 ratio so that every
   version loses the same rows), and so are rows where the continuum of E or
   ES is below CONT_MIN of its order median (the outer ends of the arm-end
   orders, where the subtraction leaves almost no signal). Each order is
   drawn between the BL envelope crossings with its neighbors. The ES axes
   span RATIO_YLIM, wider than the 0-1.5 of version 0.5, because ES is
   noisier than (DL - SKY)/BL, and for the same reason their notes and
   window labels sit on white boxes (tidy_bar_labels); the spectra axes
   reach 1.48 (1.42 in version 0.5) so that the window labels clear the
   frame.
2. fig_o2_aband_m80_clean (15 x 9.5 in, as share_o2_velocity_figs.o2_figure):
   red order m = 80 in the same form, between 7593 and 7705 A, with the R
   and P branch windows found from the BL spectrum
   (share_o2_velocity_figs.o2_windows).
3. fig_velocity_shift_blue and fig_velocity_shift_red (17 x 4.4 in, as
   share_o2_velocity_figs.velocity_figures): template-fit chi^2 curves
   against BL(t), 1 - Delta chi^2 / max summed over orders and fibers F2 and
   F3, one curve per frame: BL visits against visit 1, SKY, DL and DL - SKY
   (measure_velocities.py; work/velocity_fits.npz) and the earthshine E
   (turnbull_velocities.py). Dashed lines: fitted peak of each curve
   (share_o2_velocity_figs.parabola_peak), listed in the legend; dotted: the
   model v_DL - v_BL; legend title: the velocity of the curves stacked over
   all frames (vertex and error as in velocity_global.py).
4. fig_broadband_ratio (7.2 x 5.0 in, as paper_figures.fig_broadband_ratio):
   broad-band ratio per fiber image, f = 1 ((DL - SKY)/BL) above and E/BL
   with the f of each fiber image below: per DL frame, numerator and BL(t)
   smoothed with a 401-row NaN-aware boxcar (make_products.smooth) and
   divided, then averaged over the 5 frames and binned to 50 rows; bins at
   the order ends (150 rows) and where the smoothed BL is below a quarter of
   its order median (make_products.lowbl) are removed. The lower panels are
   scaled to the target fibers.
5. fig_earthshine_fraction (7.2 x 5.0 in, in the style of
   paper_figures.fig_earthshine_fraction): per DL frame and fiber image
   (turnbull_f.csv), the earthshine fraction f_E of DL - SKY (top; target
   fibers F2 and F3 filled, sky fibers F1 and F4 open; points beyond the
   axis drawn as triangles at its edge) and the scaling f of SKY - FAR of F2
   and F3 (bottom), against the UT of the DL mid-times; dashed: the
   all-frame values (adopted); dotted, red arm: the O2 A band lower bounds
   on f_E of F2 and F3 (R branch, reduced_local/diag_o2_floor.csv);
   dash-dotted: f = 1.10 of Turnbull et al. (2006).

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 paper_turnbull_figs.py TURNBULL_DIR OUTDIR

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder (environment variable ES_ROOT, read by es_common.py).
TURNBULL_DIR : str
    Folder with the outputs of turnbull_earthshine.py and
    turnbull_velocities.py.
OUTDIR : str
    Output folder for the figures and their data.

Returns
-------
None
    Writes OUTDIR/fig_full_spectrum_blue_red.pdf, fig_o2_aband_m80_clean.pdf,
    fig_velocity_shift_blue.pdf, fig_velocity_shift_red.pdf,
    fig_broadband_ratio.pdf and fig_earthshine_fraction.pdf, with
    fig_full_spectrum_blue_red_data.csv (plotted 1 A bin medians of ES) and
    fig_velocity_shift_peaks.csv (fitted peaks and stacks).

Notes
-----
The version 0.5 figures were drawn in a kernel whose matplotlib defaults
differed from matplotlib's own only in the font (Inter, DejaVu Sans
mathtext); use_v05_style sets these explicitly so that the figures look the
same when this script runs elsewhere (DejaVu Sans where Inter is not
installed).
"""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.ndimage import percentile_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402
import make_products as MP  # noqa: E402
from plot_turnbull_es import removed_rows, order_cuts, BL_MIN, SIG_MAX, EDGE as RM_EDGE  # noqa: E402
from share_o2_velocity_figs import cont_norm, nan_boxcar, parabola_peak, o2_windows, O2, CLIP_SIGMA, TITLES  # noqa: E402
from share_full_spectrum import bars, binned, NOTE_BLUE  # noqa: E402

V05_STYLE = {"font.family": ["Inter", "sans-serif", "DejaVu Sans"], "mathtext.fontset": "dejavusans"}
DPI = 200
CMAP = plt.get_cmap("viridis")
LABELS = ["BL (Mean of 4 Visits)", "DL (Mean of 5)", "SKY (Mean of 3)", "Earthshine E (Mean of 5)"]
E_SUFFIX = " (9-Row Boxcar)"     # added to the legend label of E, as " (5-Row Boxcar)" to DL - SKY in version 0.5
XLABEL = "Vacuum Wavelength, LBT Frame (Angstrom)"
ENV_ROWS = 1501            # continuum window, rows
BIN_A = 1.0                # Angstrom
CONT_MIN = 0.25            # rows with a continuum below this fraction of its order median are not drawn (as make_products.lowbl)
RATIO_YLIM = (-0.2, 2.0)   # ES axes of the full-spectrum figure
O2_RATIO_YLIM = (-0.4, 1.5)
NOTE_REMOVED = (f"Removed (NaN), Judged on (DL - SKY) / BL: BL < {BL_MIN:.2f} of Continuum, 1-Sigma > {SIG_MAX:.2f}, "
                f"> {CLIP_SIGMA:.0f}-Sigma Positive Outliers")
NOTE_REMOVED_FULL = (NOTE_REMOVED + f", {RM_EDGE} Rows at Each Order End; "
                     f"Also Where the E or ES Continuum Is < {CONT_MIN:.2f} of Its Order Median")


def use_v05_style():
    """Set matplotlib to the style of the version 0.5 figures.

    Restores matplotlib's defaults from its rc file and sets the Inter font
    (DejaVu Sans where Inter is not installed) with DejaVu Sans mathtext
    (V05_STYLE). Everything else is matplotlib's default: 10 pt text, boxed
    axes, centered titles, framed legends.

    Returns
    -------
    None
        Changes matplotlib.rcParams.
    """
    matplotlib.rc_file_defaults()
    plt.rcParams.update(V05_STYLE)


def bin_continuum(w, y, rows_per_A):
    """Return the continuum of a noisy spectrum from the running 90th percentile of its 1 A bin medians.

    Parameters
    ----------
    w, y : ndarray, shape (n,)
        Wavelengths (A) and values (NaN where removed) of n rows.
    rows_per_A : float
        Rows per Angstrom (sets the window: ENV_ROWS rows).

    Returns
    -------
    ndarray, shape (n,)
        Continuum at every row (linear interpolation between bins; NaN where
        no bins exist).
    """
    wb, yb = binned(w, y, BIN_A)
    if wb.size < 5:
        return np.full(w.shape, np.nan)
    k = max(3, int(round(ENV_ROWS / rows_per_A / BIN_A)))
    env = percentile_filter(yb, 90, size=k, mode="nearest")
    o = np.argsort(wb)
    return np.interp(w, wb[o], env[o], left=np.nan, right=np.nan)


def arm_data(arm, tdir, rows):
    """Return the per-order quantities drawn in the spectrum figures for one arm.

    Parameters
    ----------
    arm : str
        "r" or "b".
    tdir : str
        Folder with turnbull_es_<arm>.npz.
    rows : list of dict
        Frame log rows.

    Returns
    -------
    ords : list of tuple
        (order index, order number, dict) sorted by wavelength; the dict holds
        ``w`` (A), ``norm`` (label of LABELS -> normalized spectrum),
        ``ratio`` (9-row boxcar E/BL over its continuum, that is normalized
        ES) and ``removed`` (bool), each shape (n,), with n the number of
        rows of an order.
    cuts : list of tuple
        (lo, hi) drawn per order, A (plot_turnbull_es.order_cuts).
    """
    z = np.load(os.path.join(tdir, f"turnbull_es_{arm}.npz"))
    fb = np.asarray(z["f_fiber"], float)[None, :, None]
    gs = [int(g) for g in z["groups"]]
    wave = E.wavecal(arm)["wave"]
    V = {t: E.visits(rows, arm, t) for t in ("BL", "DL", "SKY")}
    BL = np.mean([x["flux"] for x in V["BL"]], axis=0)
    DL = np.mean([x["flux"] for x in V["DL"]], axis=0)
    SK = np.mean([x["flux"] for x in V["SKY"]], axis=0)
    frames, far = T.load_frames(rows, arm)
    ag = T.airglow_rows(far["flux"], far["var"])
    Em = np.mean([np.where(ag, np.nan, (fr["dl"] - fr["sky"]) - (fb - 1.0) * (fr["sky"] - far["flux"])) for fr in frames], axis=0)
    orders = [i for i in range(wave.shape[0]) if np.isfinite(z["bl_sum"][i]).sum() > 1000]
    orders.sort(key=lambda i: np.nanmedian(z["wave"][i]))
    cuts = order_cuts(z, orders)
    ords = []
    for i in orders:
        w = z["wave"][i]
        rpa = 2.0 / abs(w[4051] - w[4049])
        bad = removed_rows(z, i)
        norm = {}
        for lab, a in zip(LABELS[:3], (BL, DL, SK)):
            norm[lab] = cont_norm(T.onto(a, wave, i, gs))
        e_s, _ = nan_boxcar(np.where(bad, np.nan, T.onto(Em, wave, i, gs)), np.ones(w.size))
        ce = bin_continuum(w, e_s, rpa)
        norm[LABELS[3]] = e_s / np.where(ce > CONT_MIN * np.nanmedian(ce), ce, np.nan)
        r_s, _ = nan_boxcar(np.where(bad, np.nan, z["es_adopted"][i]), np.where(bad, np.nan, z["err_prop_adopted"][i] ** 2))
        r_s[bad] = np.nan
        cr = bin_continuum(w, r_s, rpa)
        ratio = r_s / np.where(cr > CONT_MIN * np.nanmedian(cr), cr, np.nan)
        edge = np.zeros(w.size, bool); edge[:T.EDGE] = True; edge[-T.EDGE:] = True
        for lab in LABELS:
            norm[lab] = np.where(edge, np.nan, norm[lab])
        ords.append((i, int(z["m"][i]), dict(w=w, norm=norm, ratio=np.where(edge, np.nan, ratio), removed=bad)))
    return ords, cuts


def draw_spectra(ax, ords, cuts, lw):
    """Draw the four normalized, offset spectra of the given orders, as share_full_spectrum.draw_spectra.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    ords, cuts : list
        arm_data() output, or a subset of it.
    lw : float
        Line width, points (0.35 for a whole arm, 0.6 for one order, as in
        version 0.5).

    Returns
    -------
    None
        Draws the curves, the y-axis label and a legend at the lower left.
    """
    for j, (i, m, d) in enumerate(ords):
        show = (d["w"] >= cuts[j][0]) & (d["w"] <= cuts[j][1])
        for k, lab in enumerate(LABELS):
            ax.plot(d["w"], np.where(show, d["norm"][lab], np.nan) - 1.1 * k, lw=lw, color=CMAP(k / 4), rasterized=True,
                    label=(lab + (E_SUFFIX if k == 3 else "")) if j == 0 else None)
    ax.set_ylim(-3.6, 1.42)
    ax.set_ylabel("Normalized Flux (Offset)")
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)


def draw_ratio(ax, ords, cuts, ylabel, ylim, removed_note, note=None, lw=(0.3, 1.0)):
    """Draw the normalized ES of the given orders with its 1 A median bins, as share_full_spectrum.draw_ratio.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    ords, cuts : list
        arm_data() output, or a subset of it.
    ylabel : str
        Axis label.
    ylim : tuple of float
        Axis limits.
    removed_note : str
        Note on the removed rows, drawn at the lower right.
    note : str or None, default None
        Extra note drawn above it (used for CD3).
    lw : tuple of float, default (0.3, 1.0)
        Line widths of the 9-row boxcar (gray) and of the bin medians (black),
        points.

    Returns
    -------
    list of tuple
        (order number, bin wavelengths in A, bin medians) of the 1 A bins
        drawn, one tuple per order.
    """
    out = []
    for j, (i, m, d) in enumerate(ords):
        show = (d["w"] >= cuts[j][0]) & (d["w"] <= cuts[j][1])
        rshow = np.where(show, d["ratio"], np.nan)
        ax.plot(d["w"], rshow, lw=lw[0], color="0.6", rasterized=True, label="9-Row Boxcar" if j == 0 else None)
        wb, yb = binned(d["w"], rshow, BIN_A)
        ax.plot(wb, yb, lw=lw[1], color="k", label=f"Median in {BIN_A:.0f} A Bins" if j == 0 else None)
        out.append((m, wb, yb))
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    box = dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.8)    # ES is noisier than (DL - SKY)/BL and reaches the notes
    ax.text(0.995, 0.04, removed_note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.3", bbox=box, zorder=6)
    if note:
        ax.text(0.995, 0.115, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.25", bbox=box, zorder=6)
    return out


def tidy_bar_labels(ax, lo, hi, box):
    """Keep the window labels of share_full_spectrum.bars off the axes frame and, if asked, legible over the data.

    bars() aligns a label that falls near a panel edge to the edge itself, so
    its text touches the frame; this moves such labels inward by 0.3% of the
    wavelength range.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes on which bars() drew.
    lo, hi : float
        Wavelength range of the axes, A.
    box : bool
        Put a white, 80% opaque box behind each label (for the ES panels,
        whose noise reaches the labels).

    Returns
    -------
    None
        Changes the label positions and boxes in place.
    """
    pad = 0.003 * (hi - lo)
    for t in ax.texts:
        if t.get_transform() is not ax.transData:      # the notes are placed in axes coordinates
            continue
        x, _ = t.get_position()
        if t.get_ha() == "left" and x <= lo + pad:
            t.set_x(lo + pad)
        elif t.get_ha() == "right" and x >= hi - pad:
            t.set_x(hi - pad)
        if box:
            t.set_bbox(dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8))
            t.set_zorder(6)


def fig_full(outdir, store):
    """Make fig_full_spectrum_blue_red and its data table; see the module docstring.

    Parameters
    ----------
    outdir : str
        Output folder of the data table.
    store : dict
        "r" and "b" -> arm_data() output.

    Returns
    -------
    matplotlib.figure.Figure
        The figure (saved by the caller). Writes
        OUTDIR/fig_full_spectrum_blue_red_data.csv (the 1 A bin medians of ES
        drawn in black).
    """
    use_v05_style()
    fig = plt.figure(figsize=(18, 17))
    gs = fig.add_gridspec(5, 1, height_ratios=[3, 1.5, 0.32, 1.5, 3], hspace=0.06)
    axb0 = fig.add_subplot(gs[0]); axb1 = fig.add_subplot(gs[1], sharex=axb0)
    axr1 = fig.add_subplot(gs[3]); axr0 = fig.add_subplot(gs[4], sharex=axr1)
    rows_csv = []
    ybar = RATIO_YLIM[0] + 0.887 * (RATIO_YLIM[1] - RATIO_YLIM[0])        # the bar height of version 0.5 (1.33 of 0-1.5)
    dybar = 0.035 / 1.5 * (RATIO_YLIM[1] - RATIO_YLIM[0])
    for arm, ax_s, ax_r in (("b", axb0, axb1), ("r", axr0, axr1)):
        ords, cuts = store[arm]
        lo = min(c[0] for c in cuts); hi = max(c[1] for c in cuts)
        draw_spectra(ax_s, ords, cuts, lw=0.35)
        for m, wb, yb in draw_ratio(ax_r, ords, cuts, "ES\n(Normalized)", RATIO_YLIM, NOTE_REMOVED_FULL,
                                    note=NOTE_BLUE if arm == "b" else None):
            rows_csv += [dict(arm=E.ARMS[arm], order_m=m, wavelength_vac_A=f"{x:.3f}", es_norm_median_1A=f"{y:.5f}") for x, y in zip(wb, yb)]
        for ax in (ax_s, ax_r):
            ax.set_xlim(lo, hi)
        ax_s.set_ylim(-3.6, 1.48)          # 1.42 in version 0.5, where the labels of the bars touched the top of the frame
        bars(ax_s, lo, hi, 1.17, 0.07, 10)
        bars(ax_r, lo, hi, ybar, dybar, 9)
        tidy_bar_labels(ax_s, lo, hi, box=False)
        tidy_bar_labels(ax_r, lo, hi, box=True)
        title = f"{E.ARMS[arm]} Arm ({'CD3' if arm == 'b' else 'CD6'}), All {len(ords)} Orders, Fibers F2 and F3 Summed (LBT Frame, Vacuum Wavelengths)"
        (axb0 if arm == "b" else axr1).set_title(title, fontsize=12)
    plt.setp(axb0.get_xticklabels(), visible=False)
    plt.setp(axr1.get_xticklabels(), visible=False)
    axb1.set_xlabel(XLABEL)
    axr0.set_xlabel(XLABEL)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.975, bottom=0.04)
    with open(os.path.join(outdir, "fig_full_spectrum_blue_red_data.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0])); w.writeheader(); w.writerows(rows_csv)
    return fig


def fig_o2(store):
    """Make fig_o2_aband_m80_clean (red order m = 80); see the module docstring.

    Parameters
    ----------
    store : dict
        "r" -> arm_data() output.

    Returns
    -------
    matplotlib.figure.Figure
        The figure (saved by the caller).
    """
    use_v05_style()
    ords, cuts = store["r"]
    j = [k for k, (i, m, d) in enumerate(ords) if m == 80][0]
    one = [ords[j]]
    d = ords[j][2]
    span = [(float(np.nanmin(d["w"])), float(np.nanmax(d["w"])))]
    win = o2_windows(d["w"], d["norm"][LABELS[0]])
    fig, axs = plt.subplots(2, 1, figsize=(15, 9.5), gridspec_kw=dict(height_ratios=[3, 1.5]), sharex=True)
    draw_spectra(axs[0], one, span, lw=0.6)
    draw_ratio(axs[1], one, span, "ES\n(9-Row Boxcar, Normalized)", O2_RATIO_YLIM, NOTE_REMOVED, lw=(0.5, 1.0))
    for ax, ybar, size in ((axs[0], 1.17, 10), (axs[1], 1.33, 9)):
        for key, lab in (("R", r"O$_2$ A Band: R Branch"), ("P", r"O$_2$ A Band: P Branch")):
            a, b = win[key]
            ax.hlines(ybar, a, b, color="0.15", lw=2.0)
            ax.vlines([a, b], ybar - 0.035 * (2 if ax is axs[0] else 1), ybar + 0.035 * (2 if ax is axs[0] else 1), color="0.15", lw=1.2)
            ax.text(0.5 * (a + b), ybar + (0.05 if ax is axs[0] else 0.03), lab, ha="center", va="bottom", fontsize=size)
    axs[0].set_xlim(*O2)
    axs[1].yaxis.set_major_locator(MultipleLocator(0.2))       # one-decimal ticks, as in version 0.5
    axs[0].set_title(r"O$_2$ A Band, Red Order m = 80, Fibers F2 and F3 Summed (LBT Frame, Vacuum Wavelengths)")
    axs[1].set_xlabel(XLABEL)
    fig.tight_layout()
    return fig


def fig_velocity(tdir, arm):
    """Make fig_velocity_shift_<arm>; see the module docstring.

    Parameters
    ----------
    tdir : str
        Folder with turnbull_velocity_fits.npz.
    arm : str
        "r" or "b".

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure (saved by the caller).
    peaks : list of dict
        Fitted peak of every curve, its model shift and the stack of its
        panel (m/s).
    """
    from velocity_global import vertex
    use_v05_style()
    A = E.ARMS[arm]
    z = np.load(f"{E.ROOT}/work/velocity_fits.npz")
    zt = np.load(os.path.join(tdir, "turnbull_velocity_fits.npz"))
    use = T.es_groups(arm)
    chi = {}
    for r in csv.DictReader(open(f"{E.ROOT}/reduced_local/velocity_per_order.csv")):
        if r["arm"] == A and int(r["group"]) in use and r["chi2r"] not in ("", "nan"):
            chi.setdefault(r["kind"], []).append(float(r["chi2r"]))
    chi["ES"] = [float(dict(zip(zt["chi2r_arms"], zt["chi2r_median"]))[A])]
    titles = dict(TITLES, ES="Earthshine E vs. BL(t)")
    kinds = ["BL visit vs BL visit 1", "SKY vs BL(t)", "DL vs BL(t)", "DL-SKY vs BL(t)", "ES"]
    fig, axs = plt.subplots(1, 5, figsize=(17, 4.4), sharex=True)
    peaks = []
    for ax, kind in zip(axs, kinds):
        if kind == "ES":
            idx = [j for j in range(len(zt["arm"])) if zt["arm"][j] == A]
            items = [(str(zt["frame"][j]), zt["curves"][j][use].sum(0), float(zt["expected"][j])) for j in idx]
            vgrid = zt["vgrid"]
        else:
            idx = [j for j in range(len(z["curve_kind"])) if z["curve_arm"][j] == A and z["curve_kind"][j] == kind]
            items = [(str(z["curve_data"][j]), z["curves"][j][use].sum(0), float(z["curve_expected"][j])) for j in idx]
            vgrid = z["vgrid"]
        stacked = kind != "BL visit vs BL visit 1"      # the BL visits have different expected shifts, so they are not stacked
        vs, es = vertex(vgrid, np.sum([c for _, c, _ in items], axis=0))
        es *= np.sqrt(max(np.median(chi[kind]), 1.0))
        for n, (data, c, exp_) in enumerate(items):
            d = c - np.nanmin(c)
            y = 1.0 - d / np.nanmax(d)
            col = CMAP(n / max(len(items) - 1, 1))
            vp = parabola_peak(vgrid, c)
            lab = data.split("+")[0][-7:]
            ax.plot(vgrid, y, color=col, lw=1.2, label=f"{lab}: {vp:+.0f} m/s" if np.isfinite(vp) else f"{lab}: No Peak")
            if np.isfinite(vp):
                ax.axvline(vp, color=col, ls="--", lw=0.9)
            peaks.append(dict(arm=A, panel=titles[kind], data=data, curve_peak_ms=f"{vp:.1f}",
                              model_ms="" if not np.isfinite(exp_) else f"{exp_:.1f}",
                              stack_ms=f"{vs:.1f}" if stacked else "", stack_err_ms=f"{es:.1f}" if stacked else ""))
        if kind in ("DL-SKY vs BL(t)", "ES"):
            ax.axvline(np.nanmean([x[2] for x in items]), color="0.35", ls=":", lw=1.2)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_title(titles[kind], fontsize=10)
        ax.set_xlabel("Velocity Relative to BL Template (m/s)")
        ax.legend(fontsize=7, loc="lower center", title=f"Stack: {vs:+.0f} ± {es:.0f} m/s" if stacked else None, title_fontsize=7)
        ax.set_ylim(-0.02, 1.05)
    axs[0].set_ylabel(r"1 - $\Delta\chi^2$ / Max (Fibers F2 and F3, All Orders)")
    fig.suptitle(f"{A} Arm: Solar-Line Template Fits Against the Bright Limb (Dashed Lines = Fitted Peaks, Dotted Lines = Model)")
    fig.tight_layout()
    return fig, peaks


def fig_broadband(tdir):
    """Make fig_broadband_ratio (f = 1 above, E/BL with the adopted f below, per fiber image); see the module docstring.

    Parameters
    ----------
    tdir : str
        Folder with turnbull_es_<arm>.npz (for the adopted f).

    Returns
    -------
    matplotlib.figure.Figure
        The figure (saved by the caller).
    """
    use_v05_style()
    rows = E.frame_log()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex="col")
    for col, arm in enumerate(("b", "r")):
        fvec = np.asarray(np.load(os.path.join(tdir, f"turnbull_es_{arm}.npz"))["f_fiber"], float)
        wave = E.wavecal(arm)["wave"]
        frames, far = T.load_frames(rows, arm)
        ag = T.airglow_rows(far["flux"], far["var"])
        nb = E.NROW // MP.BIN
        sl = slice(0, nb * MP.BIN)
        Wb = np.nanmean(wave[..., sl].reshape(wave.shape[:-1] + (nb, MP.BIN)), axis=-1)
        blm = np.mean([fr["bl"] for fr in frames], axis=0)
        low = MP.lowbl(blm, MP.BIN)
        for row, (fv, title, ylab) in enumerate(((np.ones(4), "Uncorrected (f = 1)", r"(DL - SKY) / BL ($\times 10^{-4}$)"),
                                                 (fvec, "Scattered Moonlight Removed", r"E / BL ($\times 10^{-4}$)"))):
            R = []
            for fr in frames:
                num = np.where(ag, np.nan, (fr["dl"] - fr["sky"]) - (fv[None, :, None] - 1.0) * (fr["sky"] - far["flux"]))
                R.append(MP.smooth(num) / MP.smooth(fr["bl"]))
            Rm = np.nanmean(R, axis=0)
            Rb = np.nanmean(Rm[..., sl].reshape(Rm.shape[:-1] + (nb, MP.BIN)), axis=-1)
            Rb[..., :MP.EDGE // MP.BIN + 1] = np.nan; Rb[..., -(MP.EDGE // MP.BIN + 1):] = np.nan
            Rb[low] = np.nan
            ax = axs[row, col]
            for k in range(4):
                g = E.FIBER_INDEX[arm][k]
                for o in range(Rb.shape[0]):
                    ax.plot(Wb[o, g], Rb[o, g] * 1e4, ".", ms=1.2, color=CMAP(k / 3.5), label=f"F{k + 1}" if o == 0 else None)
            for a, b in E.TELLURIC[arm]:
                ax.axvspan(a, b, color="0.85", zorder=0)
            if row == 0:
                ax.set_ylim(0, np.nanpercentile(Rb * 1e4, 98) * 1.3)
            else:      # E/BL is several times lower; scale to the target fibers, clipping the order-end spikes
                lev = np.nanpercentile(Rb[[E.FIBER_INDEX[arm][1], E.FIBER_INDEX[arm][2]]] * 1e4, 90)
                ax.set_ylim(-0.3 * lev, 1.6 * lev)
                ax.axhline(0, color="k", lw=0.5)
            ax.set_title(f"{E.ARMS[arm]} Arm, {title}", fontsize=9)
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 0 and col == 1:
                ax.legend(fontsize=7, markerscale=5, ncol=2)
        axs[1, col].set_xlabel("Vacuum Wavelength (Angstrom)")
    fig.tight_layout()
    return fig


def ut_hours(s):
    """Return the UT hour of an ISO time string.

    Parameters
    ----------
    s : str
        ISO time, e.g. 2026-11-30T10:37:00.

    Returns
    -------
    float
        Hours since 0 UT.
    """
    return int(s[11:13]) + int(s[14:16]) / 60 + float(s[17:19]) / 3600


def fig_fe(tdir):
    """Make fig_earthshine_fraction (f_E and f per DL frame and fiber image); see the module docstring.

    Parameters
    ----------
    tdir : str
        Folder with turnbull_f.csv.

    Returns
    -------
    matplotlib.figure.Figure
        The figure (saved by the caller).
    """
    from matplotlib.lines import Line2D
    use_v05_style()
    log = {r["name"]: r for r in E.frame_log()}
    ft = list(csv.DictReader(open(os.path.join(tdir, "turnbull_f.csv"))))
    o2 = list(csv.DictReader(open(f"{E.ROOT}/reduced_local/diag_o2_floor.csv")))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
    off = {"F1": -0.024, "F2": -0.008, "F3": 0.008, "F4": 0.024}      # h, to separate the fibers at each DL time
    lo, hi = -0.6, 1.05                                                  # f_E axis
    for col, arm in enumerate(("b", "r")):
        A = E.ARMS[arm]
        a0, a1 = axs[0, col], axs[1, col]
        for k, fib in enumerate(("F1", "F2", "F3", "F4")):
            ck = CMAP(k / 3.5)
            tgt = fib in T.FIBERS_ES
            per = [r for r in ft if r["arm"] == A and r["fiber"] == fib and r["what"].startswith("per DL frame")]
            t = np.array([ut_hours(log[r["dl_frame"]]["mid_ut"]) for r in per]) + off[fib]
            fe = np.array([float(r["f_E"]) for r in per]); fee = np.array([float(r["f_E_err"]) for r in per])
            inside = (fe >= lo) & (fe <= hi)
            a0.errorbar(t[inside], fe[inside], yerr=fee[inside], fmt="o", ms=4, color=ck, mfc=ck if tgt else "white", capsize=2, zorder=3)
            for tt, v in zip(t[~inside], fe[~inside]):
                a0.plot(tt, hi - 0.04 if v > hi else lo + 0.04, "^" if v > hi else "v", ms=5, mfc="white", mec=ck, zorder=3)
            if tgt:
                allr = [r for r in ft if r["arm"] == A and r["fiber"] == fib and r["what"] == "all frames"][0]
                a0.axhline(float(allr["f_E"]), color=ck, ls="--", lw=1.0, zorder=2)
                f = np.array([float(r["f"]) for r in per]); fer = np.array([float(r["f_err"]) for r in per])
                a1.errorbar(t, f, yerr=fer, fmt="o", ms=4, color=ck, capsize=2, zorder=3)
                a1.axhline(float(allr["f"]), color=ck, ls="--", lw=1.0, zorder=2)
        if arm == "r":
            for r in o2:
                if r["window"].startswith("R branch") and r["fiber"] in T.FIBERS_ES:
                    a0.axhline(float(r["f_E_lower_bound"]), color="0.4", ls=":", lw=0.9, zorder=2)
        a1.axhline(T.F_TURNBULL, color="0.5", ls="-.", lw=1.0, zorder=1)
        a0.axhline(0.0, color="k", lw=0.5, zorder=1)
        a0.set_ylim(lo, hi)
        a1.set_ylim(1.0, 1.15)
        a1.yaxis.set_major_locator(MultipleLocator(0.05))
        a0.set_title(f"{A} Arm, Earthshine Fraction per DL Frame", fontsize=9)
        a1.set_title(f"{A} Arm, Scaling $f$ of SKY - FAR", fontsize=9)
        a1.set_xlabel("UT (Hours)")
    axs[0, 0].set_ylabel("Earthshine Fraction $f_E$\nof DL - SKY")
    axs[1, 0].set_ylabel("Scaling $f$ of SKY - FAR")
    fib_h = [Line2D([], [], ls="", marker="o", ms=4, color=CMAP(k / 3.5), mfc=CMAP(k / 3.5) if f in T.FIBERS_ES else "white",
                    label=f"{f} ({'Target' if f in T.FIBERS_ES else 'Sky'})") for k, f in enumerate(("F1", "F2", "F3", "F4"))]
    axs[0, 0].legend(handles=fib_h, fontsize=7, loc="upper left", ncol=2)
    line_h = [Line2D([], [], ls="--", color="0.3", lw=1.0, label="All Frames (Adopted)"),
              Line2D([], [], ls=":", color="0.4", lw=0.9, label="O$_2$ A Band Lower Bound (Red Arm)"),
              Line2D([], [], ls="-.", color="0.5", lw=1.0, label="$f$ = 1.10 (Turnbull et al. 2006)")]
    axs[1, 0].legend(handles=line_h, fontsize=7, loc="lower left")
    fig.tight_layout()
    return fig


def main(tdir, outdir):
    """Make the six figures and their data tables; see the module docstring.

    Parameters
    ----------
    tdir, outdir : str
        Input folder (Turnbull outputs) and output folder.

    Returns
    -------
    None
        Writes the files listed in the module docstring.
    """
    os.makedirs(outdir, exist_ok=True)
    rows = E.frame_log()
    store = {arm: arm_data(arm, tdir, rows) for arm in ("b", "r")}
    # Methods: fig_full_spectrum_blue_red.pdf, fig_o2_aband_m80_clean.pdf
    # 1. Earthshine E = (DL - SKY) - (f - 1)(SKY - FAR) per DL frame (Turnbull et al. 2006; f per fiber image from the solar-line f_E), FAR airglow rows removed.
    # 2. E/BL averaged over the 5 DL frames; target fibers F2 and F3 summed on one wavelength grid; rows removed as in the release figure.
    # 3. BL, DL, SKY over their running 95th-percentile continua; E and E/BL (9-row boxcar) over the 90th percentile of their 1 A bins.
    # 4. Rows where the E or E/BL continuum is below a quarter of its order median are not drawn (outer ends of the arm-end orders).
    fig = fig_full(outdir, store); fig.savefig(os.path.join(outdir, "fig_full_spectrum_blue_red.pdf"), dpi=DPI); plt.close(fig)
    fig = fig_o2(store); fig.savefig(os.path.join(outdir, "fig_o2_aband_m80_clean.pdf"), dpi=DPI); plt.close(fig)
    # Methods: fig_velocity_shift_blue.pdf, fig_velocity_shift_red.pdf
    # 1. Template fits of each frame against BL(t) per order and fiber; chi^2 curves summed over orders and the target fibers F2 and F3.
    # 2. Earthshine panel: the Turnbull E of each DL frame (turnbull_velocities.py); other panels from measure_velocities.py.
    # 3. Dashed: parabola peak of each curve; dotted: model v_DL - v_BL; legend title: stack over all frames (velocity_global.py).
    peaks = []
    for arm in ("b", "r"):
        fig, pk = fig_velocity(tdir, arm); peaks += pk
        fig.savefig(os.path.join(outdir, f"fig_velocity_shift_{E.ARMS[arm].lower()}.pdf"), dpi=DPI); plt.close(fig)
    with open(os.path.join(outdir, "fig_velocity_shift_peaks.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(peaks[0])); w.writeheader(); w.writerows(peaks)
    # Methods: fig_broadband_ratio.pdf
    # 1. Per DL frame and fiber, numerator (f = 1 or the adopted f) and BL(t) smoothed over 401 rows and divided.
    # 2. Mean over the 5 frames, 50-row bins; order ends and low-BL bins removed.
    fig = fig_broadband(tdir); fig.savefig(os.path.join(outdir, "fig_broadband_ratio.pdf"), dpi=DPI); plt.close(fig)
    # Methods: fig_earthshine_fraction.pdf
    # 1. f_E per DL frame and fiber image: [v(DL - SKY) - v(SKY)] / model from the template-fit chi^2 curves (turnbull_earthshine.fiber_fe).
    # 2. f per DL frame: 1 + (1 - f_E) B(DL - SKY) / B(SKY - FAR), with B the mean over rows 2000-6000 summed over orders; dashed: all frames.
    # 3. O2 A band bounds on f_E from the band depth of (DL - SKY)/BL (diag_o2_floor.py, R branch).
    fig = fig_fe(tdir); fig.savefig(os.path.join(outdir, "fig_earthshine_fraction.pdf"), dpi=DPI); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
