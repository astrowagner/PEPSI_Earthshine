#!/usr/bin/env python3
"""Paper figures of the Turnbull-method earthshine spectrum: full spectrum, O2 A band, velocity shifts, broad-band ratio.

Remakes four figures of the draft with the earthshine spectrum of
turnbull_earthshine.py, E = (DL - SKY) - (f - 1)(SKY - FAR) and ES = E/BL,
in place of DL - SKY, at the page width of the journal (7.2 in):

1. fig_full_spectrum_blue_red: top to bottom, blue spectra, blue ratio, red
   ratio, red spectra (the red pair swapped so that the ratio panels are
   adjacent), all 15 orders, the target fibers F2 and F3 summed on the
   wavelengths of fiber group 0 (turnbull_earthshine.FIBERS_ES; the sky
   fibers F1 and F4 carry little or no earthshine). Spectra: BL (mean of 4 visits), DL (mean of 5 frames), SKY
   (mean of 3 frames), each divided by its running 95th-percentile continuum
   (801 rows), and E (mean of the 5 frames, 9-row boxcar) divided by its
   continuum (below); offsets 0, -1.1, -2.2, -3.3. Ratio: the frame-averaged
   ES/BL (turnbull_es_<arm>.npz), 9-row boxcar, divided by its continuum,
   in gray, and its median in 1 A bins in black. The continuum of E and
   ES is the running 90th percentile of the 1 A bin medians over a window of
   1501 rows (as many bins as 1501 rows span), interpolated to the rows:
   E and ES are several times noisier relative to their level than
   DL - SKY, and a percentile envelope of the rows would sit high by about
   1.3 times their noise (the 90th percentile of a Gaussian). Rows are removed as in the release figure
   (plot_turnbull_es.removed_rows: from the f = 1 ratio, so the same rows in
   every version), and so are rows where the continuum of E or ES is below
   a quarter of its order median (CONT_MIN; the outer ends of the two
   arm-end orders, where the subtraction leaves almost no signal and the
   normalization would diverge); each order is drawn between the BL
   envelope crossings with its neighbors.
2. fig_o2_aband_m80_clean: red order m = 80 in the same form.
3. fig_velocity_shift_blue and fig_velocity_shift_red: template-fit
   chi^2 curves against BL(t), 1 - Delta chi^2 / max summed over orders and
   fibers F2 and F3, one curve per frame: BL visits against visit 1, SKY, DL and
   DL - SKY (measure_velocities.py; work/velocity_fits.npz) and the earthshine
   E (turnbull_velocities.py). Dashed lines: fitted peak of each curve
   (share_o2_velocity_figs.parabola_peak); dotted: the model v_DL - v_BL;
   text: the velocity of the curves stacked over all frames (vertex and
   error as in velocity_global.py, for fibers F2 and F3).
4. fig_broadband_ratio: broad-band ratio per fiber image, f = 1
   ((DL - SKY)/BL) above and ES with the f of each fiber image below: per DL frame, numerator and BL(t)
   smoothed with a 401-row NaN-aware boxcar (make_products.smooth) and
   divided, then averaged over the 5 frames and binned to 50 rows; bins at
   the order ends (150 rows) and where the smoothed BL is below a quarter of
   its order median (make_products.lowbl) are removed.
5. fig_earthshine_fraction: per DL frame and fiber image (turnbull_f.csv),
   the earthshine fraction f_E of DL - SKY (top; target fibers F2 and F3
   filled, sky fibers F1 and F4 open; points beyond the axis drawn as
   triangles at its edge) and the scaling f of SKY - FAR of F2 and F3
   (bottom), against the UT of the DL mid-times; dashed: the all-frame
   values (adopted); dotted, red arm: the O2 A band lower bounds on f_E of
   F2 and F3 (R branch, reduced_local/diag_o2_floor.csv); dash-dotted: f =
   1.10 of Turnbull et al. (2006).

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
    fig_full_spectrum_blue_red_data.csv (plotted ratio values) and
    fig_velocity_shift_peaks.csv (fitted peaks).
"""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import percentile_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402
import make_products as MP  # noqa: E402
from plot_turnbull_es import removed_rows, order_cuts  # noqa: E402
from share_o2_velocity_figs import cont_norm, nan_boxcar, parabola_peak  # noqa: E402
from share_full_spectrum import bars, binned  # noqa: E402

STYLE = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
         "ytick.labelsize": 7, "axes.titlelocation": "left", "axes.titleweight": "normal", "legend.frameon": False,
         "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42}
CMAP = plt.get_cmap("viridis")
LABELS = ["BL (Mean of 4 Visits)", "DL (Mean of 5)", "SKY (Mean of 3)", "Earthshine E (Mean of 5, 9-Row Boxcar)"]
ENV_ROWS = 1501            # continuum window, rows
BIN_A = 1.0                # Angstrom
CONT_MIN = 0.25            # rows with a continuum below this fraction of its order median are not drawn (as make_products.lowbl)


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
        ``w`` (A), ``norm`` (label -> normalized spectrum), ``ratio`` (9-row
        boxcar ES/BL over its continuum) and ``removed`` (bool), each shape
        (n,).
    cuts : list of tuple
        (lo, hi) drawn per order (plot_turnbull_es.order_cuts).
    """
    z = np.load(os.path.join(tdir, f"turnbull_es_{arm}.npz"))
    fb = np.asarray(z["f_fiber"], float)[None, :, None]
    gs = [int(g) for g in z["groups"]]
    wc = E.wavecal(arm)
    wave = wc["wave"]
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


def draw_spectra(ax, ords, cuts):
    """Draw the four normalized, offset spectra of all orders.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    ords, cuts : list
        arm_data() output.
    """
    for j, (i, m, d) in enumerate(ords):
        show = (d["w"] >= cuts[j][0]) & (d["w"] <= cuts[j][1])
        for k, lab in enumerate(LABELS):
            ax.plot(d["w"], np.where(show, d["norm"][lab], np.nan) - 1.1 * k, lw=0.3, color=CMAP(k / 4), rasterized=True,
                    label=lab if j == 0 else None)
    ax.set_ylim(-3.75, 1.62)
    ax.set_ylabel("Normalized Flux (Offset)")


def draw_ratio(ax, ords, cuts, ylabel):
    """Draw the normalized ES/BL of all orders with its 1 A median bins.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    ords, cuts : list
        arm_data() output.
    ylabel : str
        Axis label.

    Returns
    -------
    list of tuple
        (order, wavelengths, medians) of the 1 A bins drawn.
    """
    out = []
    for j, (i, m, d) in enumerate(ords):
        show = (d["w"] >= cuts[j][0]) & (d["w"] <= cuts[j][1])
        rshow = np.where(show, d["ratio"], np.nan)
        ax.plot(d["w"], rshow, lw=0.25, color="0.65", rasterized=True, label="9-Row Boxcar" if j == 0 else None)
        wb, yb = binned(d["w"], rshow, BIN_A)
        ax.plot(wb, yb, lw=0.8, color="k", label="Median in 1 $\\AA$ Bins" if j == 0 else None)
        out.append((m, wb, yb))
    ax.set_ylim(-0.2, 2.0)
    ax.set_ylabel(ylabel)
    return out


def fig_full(tdir, outdir, store):
    """Make fig_full_spectrum_blue_red; see the module docstring.

    Parameters
    ----------
    tdir, outdir : str
        Input and output folders.
    store : dict
        "r" and "b" -> arm_data() output.

    Returns
    -------
    matplotlib.figure.Figure
        The figure (saved by the caller).
    """
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(5, 1, height_ratios=[3, 1.6, 0.8, 1.6, 3], hspace=0.08)
    axb0 = fig.add_subplot(gs[0]); axb1 = fig.add_subplot(gs[1], sharex=axb0)
    axr1 = fig.add_subplot(gs[3]); axr0 = fig.add_subplot(gs[4], sharex=axr1)
    rows_csv = []
    for arm, ax_s, ax_r in (("b", axb0, axb1), ("r", axr0, axr1)):
        ords, cuts = store[arm]
        lo = min(c[0] for c in cuts); hi = max(c[1] for c in cuts)
        draw_spectra(ax_s, ords, cuts)
        for m, wb, yb in draw_ratio(ax_r, ords, cuts, "ES / BL\n(Normalized)"):
            rows_csv += [dict(arm=E.ARMS[arm], order_m=m, wavelength_vac_A=f"{x:.3f}", es_bl_norm_median_1A=f"{y:.5f}") for x, y in zip(wb, yb)]
        for ax in (ax_s, ax_r):
            ax.set_xlim(lo, hi)
        bars(ax_s, lo, hi, 1.33, 0.07, 7)
        bars(ax_r, lo, hi, 1.78, 0.05, 7)
        for ax in (ax_s, ax_r):            # keep the band labels legible over noise spikes
            for t in ax.texts:
                t.set_bbox(dict(fc="white", ec="none", alpha=0.85, pad=0.6)); t.set_zorder(6)
    h0, l0 = axb0.get_legend_handles_labels(); h1, l1 = axb1.get_legend_handles_labels()
    axb0.legend(h0 + h1, l0 + l1, loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=3, fontsize=7, handlelength=1.5, columnspacing=1.2)
    plt.setp(axb0.get_xticklabels(), visible=False)
    plt.setp(axr1.get_xticklabels(), visible=False)
    axb1.set_xlabel(r"Wavelength ($\AA$, Vacuum, LBT Frame)")
    axr0.set_xlabel(r"Wavelength ($\AA$, Vacuum, LBT Frame)")
    axb0.set_title("Blue Arm (CD3), Fibers F2 + F3: Earthshine After Removing the Residual Scattered Moonlight")
    axr1.set_title("Red Arm (CD6), Fibers F2 + F3: Earthshine After Removing the Residual Scattered Moonlight")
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
    plt.rcParams.update(STYLE)
    ords, cuts = store["r"]
    j = [k for k, (i, m, d) in enumerate(ords) if m == 80][0]
    one = [ords[j]]
    w = ords[j][2]["w"]
    lo, hi = np.nanmin(w[T.EDGE:-T.EDGE]), np.nanmax(w[T.EDGE:-T.EDGE])
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.6], hspace=0.08))
    draw_spectra(a0, one, [(lo, hi)])
    draw_ratio(a1, one, [(lo, hi)], "ES / BL\n(Normalized)")
    for ax in (a0, a1):
        ax.set_xlim(lo, hi)
    for (a, b), lab in (((7593.0, 7627.0), "R Branch"), ((7627.0, 7700.0), "P Branch")):
        a0.hlines(1.36, a, b, color="0.15", lw=1.6); a0.text(0.5 * (a + b), 1.40, lab, ha="center", va="bottom", fontsize=7)
    h0, l0 = a0.get_legend_handles_labels(); h1, l1 = a1.get_legend_handles_labels()
    a0.legend(h0 + h1, l0 + l1, loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=3, fontsize=7, handlelength=1.5, columnspacing=1.2)
    a0.set_title(r"O$_2$ A Band, Red Order $m$ = 80, Fibers F2 + F3: Earthshine After Removing the Scattered Moonlight")
    a1.set_xlabel(r"Wavelength ($\AA$, Vacuum, LBT Frame)")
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
        Fitted peak of every curve and the stack of each panel.
    """
    from velocity_global import vertex
    plt.rcParams.update(STYLE)
    A = E.ARMS[arm]
    z = np.load(f"{E.ROOT}/work/velocity_fits.npz")
    zt = np.load(os.path.join(tdir, "turnbull_velocity_fits.npz"))
    use = T.es_groups(arm)
    chi = {}
    for r in csv.DictReader(open(f"{E.ROOT}/reduced_local/velocity_per_order.csv")):
        if r["arm"] == A and int(r["group"]) in use and r["chi2r"] not in ("", "nan"):
            chi.setdefault(r["kind"], []).append(float(r["chi2r"]))
    chi["ES"] = [float(dict(zip(zt["chi2r_arms"], zt["chi2r_median"]))[A])]
    panels = [("BL visit vs BL visit 1", "BL Visits vs. Visit 1"), ("SKY vs BL(t)", "SKY vs. BL(t)"), ("DL vs BL(t)", "DL vs. BL(t)"),
              ("DL-SKY vs BL(t)", "DL $-$ SKY vs. BL(t)"), ("ES", "Earthshine E vs. BL(t)")]
    fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.05), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08))
    peaks = []
    for ax, (kind, title) in zip(axs, panels):
        if kind == "ES":
            idx = [j for j in range(len(zt["arm"])) if zt["arm"][j] == A]
            items = [(str(zt["frame"][j]), zt["curves"][j][use].sum(0), float(zt["expected"][j])) for j in idx]
            vgrid = zt["vgrid"]
        else:
            idx = [j for j in range(len(z["curve_kind"])) if z["curve_arm"][j] == A and z["curve_kind"][j] == kind]
            items = [(str(z["curve_data"][j]), z["curves"][j][use].sum(0), float(z["curve_expected"][j])) for j in idx]
            vgrid = z["vgrid"]
        vs, es = vertex(vgrid, np.sum([c for _, c, _ in items], axis=0))
        es *= np.sqrt(max(np.median(chi[kind]), 1.0))
        for n, (data, c, exp_) in enumerate(items):
            d = c - np.nanmin(c)
            y = 1.0 - d / np.nanmax(d)
            col = CMAP(n / max(len(items) - 1, 1))
            vp = parabola_peak(vgrid, c)
            ax.plot(vgrid, y, color=col, lw=0.9)
            ax.axvline(vp, color=col, ls="--", lw=0.6)
            peaks.append(dict(arm=A, panel=title.replace("$-$", "-"), data=data, curve_peak_ms=f"{vp:.1f}",
                              model_ms="" if not np.isfinite(exp_) else f"{exp_:.1f}",
                              stack_ms="" if kind == "BL visit vs BL visit 1" else f"{vs:.1f}",
                              stack_err_ms="" if kind == "BL visit vs BL visit 1" else f"{es:.1f}"))
        if kind in ("DL-SKY vs BL(t)", "ES"):
            ax.axvline(np.nanmean([x[2] for x in items]), color="0.35", ls=":", lw=1.0)
        ax.axvline(0, color="k", lw=0.4)
        if kind != "BL visit vs BL visit 1":      # the BL visits have different expected shifts, so they are not stacked
            ax.text(0.04, 0.06, f"Stack: {vs:+.0f} $\\pm$ {es:.0f}\nm s$^{{-1}}$", transform=ax.transAxes, fontsize=7, ha="left", va="bottom",
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0), zorder=5)
        ax.set_title(title, fontsize=8)
        ax.set_xlim(-1500, 2500)
        ax.set_xticks([-1000, 0, 1000, 2000])
    axs[0].set_ylim(-0.02, 1.08)
    axs[0].set_ylabel(r"1 $-$ $\Delta\chi^2$ / Max")
    fig.supxlabel("Velocity Relative to the BL Template (m s$^{-1}$)", fontsize=9, y=-0.06)
    fig.suptitle(f"{A} Arm: Solar-Line Template Fits Against the Bright Limb (Fibers F2 + F3, All Orders)", fontsize=9, x=0.125,
                 ha="left", y=1.06)
    return fig, peaks


def fig_broadband(tdir):
    """Make fig_broadband_ratio (f = 1 above, the Turnbull ES below, per fiber image); see the module docstring.

    Parameters
    ----------
    tdir : str
        Folder with turnbull_es_<arm>.npz (for the adopted f).

    Returns
    -------
    matplotlib.figure.Figure
        The figure (saved by the caller).
    """
    plt.rcParams.update(STYLE)
    rows = E.frame_log()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col", gridspec_kw=dict(hspace=0.3, wspace=0.18))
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
        for row, (fv, lab) in enumerate(((np.ones(4), "f = 1: (DL $-$ SKY) / BL"), (fvec, "Earthshine E / BL, f per Fiber Image"))):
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
                    ax.plot(Wb[o, g], Rb[o, g] * 1e4, ".", ms=1.0, color=CMAP(k / 3.5), label=f"F{k + 1}" if o == 0 else None)
            for a, b in E.TELLURIC[arm]:
                ax.axvspan(a, b, color="0.9", lw=0, zorder=0)
            if row == 0:
                ax.set_ylim(0, np.nanpercentile(Rb * 1e4, 98) * 1.3)
            else:      # E/BL is several times lower; scale to the target fibers, clipping the order-end spikes
                lev = np.nanpercentile(Rb[[E.FIBER_INDEX[arm][1], E.FIBER_INDEX[arm][2]]] * 1e4, 90)
                ax.set_ylim(-0.3 * lev, 1.6 * lev)
                ax.axhline(0, color="k", lw=0.4)
            ax.set_title(f"{E.ARMS[arm]}: {lab}")
            if col == 0:
                ax.set_ylabel(r"Ratio to BL ($10^{-4}$)")
        axs[1, col].set_xlabel(r"Wavelength ($\AA$, Vacuum, LBT Frame)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=7, markerscale=5, handletextpad=0.2, columnspacing=1.0)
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
    plt.rcParams.update(STYLE)
    log = {r["name"]: r for r in E.frame_log()}
    ft = list(csv.DictReader(open(os.path.join(tdir, "turnbull_f.csv"))))
    o2 = list(csv.DictReader(open(f"{E.ROOT}/reduced_local/diag_o2_floor.csv")))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True, gridspec_kw=dict(hspace=0.12, wspace=0.25))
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
            a0.errorbar(t[inside], fe[inside], yerr=fee[inside], fmt="o", ms=4.0 if tgt else 3.5, mfc=ck if tgt else "white", mec=ck,
                        ecolor=ck, elinewidth=0.8, capsize=0, zorder=3)
            for tt, v in zip(t[~inside], fe[~inside]):
                a0.plot(tt, hi - 0.04 if v > hi else lo + 0.04, "^" if v > hi else "v", ms=4.5, mfc="white", mec=ck, zorder=3)
            if tgt:
                allr = [r for r in ft if r["arm"] == A and r["fiber"] == fib and r["what"] == "all frames"][0]
                a0.axhline(float(allr["f_E"]), color=ck, ls="--", lw=0.8, zorder=2)
                f = np.array([float(r["f"]) for r in per]); fer = np.array([float(r["f_err"]) for r in per])
                a1.errorbar(t, f, yerr=fer, fmt="o", ms=4.0, color=ck, elinewidth=0.8, capsize=0, zorder=3)
                a1.axhline(float(allr["f"]), color=ck, ls="--", lw=0.8, zorder=2)
        if arm == "r":
            for r in o2:
                if r["window"].startswith("R branch") and r["fiber"] in T.FIBERS_ES:
                    a0.axhline(float(r["f_E_lower_bound"]), color=CMAP((int(r["fiber"][1]) - 1) / 3.5), ls=":", lw=1.1, zorder=2)
        a1.axhline(T.F_TURNBULL, color="0.5", ls="-.", lw=0.9, zorder=1)
        a0.axhline(0.0, color="k", lw=0.4, zorder=1)
        a0.set_ylim(lo, hi)
        a0.set_title(f"{A} Arm ({'CD3' if arm == 'b' else 'CD6'})")
        a1.set_xlabel("UT (Hours)")
    axs[0, 0].set_ylabel("Earthshine Fraction $f_E$\nof DL $-$ SKY")
    axs[1, 0].set_ylabel("Scaling $f$\nof SKY $-$ FAR")
    handles = [Line2D([], [], ls="", marker="o", ms=4, mfc=CMAP(k / 3.5) if f in T.FIBERS_ES else "white", mec=CMAP(k / 3.5),
                      label=f"{f} ({'Target' if f in T.FIBERS_ES else 'Sky'})") for k, f in enumerate(("F1", "F2", "F3", "F4"))]
    handles += [Line2D([], [], ls="--", color="0.3", lw=0.8, label="All Frames (Adopted)"),
                Line2D([], [], ls=":", color="0.3", lw=1.1, label="O$_2$ A-Band Lower Bound"),
                Line2D([], [], ls="-.", color="0.5", lw=0.9, label="$f$ = 1.10 (Turnbull et al. 2006)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=4, fontsize=7, handletextpad=0.3, columnspacing=1.0)
    return fig


def main(tdir, outdir):
    """Make the five figures; see the module docstring.

    Parameters
    ----------
    tdir, outdir : str
        Input folder (Turnbull outputs) and output folder.
    """
    os.makedirs(outdir, exist_ok=True)
    rows = E.frame_log()
    store = {arm: arm_data(arm, tdir, rows) for arm in ("b", "r")}
    # Methods: fig_full_spectrum_blue_red.pdf, fig_o2_aband_m80_clean.pdf
    # 1. Earthshine E = (DL - SKY) - (f - 1)(SKY - FAR) per DL frame (Turnbull et al. 2006; f per fiber image from the solar-line f_E), FAR airglow rows removed.
    # 2. E/BL averaged over the 5 DL frames; target fibers F2 and F3 summed on one wavelength grid; rows removed as in the release figure.
    # 3. BL, DL, SKY over their running 95th-percentile continua; E and E/BL (9-row boxcar) over the 90th percentile of their 1 A bins.
    # 4. Rows where the E or E/BL continuum is below a quarter of its order median are not drawn (outer ends of the arm-end orders).
    fig = fig_full(tdir, outdir, store); fig.savefig(os.path.join(outdir, "fig_full_spectrum_blue_red.pdf")); plt.close(fig)
    fig = fig_o2(store); fig.savefig(os.path.join(outdir, "fig_o2_aband_m80_clean.pdf")); plt.close(fig)
    # Methods: fig_velocity_shift_blue.pdf, fig_velocity_shift_red.pdf
    # 1. Template fits of each frame against BL(t) per order and fiber; chi^2 curves summed over orders and the target fibers F2 and F3.
    # 2. Earthshine panel: the Turnbull E of each DL frame (turnbull_velocities.py); other panels from measure_velocities.py.
    # 3. Dashed: parabola peak of each curve; dotted: model v_DL - v_BL; text: stack over all frames (velocity_global.py).
    peaks = []
    for arm in ("b", "r"):
        fig, pk = fig_velocity(tdir, arm); peaks += pk
        fig.savefig(os.path.join(outdir, f"fig_velocity_shift_{E.ARMS[arm].lower()}.pdf")); plt.close(fig)
    with open(os.path.join(outdir, "fig_velocity_shift_peaks.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(peaks[0])); w.writeheader(); w.writerows(peaks)
    # Methods: fig_broadband_ratio.pdf
    # 1. Per DL frame and fiber, numerator (f = 1 or the adopted f) and BL(t) smoothed over 401 rows and divided.
    # 2. Mean over the 5 frames, 50-row bins; order ends and low-BL bins removed.
    fig = fig_broadband(tdir); fig.savefig(os.path.join(outdir, "fig_broadband_ratio.pdf")); plt.close(fig)
    # Methods: fig_earthshine_fraction.pdf
    # 1. f_E per DL frame and fiber image: [v(DL - SKY) - v(SKY)] / model from the template-fit chi^2 curves (turnbull_earthshine.fiber_fe).
    # 2. f per DL frame: 1 + (1 - f_E) B(DL - SKY) / B(SKY - FAR), with B the mean over rows 2000-6000 summed over orders; dashed: all frames.
    # 3. O2 A band bounds on f_E from the band depth of (DL - SKY)/BL (diag_o2_floor.py, R branch).
    fig = fig_fe(tdir); fig.savefig(os.path.join(outdir, "fig_earthshine_fraction.pdf")); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
