#!/usr/bin/env python3
"""Per-pixel version of the O2 A band figure, with the S/N of ES per pixel in an added bottom panel.

Same order, layout and style as fig_o2_aband_m80_clean (paper_turnbull_figs.fig_o2,
version 0.5 style), but with no boxcar: every curve is drawn at the native sampling
of one detector row (pixel) along the dispersion, about 0.015 A or 0.57 km/s in
red order m = 80, with 2.15 pixels per resolution element.

1. Top: BL (mean of 4 visits), DL (mean of 5 frames), SKY (mean of 3 frames) and
   the earthshine E = (DL - SKY) - (f - 1)(SKY - FAR) (mean of the 5 DL frames,
   turnbull_earthshine.py), target fibers F2 and F3 summed on the wavelengths of
   fiber group 0, each over its continuum and offset by 1.1. BL, DL and SKY use
   the running 95th-percentile continuum of share_o2_velocity_figs.cont_norm; E,
   whose noise would push a percentile envelope of single pixels high, uses the
   running 90th percentile of its 1 A bin medians (paper_turnbull_figs.bin_continuum).
2. Middle: ES = E/BL per pixel (turnbull_es_r.npz, es_adopted; P, a smooth factor,
   drops out in the normalization) over its continuum, in gray, and its median in
   1 A bins, in black.
3. Bottom: S/N of ES per pixel: ES over its propagated error (photon and read noise
   of the five DL frames, err_prop_adopted) at every pixel, in gray, with its median
   in 1 A bins in black; and, in color, the same with the measured error (the
   scatter of the five frames, err_rms_adopted, standard deviation over sqrt(5)),
   pooled over each bin (binned_snr), because the measured error of a single pixel
   rests on five values. The S/N follows the signal: it falls in the absorption
   lines.

Rows are removed as in the paper figure (plot_turnbull_es.removed_rows, judged on
the f = 1 ratio, and 150 rows at each order end).

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 fig_o2_perpixel.py TURNBULL_DIR OUT_PDF

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder (environment variable ES_ROOT, read by es_common.py).
TURNBULL_DIR : str
    Folder with turnbull_es_r.npz (turnbull_earthshine.py).
OUT_PDF : str
    Output figure.

Returns
-------
None
    Writes OUT_PDF and prints the median S/N per pixel over the plotted range.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402
from plot_turnbull_es import removed_rows  # noqa: E402
from share_o2_velocity_figs import cont_norm, o2_windows, O2  # noqa: E402
from share_full_spectrum import binned  # noqa: E402
from paper_turnbull_figs import (use_v05_style, bin_continuum, CMAP, LABELS, XLABEL, CONT_MIN, NOTE_REMOVED,  # noqa: E402
                                 DPI)

ORDER_M = 80
BIN_A = 1.0          # Angstrom
RES_PIX = 2.15       # pixels per resolution element (qa_plots.py)


def order_perpixel(tdir, rows, m=ORDER_M, arm="r"):
    """Return the per-pixel spectra, normalized ES and S/N of ES for one order.

    Parameters
    ----------
    tdir : str
        Folder with turnbull_es_<arm>.npz.
    rows : list of dict
        Frame log rows (es_common.frame_log).
    m : int, default 80
        Echelle order number.
    arm : str, default "r"
        "r" or "b".

    Returns
    -------
    dict
        ``w`` (A), ``norm`` (label of LABELS -> normalized spectrum), ``ratio``
        (ES over its continuum), ``es`` (ES, not normalized), ``err_prop`` and
        ``err_rms`` (its propagated and measured errors) and ``snr_prop`` (ES
        over its propagated error), each an ndarray of shape (n,), with n the
        number of pixels (rows) of the order; NaN where removed.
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
    i = int(np.where(np.asarray(z["m"]) == m)[0][0])
    w = z["wave"][i]
    rpa = 2.0 / abs(w[4051] - w[4049])                       # pixels per Angstrom
    bad = removed_rows(z, i) | ~np.isfinite(z["err_prop_adopted"][i])
    edge = np.zeros(w.size, bool); edge[:T.EDGE] = True; edge[-T.EDGE:] = True
    norm = {lab: cont_norm(T.onto(a, wave, i, gs)) for lab, a in zip(LABELS[:3], (BL, DL, SK))}
    e = np.where(bad, np.nan, T.onto(Em, wave, i, gs))
    ce = bin_continuum(w, e, rpa)
    norm[LABELS[3]] = e / np.where(ce > CONT_MIN * np.nanmedian(ce), ce, np.nan)
    es = np.where(bad, np.nan, z["es_adopted"][i])
    cr = bin_continuum(w, es, rpa)
    out = dict(w=w, norm={lab: np.where(edge, np.nan, v) for lab, v in norm.items()},
               ratio=es / np.where(cr > CONT_MIN * np.nanmedian(cr), cr, np.nan),
               es=es, err_prop=np.asarray(z["err_prop_adopted"][i], float), err_rms=np.asarray(z["err_rms_adopted"][i], float))
    out["snr_prop"] = es / out["err_prop"]
    for k in ("ratio", "es", "err_prop", "err_rms", "snr_prop"):
        out[k] = np.where(edge, np.nan, out[k])
    return out


def binned_snr(w, es, err_prop, err_rms, width):
    """Return the typical S/N per pixel in wavelength bins, with the propagated and with the measured error.

    With the propagated error, the S/N of a bin is the median over its pixels
    of ES / err_prop. With the measured (frame-to-frame) error, that median is
    divided by sqrt(mean(err_rms^2 / err_prop^2)) over the bin: the propagated
    error carries the shape of the noise within the bin (it rises sharply in the
    absorption lines, where BL is faint), and the mean squared ratio scales it
    to the measured scatter without the bias of a per-pixel ratio. That bias
    arises because err_rms of a pixel rests on five frames: the median of its
    inverse is about 9% high (median of chi^2 with 4 degrees of freedom, 3.357,
    against its mean, 4), whereas the mean of err_rms^2 is unbiased. The bins
    are those of share_full_spectrum.binned.

    Parameters
    ----------
    w, es, err_prop, err_rms : ndarray, shape (n,)
        Wavelengths (A), ES, and its propagated and measured errors per pixel
        (NaN ignored), with n the number of pixels.
    width : float
        Bin width, A.

    Returns
    -------
    wb, s_prop, s_meas : ndarray, shape (k,)
        Bin centers (median wavelength of the valid pixels) and S/N per pixel
        with the propagated and with the measured error (bins with fewer than
        5 valid pixels dropped), with k the number of bins kept.
    """
    ok = np.isfinite(w) & np.isfinite(es) & np.isfinite(err_prop) & np.isfinite(err_rms) & (err_prop > 0)
    if ok.sum() < 5:
        return np.array([]), np.array([]), np.array([])
    edges = np.arange(np.nanmin(w[ok]), np.nanmax(w[ok]) + width, width)
    idx = np.digitize(w[ok], edges)
    r = es[ok] / err_prop[ok]
    q = (err_rms[ok] / err_prop[ok]) ** 2
    wb, sp, sm = [], [], []
    for k in np.unique(idx):
        s = idx == k
        if s.sum() >= 5:
            wb.append(np.median(w[ok][s])); sp.append(np.median(r[s])); sm.append(np.median(r[s]) / np.sqrt(np.mean(q[s])))
    return np.array(wb), np.array(sp), np.array(sm)


def axis_range(y, lo, hi, step):
    """Return axis limits that hold the 0.5-99.5 percentile range of y, widened to at least (lo, hi).

    Parameters
    ----------
    y : ndarray
        Values drawn (NaN ignored).
    lo, hi : float
        Minimum range.
    step : float
        The limits are rounded outward to a multiple of step.

    Returns
    -------
    tuple of float
        (bottom, top).
    """
    a, b = np.nanpercentile(y, [0.5, 99.5])
    return (min(lo, np.floor(a / step) * step), max(hi, np.ceil(b / step) * step))


def figure(d):
    """Draw the per-pixel O2 A band figure; see the module docstring.

    Parameters
    ----------
    d : dict
        order_perpixel() output.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure (saved by the caller).
    med : tuple of float
        Median S/N per pixel over the plotted range, propagated and measured.
    """
    use_v05_style()
    w = d["w"]
    sel = (w >= O2[0]) & (w <= O2[1])
    win = o2_windows(w, d["norm"][LABELS[0]])
    fig, axs = plt.subplots(3, 1, figsize=(15, 12.5), gridspec_kw=dict(height_ratios=[3, 1.5, 1.5]), sharex=True)
    # top: spectra
    for k, lab in enumerate(LABELS):
        axs[0].plot(w, d["norm"][lab] - 1.1 * k, lw=0.6, color=CMAP(k / 4), rasterized=True,
                    label=lab + (" (Per Pixel)" if k == 3 else ""))
    bottom = axis_range(d["norm"][LABELS[3]][sel] - 3.3, -3.6, -3.6, 0.2)[0]
    axs[0].set_ylim(bottom, 1.42)
    axs[0].set_ylabel("Normalized Flux (Offset)")
    axs[0].legend(loc="lower left", fontsize=8.5, ncol=2)
    # middle: ES
    box = dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.8)
    axs[1].plot(w, d["ratio"], lw=0.5, color="0.6", rasterized=True, label="Per Pixel")
    wb, yb = binned(w, d["ratio"], BIN_A)
    axs[1].plot(wb, yb, lw=1.0, color="k", label=f"Median in {BIN_A:.0f} A Bins")
    r_lo, r_hi = axis_range(d["ratio"][sel], -0.4, 1.5, 0.5)
    axs[1].set_ylim(r_lo, r_hi)
    axs[1].set_ylabel("ES\n(Per Pixel, Normalized)")
    axs[1].legend(loc="lower left", fontsize=8.5, ncol=2)
    axs[1].text(0.995, 0.04, NOTE_REMOVED, transform=axs[1].transAxes, ha="right", va="bottom", fontsize=8, color="0.3",
                bbox=box, zorder=6)
    # bottom: S/N
    axs[2].plot(w, d["snr_prop"], lw=0.5, color="0.6", rasterized=True, label="ES / Propagated Error, Per Pixel")
    wb, sp, sm = binned_snr(w, d["es"], d["err_prop"], d["err_rms"], BIN_A)
    axs[2].plot(wb, sp, lw=1.0, color="k", label=f"Median in {BIN_A:.0f} A Bins")
    axs[2].plot(wb, sm, lw=1.0, color=CMAP(0.35), label=f"Same With the Frame-to-Frame Error, {BIN_A:.0f} A Bins")
    axs[2].axhline(0, color="k", lw=0.5)
    s_lo, s_hi = axis_range(d["snr_prop"][sel], -1.0, 6.0, 1.0)
    axs[2].set_ylim(s_lo, s_hi)
    axs[2].set_ylabel("S/N of ES per Pixel")
    axs[2].legend(loc="upper left", fontsize=8.5, ncol=3)
    inb = (wb >= O2[0]) & (wb <= O2[1])                   # bins inside the plotted range
    med = (float(np.median(sp[inb])), float(np.median(sm[inb])))
    axs[2].text(0.995, 0.04, f"Median Over the Bins Plotted: {med[0]:.1f} (Propagated), {med[1]:.1f} (Frame-to-Frame) per Pixel; "
                f"per Resolution Element ({RES_PIX} Pixels), {np.sqrt(RES_PIX):.2f} Times Higher",
                transform=axs[2].transAxes, ha="right", va="bottom", fontsize=8, color="0.3", bbox=box, zorder=6)
    # band windows, placed as in the paper figure (there: ES axis -0.4 to 1.5, bar at 1.33, ticks +-0.035, label 0.03 above)
    sc = (r_hi - r_lo) / 1.9
    for ax, ybar, half, lift, size in ((axs[0], 1.17, 0.07, 0.05, 10),
                                       (axs[1], r_lo + 0.9105 * (r_hi - r_lo), 0.035 * sc, 0.03 * sc, 9)):
        for key, lab in (("R", r"O$_2$ A Band: R Branch"), ("P", r"O$_2$ A Band: P Branch")):
            a, b = win[key]
            ax.hlines(ybar, a, b, color="0.15", lw=2.0)
            ax.vlines([a, b], ybar - half, ybar + half, color="0.15", lw=1.2)
            t = ax.text(0.5 * (a + b), ybar + lift, lab, ha="center", va="bottom", fontsize=size)
            if ax is axs[1]:          # the per-pixel ES reaches the labels
                t.set_bbox(dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8)); t.set_zorder(6)
    axs[0].set_xlim(*O2)
    axs[0].set_title(r"O$_2$ A Band, Red Order m = 80, Fibers F2 and F3 Summed, Per Pixel (LBT Frame, Vacuum Wavelengths)")
    axs[2].set_xlabel(XLABEL)
    fig.tight_layout()
    return fig, med


def main(tdir, out_pdf):
    """Make the figure; see the module docstring.

    Parameters
    ----------
    tdir, out_pdf : str
        Turnbull output folder and output figure.

    Returns
    -------
    None
        Writes out_pdf and prints the median S/N per pixel.
    """
    d = order_perpixel(tdir, E.frame_log())
    fig, med = figure(d)
    # Methods:
    # 1. Earthshine E = (DL - SKY) - (f - 1)(SKY - FAR) per DL frame (f per fiber image), mean of the 5 frames; target fibers F2 and F3 summed.
    # 2. No smoothing: every curve at one detector row (pixel); BL, DL, SKY over their running 95th-percentile continua, E and ES = E/BL over the 90th percentile of their 1 A bin medians.
    # 3. Black: medians in 1 A bins. Rows removed as in the paper figure.
    # 4. S/N of ES per pixel: ES over its propagated photon and read-noise error (gray; black, 1 A medians); color: the same scaled to the frame-to-frame scatter of the 5 DL frames, pooled per 1 A bin.
    fig.savefig(out_pdf, dpi=DPI)
    plt.close(fig)
    print(f"median S/N of ES per pixel, {O2[0]}-{O2[1]} A: {med[0]:.2f} propagated, {med[1]:.2f} frame-to-frame")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
