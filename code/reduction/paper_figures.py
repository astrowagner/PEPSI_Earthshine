#!/usr/bin/env python3
"""Figures for the draft manuscript that are not made by other scripts.

1. fig_sequence: the executed observing sequence (exposure intervals per
   target class) and the airmass against UT, from the frame log.
2. fig_raw_frame: a raw 15-s red-arm BL frame (bias subtracted, cropped;
   8 x 8 block means, asinh stretch), a native-resolution zoom on order
   m = 80, and the cross-dispersion profile of that order (median of the 21
   rows around the trace sample nearest row 4050) with the 28 image-slicer
   slice traces colored by their fiber image (slice_groups.py; excluded
   slices in gray).
3. fig_wavecal: ThAr residual rms per order and fiber group for both arms,
   with the number of fitted lines as marker size.
4. fig_atlas_velocity: absolute velocities of BL, SKY, DL and DL - SKY from
   the fits to the IAG atlas (solar_atlas_fit.py) against UT, with the
   program model for the solar lines in moonshine (v_BL) and earthshine
   (v_DL).
5. fig_earthshine_fraction: f_E per DL frame (velocity_global.py: stacked
   chi^2 over orders and fibers F1-F3, converted with the model
   v_DL - v_BL), the linear fits in time, and the lower bounds from the O2 A
   band depth (diag_o2_floor.py, R branch, fibers F2 and F3).
6. fig_broadband_ratio: the broad-band ratio (DL - SKY)/BL of the co-add
   before and after removing the residual scattered moonlight
   (make_products.py, scattered_light.py), per fiber, both arms, with the
   telluric windows shaded.

Usage
-----
python3 paper_figures.py OUTDIR

Parameters
----------
OUTDIR : str
    Folder for the figures (created if missing).

Returns
-------
None
    Writes OUTDIR/fig_sequence.pdf, fig_raw_frame.pdf (and .png),
    fig_wavecal.pdf, fig_atlas_velocity.pdf, fig_earthshine_fraction.pdf and
    fig_broadband_ratio.pdf (each also as .png).
"""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

RAW = os.environ.get("ES_RAW", "/mnt/user-data/uploads/20261130/raw")
CM = plt.get_cmap("viridis")
TARGET_COLORS = {"FAR": CM(0.0), "BL": CM(0.3), "DL": CM(0.6), "SKY": CM(0.9)}


def ut_hours(s):
    """Return the UT hour of an ISO time string.

    Parameters
    ----------
    s : str
        ISO time, e.g. 2026-11-30T10:27:22.

    Returns
    -------
    float
        Hours since 0 UT.
    """
    return int(s[11:13]) + int(s[14:16]) / 60 + float(s[17:19]) / 3600


def save(fig, outdir, name):
    """Save a figure as PDF and PNG and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure.
    outdir : str
        Output folder.
    name : str
        File stem.
    """
    fig.savefig(os.path.join(outdir, name + ".pdf"), dpi=200)
    fig.savefig(os.path.join(outdir, name + ".png"), dpi=200)
    plt.close(fig)


def fig_sequence(outdir):
    """Plot the observing sequence and the airmass against UT.

    Parameters
    ----------
    outdir : str
        Output folder.
    """
    rows = [r for r in csv.DictReader(open(E.FRAME_LOG)) if r["arm"] == "Red"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ylev = {"FAR": 3, "BL": 2, "DL": 1, "SKY": 0}
    for r in rows:
        t0 = ut_hours(r["start_ut"]); dt = float(r["exptime_s"]) / 3600
        ax.add_patch(Rectangle((t0, ylev[r["target"]] - 0.3), max(dt, 0.004), 0.6, color=TARGET_COLORS[r["target"]]))
        ax.text(t0 + dt / 2, ylev[r["target"]] + 0.36, r["file"][16:19], ha="center", va="bottom", fontsize=6)
    ax.set_yticks(list(ylev.values())); ax.set_yticklabels(list(ylev.keys()))
    ax.set_ylim(-0.6, 3.9)
    t = [ut_hours(r["mid_ut"]) for r in rows]
    ax.set_xlim(min(t) - 0.1, max(t) + 0.1)
    ax.set_xlabel("UT on 2026 November 30 (Hours)")
    ax.set_ylabel("Pointing")
    ax2 = ax.twinx()
    ax2.plot(t, [float(r["airmass"]) for r in rows], "k.--", lw=0.7, ms=3)
    ax2.set_ylabel("Airmass")
    ax.set_title("Executed Sequence: 17 Frames per Arm (Frame Numbers Above the Bars)", fontsize=9)
    fig.tight_layout()
    save(fig, outdir, "fig_sequence")


def fig_raw_frame(outdir):
    """Plot a raw red BL frame, a zoom on order m = 80 and its cross-dispersion profile.

    Parameters
    ----------
    outdir : str
        Output folder.
    """
    import pepsi_io
    img, _ = pepsi_io.load_trimmed(os.path.join(RAW, "pepsir.20261130.001.fits.gz"))
    img = np.nan_to_num(img, nan=0.0)
    ny, nx = img.shape
    b = 8
    small = img[: ny // b * b, : nx // b * b].reshape(ny // b, b, nx // b, b).mean(axis=(1, 3))
    tr = np.load(f"{E.ROOT}/work/traces_r.npz"); sg = np.load(f"{E.ROOT}/work/slice_groups_r.npz")
    k = int(np.argmin(np.abs(tr["rows"] - 4050)))
    sel = tr["order"] == 3                                   # trace order 3 = m = 80
    xs = tr["xs"][sel, k]; slots = tr["group"][sel]
    grp = {int(s): int(g) for o, s, g in zip(sg["order"], sg["slot"], sg["group"]) if o == 3}
    x0, x1 = int(xs.min()) - 40, int(xs.max()) + 40
    r0, r1 = 3950, 4150
    fig = plt.figure(figsize=(7.2, 7.6))
    ax0 = fig.add_axes([0.11, 0.40, 0.37, 0.55]); ax1 = fig.add_axes([0.60, 0.40, 0.37, 0.55])
    ax2 = fig.add_axes([0.11, 0.07, 0.86, 0.24])
    s = np.arcsinh(np.clip(small, 0, None) / 20.0)
    ax0.imshow(s, origin="lower", cmap="inferno", aspect="auto", extent=[0, nx, 0, ny], vmin=0, vmax=np.percentile(s, 99.7))
    ax0.add_patch(Rectangle((x0, r0), x1 - x0, r1 - r0, fill=False, ec="w", lw=1.0))
    ax0.set_xlabel("Column (Across Orders)"); ax0.set_ylabel("Row (Along Dispersion)")
    ax0.set_title("Raw 15 s Bright-Limb Frame, Red Arm (CD6)", fontsize=9)
    z = img[r0:r1, x0:x1]
    zs = np.arcsinh(np.clip(z, 0, None) / 20.0)
    ax1.imshow(zs, origin="lower", cmap="inferno", aspect="auto", extent=[x0, x1, r0, r1], vmin=0, vmax=np.percentile(zs, 99.8))
    ax1.set_xlabel("Column"); ax1.set_ylabel("Row")
    ax1.set_title("Order m = 80: 4 Fiber Images x 7 Slices", fontsize=9)
    rt = int(tr["rows"][k])
    prof = np.median(img[rt - 10:rt + 11, x0:x1], axis=0)           # same rows as the trace positions
    cols = np.arange(x0, x1)
    ax2.plot(cols, prof, color="k", lw=0.8)
    for x, s_ in zip(xs, slots):
        g = grp.get(int(s_), -1)
        col = "0.6" if g < 0 else CM(g / 3.5)
        ax2.axvline(x, color=col, lw=1.2, alpha=0.8)
    for g in range(4):
        xg = [x for x, s_ in zip(xs, slots) if grp.get(int(s_), -1) == g]
        if xg:
            lab = E.FIBER_LABEL["r"][g]
            ax2.text(np.mean(xg), prof.max() * 1.05, lab, ha="center", va="bottom", fontsize=9, color=CM(g / 3.5))
    ax2.set_ylim(0, prof.max() * 1.22)
    ax2.set_xlim(x0, x1)
    ax2.set_xlabel("Column"); ax2.set_ylabel(f"ADU (Median, Rows {rt - 10}-{rt + 10})")
    ax2.set_title("Cross-Dispersion Profile of Order m = 80 With the Slice Traces Colored by Fiber Image (Gray = Excluded)", fontsize=9)
    save(fig, outdir, "fig_raw_frame")


def fig_wavecal(outdir):
    """Plot the ThAr residual rms per order and fiber group for both arms.

    Parameters
    ----------
    outdir : str
        Output folder.
    """
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, arm in zip(axs, ("b", "r")):
        z = np.load(f"{E.ROOT}/work/wavecal_{arm}.npz", allow_pickle=True)
        m = z["m"][E.ORDERS]; rms = z["rms_ms"][E.ORDERS]; nl = z["nlines"][E.ORDERS]
        for k in range(4):
            g = E.FIBER_INDEX[arm][k]
            ok = nl[:, g] > 0
            ax.scatter(m[ok] + (k - 1.5) * 0.12, rms[ok, g], s=nl[ok, g] * 0.6, color=CM(k / 3.5), label=f"F{k + 1}", alpha=0.85)
        ax.set_xlabel("Echelle Order m")
        ax.set_title(f"{E.ARMS[arm]} Arm (Marker Area = Number of Lines)", fontsize=9)
        ax.legend(fontsize=7, ncol=2)
    axs[0].set_ylabel("ThAr Residual RMS per Line (m/s)")
    fig.tight_layout()
    save(fig, outdir, "fig_wavecal")


def fig_atlas_velocity(outdir):
    """Plot absolute velocities from the IAG atlas fits with the program model.

    Parameters
    ----------
    outdir : str
        Output folder.
    """
    vt = list(csv.DictReader(open(f"{E.ROOT}/reduced_local/atlas_velocities.csv")))
    model = [r for r in csv.DictReader(open(f"{E.ROOT}/reduced_local/velocity_model.csv")) if r["arm"] == "Red"]
    tm = np.array([ut_hours(r["mid_ut"]) for r in model])
    tnum = {r["file"][16:19]: r["mid_ut"] for r in model}      # frame number -> mid-exposure UT (same for both arms)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    marks = {"BL": "o", "SKY": "s", "DL": "^", "DL-SKY": "D"}
    for ax, arm in zip(axs, ("Blue", "Red")):
        ax.plot(tm, [float(r["v_bl_ms"]) for r in model], color=CM(0.3), lw=1.0, label=r"Model $v_{\rm BL}$")
        ax.plot(tm, [float(r["v_dl_ms"]) for r in model], color=CM(0.75), lw=1.0, ls="--", label=r"Model $v_{\rm DL}$")
        for kind, mk in marks.items():
            rs = [r for r in vt if r["arm"] == arm and r["kind"] == kind]
            t = [np.mean([ut_hours(tnum[nm[-3:]]) for nm in r["data"].split("+")]) for r in rs]
            ax.errorbar(t, [float(r["v_iag_ms"]) for r in rs], yerr=[float(r["err_iag_ms"]) for r in rs], fmt=mk, ms=4,
                        color="k" if kind == "DL-SKY" else CM({"BL": 0.3, "SKY": 0.9, "DL": 0.6}[kind]),
                        mfc="none" if kind == "DL-SKY" else None, capsize=1.5, lw=0.8, label=kind)
        ax.set_xlabel("UT (Hours)")
        ax.set_title(f"{arm} Arm, Fits to the IAG Atlas", fontsize=9)
    axs[0].set_ylabel("Velocity of the Solar Lines, LBT Frame (m/s)")
    axs[0].legend(fontsize=6.5, loc="upper left", ncol=2)
    fig.tight_layout()
    save(fig, outdir, "fig_atlas_velocity")


def fig_earthshine_fraction(outdir):
    """Plot the earthshine fraction per DL frame with its linear fits and the O2 bound.

    Parameters
    ----------
    outdir : str
        Output folder.
    """
    vg = list(csv.DictReader(open(f"{E.ROOT}/reduced_local/velocity_global.csv")))
    model = {r["file"].replace(".fits.gz", ""): r for r in csv.DictReader(open(f"{E.ROOT}/reduced_local/velocity_model.csv"))}
    o2 = list(csv.DictReader(open(f"{E.ROOT}/reduced_local/diag_o2_floor.csv")))
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for arm, col, off in (("Blue", CM(0.25), -0.01), ("Red", CM(0.7), 0.01)):
        rs = [r for r in vg if r["arm"] == arm and r["kind"] == "f_E per frame"]
        t = np.array([ut_hours(model[r["frames"]]["mid_ut"]) for r in rs])
        f = np.array([float(r["stacked_ms"]) for r in rs]); e = np.array([float(r["err_ms"]) for r in rs])
        ax.errorbar(t + off, f, yerr=e, fmt="o", color=col, ms=4, capsize=2, label=f"{arm} Arm, per DL Frame")
        fit = [r for r in vg if r["arm"] == arm and r["kind"].startswith("f_E(t) linear fit")][0]
        f0, slope = [float(x) for x in fit["stacked_ms"].split(";")]
        tt = np.linspace(t.min() - 0.05, t.max() + 0.05, 10)
        ax.plot(tt, f0 + slope * (tt - t.mean()), color=col, lw=1.0)
    for r in o2:
        if r["window"].startswith("R branch") and r["fiber"] in ("F2", "F3"):
            ax.axhline(float(r["f_E_lower_bound"]), color="0.4", ls=":", lw=0.9)
    ax.text(0.02, 0.92, r"Dotted: Lower Bounds From the O$_2$ A Band (R Branch, F2 and F3)", transform=ax.transAxes, fontsize=6.5, color="0.3")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("UT (Hours)"); ax.set_ylabel(r"Earthshine Fraction $f_E$ of DL - SKY")
    ax.set_title("Earthshine Fraction From the Solar-Line Velocities", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, outdir, "fig_earthshine_fraction")


def fig_broadband_ratio(outdir):
    """Plot the broad-band ratio of the co-add before and after the scattered-light correction.

    Parameters
    ----------
    outdir : str
        Output folder.
    """
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex="col")
    for col, arm in enumerate(("b", "r")):
        z = np.load(f"{E.ROOT}/work/products_{arm}.npz"); zc = np.load(f"{E.ROOT}/work/scatter_fit_{arm}.npz")
        for row, (R, W, lab) in enumerate(((z["ratio_binned"], z["wave_binned"], "Uncorrected"),
                                           (zc["ratio_corr_binned"], zc["wave_binned"], "Scattered Moonlight Removed"))):
            ax = axs[row, col]
            for k in range(4):
                g = E.FIBER_INDEX[arm][k]
                for o in range(R.shape[1]):
                    ax.plot(W[o, g], R[-1, o, g] * 1e4, ".", ms=1.2, color=CM(k / 3.5), label=f"F{k + 1}" if o == 0 else None)
            for a, b in E.TELLURIC[arm]:
                ax.axvspan(a, b, color="0.85", zorder=0)
            ax.set_ylim(0, np.nanpercentile(z["ratio_binned"][-1] * 1e4, 98) * 1.3)
            ax.set_title(f"{E.ARMS[arm]} Arm, {lab}", fontsize=9)
            if col == 0:
                ax.set_ylabel(r"(DL - SKY) / BL ($\times 10^{-4}$)")
            if row == 0 and col == 1:
                ax.legend(fontsize=7, markerscale=5, ncol=2)
        axs[1, col].set_xlabel("Vacuum Wavelength (Angstrom)")
    fig.tight_layout()
    save(fig, outdir, "fig_broadband_ratio")


def main(outdir):
    """Make all figures; see the module docstring.

    Parameters
    ----------
    outdir : str
        Output folder (created if missing).
    """
    os.makedirs(outdir, exist_ok=True)
    fig_sequence(outdir)
    fig_wavecal(outdir)
    fig_atlas_velocity(outdir)
    fig_earthshine_fraction(outdir)
    fig_broadband_ratio(outdir)
    fig_raw_frame(outdir)
    print("wrote paper figures")


if __name__ == "__main__":
    main(sys.argv[1])
