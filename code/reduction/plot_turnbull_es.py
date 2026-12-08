#!/usr/bin/env python3
"""Plot the Turnbull-method earthshine spectrum of both arms against f = 1 and f = 1.10.

Reads OUTDIR/turnbull_es_<arm>.npz and OUTDIR/turnbull_f.csv
(turnbull_earthshine.py) and draws one page-width figure, blue arm left and
red arm right. Top row: ES/BL in 1 A median bins, not phase-corrected, for
f = 1 ((DL - SKY)/BL, the ratio of the preliminary releases before their
continuum normalization), the adopted f (this reduction) and f = 1.10 (the
value of Turnbull et al. 2006), with the error of the mean (err_bin_adopted of
turnbull_earthshine.py: photon and read noise with every DL, SKY, FAR and BL
frame counted once, propagated with linearly interpolated variances, the form
valid for averages of many rows treated as independent) as a band on the
adopted spectrum (fibers F2 and F3 summed, f per fiber image). Bottom row: the earthshine fraction of DL - SKY
per 1 A bin, ES(adopted) / ES(f = 1), with the count-weighted earthshine
fraction of the summed fibers implied by the per-fiber f_E of the solar-line
velocities (turnbull_f.csv) and its 1-sigma range. Rows are removed as in the release figure
(share_full_spectrum.py), from the f = 1 ratio and for every curve alike: BL
below BL_MIN of its running continuum, smoothed and normalized ratio with
1-sigma above SIG_MAX, positive outliers above 5 robust sigma, and EDGE rows
at each order end. The 1-sigma of that criterion is the frame-independent
propagated error of the f = 1 ratio (err_prop_f100), as in the release figure:
it selects rows and sets no error bar. Each order is drawn between the wavelengths where the BL
envelopes of adjacent orders cross (as order_cuts in share_full_spectrum.py).
Bin medians use the unsmoothed rows; a bin needs at least MIN_ROWS valid rows,
and its error is 1.2533 sqrt(<sigma^2>) / sqrt(k), with sigma the per-row
error err_bin_adopted and k the number of rows in the bin.

Usage
-----
python3 plot_turnbull_es.py OUTDIR

Parameters
----------
OUTDIR : str
    Folder with the turnbull_earthshine.py outputs; the figure and its data
    are written there.

Returns
-------
None
    Writes OUTDIR/fig_turnbull_es.png and OUTDIR/fig_turnbull_es_data.csv
    (one row per arm, order and 1 A bin: the plotted values).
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
from share_o2_velocity_figs import cont_norm, nan_envelope, nan_boxcar, clip_positive, BL_MIN, SIG_MAX  # noqa: E402

EDGE = 150                 # rows dropped at each order end (release figure)
BIN_A = 1.0                # bin width, Angstrom
MIN_ROWS = 5               # valid rows needed per bin
SCALE = 1e5                # ES/BL is drawn in units of 1e-5
STYLE = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
         "ytick.labelsize": 7, "axes.titlelocation": "left", "axes.titleweight": "normal", "legend.frameon": False,
         "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42}
C_ADOPT = plt.get_cmap("viridis")(0.0)        # this reduction (focal)
C_F110 = plt.get_cmap("viridis")(0.62)        # f = 1.10
C_F100 = "0.6"                                # f = 1 (release ratio)
TELL_LABEL = {(7590.0, 7712.0): r"O$_2$ A", (8125.0, 8350.0): r"H$_2$O", (8930.0, 9070.0): r"H$_2$O"}


def removed_rows(z, i):
    """Return the rows of one order removed from every curve, as in the release figure.

    Parameters
    ----------
    z : numpy NpzFile
        turnbull_es_<arm>.npz.
    i : int
        Order index.

    Returns
    -------
    ndarray of bool, shape (n,)
        True for removed rows (n = 8100).
    """
    n = z["wave"].shape[1]
    bad = np.zeros(n, bool); bad[:EDGE] = True; bad[n - EDGE:] = True
    with np.errstate(invalid="ignore", divide="ignore"):
        m_a = ~(cont_norm(z["bl_sum"][i]) >= BL_MIN)
        r = np.where(m_a, np.nan, z["es_f100"][i])
        rs, rsv = nan_boxcar(r, np.where(m_a, np.nan, z["err_prop_f100"][i] ** 2))
        rs[m_a] = np.nan
        env = nan_envelope(rs)
        rc, sig = rs / env, np.sqrt(rsv) / env
        m_b = np.isfinite(rc) & (sig > SIG_MAX)
        rc[m_b] = np.nan
        m_c = clip_positive(rc) & np.isfinite(rc)
    return bad | m_a | m_b | m_c | ~np.isfinite(z["es_f100"][i])


def order_cuts(z, orders):
    """Return the wavelength interval drawn for each order (BL envelope crossings in the overlaps).

    Parameters
    ----------
    z : numpy NpzFile
        turnbull_es_<arm>.npz.
    orders : list of int
        Order indices sorted by wavelength.

    Returns
    -------
    list of tuple
        (lo, hi) in Angstrom per order, in the order of ``orders``.
    """
    env, rng = [], []
    for i in orders:
        w, bl = z["wave"][i], z["bl_sum"][i]
        ok = np.isfinite(w) & np.isfinite(bl)
        ok[:EDGE] = False; ok[-EDGE:] = False
        e = percentile_filter(np.nan_to_num(bl, nan=0.0), 95, size=801, mode="nearest")
        o = np.argsort(w[ok])
        env.append((w[ok][o], e[ok][o])); rng.append([float(w[ok].min()), float(w[ok].max())])
    cuts = [list(r) for r in rng]
    for k in range(len(orders) - 1):
        (wa, ea), (wb, eb) = env[k], env[k + 1]
        lo, hi = rng[k + 1][0], rng[k][1]
        if hi <= lo:
            continue
        grid = np.linspace(lo, hi, 400)
        diff = np.interp(grid, wa, ea) - np.interp(grid, wb, eb)
        sgn = np.flatnonzero(np.diff(np.sign(diff)) != 0)
        c = float(grid[sgn[0]]) if sgn.size else 0.5 * (lo + hi)
        cuts[k][1] = c; cuts[k + 1][0] = c
    return [tuple(c) for c in cuts]


def binned_arm(z):
    """Return the 1 A median bins of every order of one arm.

    Parameters
    ----------
    z : numpy NpzFile
        turnbull_es_<arm>.npz.

    Returns
    -------
    list of dict
        One dict per order, sorted by wavelength: ``m`` (echelle order),
        ``w`` (bin wavelengths, A), ``f100``, ``adopted``, ``f110`` (ES/BL
        medians), ``err`` (error of the adopted median), ``phase`` (P) and
        ``nrows``, each shape (k,) for k bins.
    """
    orders = [i for i in range(z["wave"].shape[0]) if np.isfinite(z["bl_sum"][i]).sum() > 1000]
    orders.sort(key=lambda i: np.nanmedian(z["wave"][i]))
    cuts = order_cuts(z, orders)
    out = []
    for i, (lo, hi) in zip(orders, cuts):
        w, bad = z["wave"][i], removed_rows(z, i)
        sel = np.isfinite(w) & (w >= lo) & (w <= hi) & ~bad
        vals = {v: z[f"es_{v}"][i] for v in ("f100", "adopted", "f110")}
        for v in vals:
            sel &= np.isfinite(vals[v])
        edges = np.arange(np.floor(lo), np.ceil(hi) + BIN_A, BIN_A)
        idx = np.digitize(w, edges)
        res = {k: [] for k in ("w", "f100", "adopted", "f110", "err", "phase", "nrows")}
        for b in np.unique(idx[sel]):
            s = sel & (idx == b)
            k = int(s.sum())
            if k < MIN_ROWS:
                continue
            res["w"].append(np.median(w[s])); res["nrows"].append(k)
            for v in vals:
                res[v].append(np.median(vals[v][s]))
            res["err"].append(1.2533 * np.sqrt(np.mean(z["err_bin_adopted"][i][s] ** 2)) / np.sqrt(k))
            res["phase"].append(np.median(z["phase"][i][s]))
        out.append(dict(m=int(z["m"][i]), **{k: np.array(v) for k, v in res.items()}))
    return out


def velocity_fe(path):
    """Return the count-weighted earthshine fraction of the summed fibers per arm, from turnbull_f.csv.

    Parameters
    ----------
    path : str
        turnbull_f.csv.

    Returns
    -------
    dict
        "Red" and "Blue" -> (f_E, error).
    """
    out = {}
    for r in csv.DictReader(open(path)):
        if r["what"].startswith("count-weighted earthshine fraction"):
            out[r["arm"]] = (float(r["f_E"]), float(r["f_E_err"]))
    return out


def make_figure(outdir):
    """Draw the figure; see the module docstring.

    Parameters
    ----------
    outdir : str
        Folder with the turnbull_earthshine.py outputs.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure, not yet saved.
    table : list of dict
        The plotted values, one dict per arm, order and bin.
    """
    plt.rcParams.update(STYLE)
    fe = velocity_fe(os.path.join(outdir, "turnbull_f.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col", gridspec_kw=dict(height_ratios=[1.35, 1.0], hspace=0.34, wspace=0.2))
    table = []
    fvals = {}
    for col, (arm, A) in enumerate((("b", "Blue"), ("r", "Red"))):
        z = np.load(os.path.join(outdir, f"turnbull_es_{arm}.npz"))
        fv, gs = np.asarray(z["f_fiber"], float), [int(g) for g in z["groups"]]
        fval = fvals[A] = "/".join(f"{fv[g]:.3f}" for g in gs)
        bins = binned_arm(z)
        ax0, ax1 = axes[0, col], axes[1, col]
        for j, d in enumerate(bins):
            first = j == 0 and col == 0
            ax0.plot(d["w"], d["f100"] * SCALE, color=C_F100, lw=0.7, label="f = 1: (DL $-$ SKY) / BL, as in the Releases" if first else None)
            ax0.plot(d["w"], d["f110"] * SCALE, color=C_F110, lw=0.7, label="f = 1.10 (Turnbull et al. 2006)" if first else None)
            ax0.fill_between(d["w"], (d["adopted"] - d["err"]) * SCALE, (d["adopted"] + d["err"]) * SCALE, color=C_ADOPT, alpha=0.22, lw=0,
                             label="Error of the Mean (Photon and Read Noise)" if first else None)
            ax0.plot(d["w"], d["adopted"] * SCALE, color=C_ADOPT, lw=0.9, label="Adopted f, from the Solar-Line Velocities" if first else None)
            ax1.plot(d["w"], d["adopted"] / d["f100"], ".", ms=1.6, color=C_ADOPT, mec="none",
                     label="Earthshine Fraction per 1 $\\AA$ Bin (Adopted / f = 1)" if first else None)
            for k in range(d["w"].size):
                table.append(dict(arm=A, order_m=d["m"], wavelength_vac_A=f"{d['w'][k]:.3f}", n_rows=d["nrows"][k],
                                  es_bl_f100=f"{d['f100'][k]:.4e}", es_bl_adopted=f"{d['adopted'][k]:.4e}", es_bl_adopted_err=f"{d['err'][k]:.2e}",
                                  es_bl_f110=f"{d['f110'][k]:.4e}", earthshine_fraction=f"{d['adopted'][k] / d['f100'][k]:.4f}",
                                  phase_P=f"{d['phase'][k]:.4f}", f_adopted_F2_F3=fval))
        allw = np.concatenate([d["w"] for d in bins])
        a100, aad = np.concatenate([d["f100"] for d in bins]), np.concatenate([d["adopted"] for d in bins])
        frac = aad / a100
        tm = np.zeros(allw.size, bool)
        for a, b in E.TELLURIC[arm]:
            tm |= (allw >= a) & (allw <= b)
        ratio = np.median(a100[~tm]) / np.median(aad[~tm])
        fmed = np.median(frac[~tm])
        f_e, f_ee = fe[A]
        ax1.axhspan(f_e - f_ee, f_e + f_ee, color="0.85", lw=0, zorder=0)
        ax1.axhline(f_e, color="0.35", lw=0.8, zorder=1,
                    label="Earthshine Fraction from the Solar-Line Velocities ($\\pm 1\\sigma$ Band)" if col == 0 else None)
        if arm == "r":
            for (a, b), lab in TELL_LABEL.items():
                for ax in (ax0, ax1):
                    ax.axvspan(a, b, color="0.93", lw=0, zorder=0)
                ax0.text(0.5 * (a + b), 0.98, lab, transform=ax0.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="0.3")
        lo0 = min(0.0, np.nanpercentile(aad * SCALE, 0.5))
        ax0.set_ylim(lo0, 1.3 * np.nanpercentile(a100 * SCALE, 99.5))
        ax1.set_ylim(min(0.0, np.nanpercentile(frac, 0.5)), max(np.nanpercentile(frac, 99.5), f_e + f_ee) * 1.25)
        ax0.set_title(f"{A}: Correction Lowers ES/BL {ratio:.1f}$\\times$")
        ax1.set_title(f"{A}: Earthshine Is {fmed * 100:.0f}% of DL $-$ SKY")
        ax1.set_xlabel(r"Wavelength ($\AA$, Vacuum, LBT Frame)")
        ax0.margins(x=0.01); ax1.margins(x=0.01)
        if col == 0:
            ax0.set_ylabel(r"ES / BL ($10^{-5}$)")
            ax1.set_ylabel("Earthshine Fraction\nof DL $-$ SKY")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[1, 0].get_legend_handles_labels()
    handles, labels = handles + h1, labels + l1
    labels = [lab.replace("Adopted f,", f"Adopted f (F2/F3) = {fvals['Blue']} (Blue), {fvals['Red']} (Red),") for lab in labels]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=2, handlelength=1.6, columnspacing=1.5, markerscale=4)
    return fig, table


def write_table(table, path):
    """Write the plotted values.

    Parameters
    ----------
    table : list of dict
        make_figure() output.
    path : str
        Output CSV.
    """
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)


def main(outdir):
    """Draw and save the figure and its data; see the module docstring.

    Parameters
    ----------
    outdir : str
        Folder with the turnbull_earthshine.py outputs.
    """
    fig, table = make_figure(outdir)
    # Methods:
    # 1. ES/BL per DL frame from the Turnbull et al. (2006) relation, ES = [(DL - SKY) - (f - 1)(SKY - FAR)] / BL,
    #    with SKY and BL interpolated to each DL time, fibers F1-F4 summed (turnbull_earthshine.py).
    # 2. f from the solar-line earthshine fraction f_E (adopted), and f = 1 and f = 1.10 for comparison; no phase correction.
    # 3. Mean of the five DL frames; error band = photon and read-noise error of the mean with every DL, SKY, FAR and BL frame
    #    counted once (linearly interpolated variances), propagated to the 1 A bin medians.
    # 4. Rows removed as in the release figure (BL low, noisy, positive outliers, 150 rows at order ends); medians in 1 A bins.
    # 5. Lower row: ratio of the adopted to the f = 1 bin medians, with the count-weighted f_E of the velocities and its 1-sigma range.
    fig.savefig(os.path.join(outdir, "fig_turnbull_es.png"))
    plt.close(fig)
    write_table(table, os.path.join(outdir, "fig_turnbull_es_data.csv"))


if __name__ == "__main__":
    main(sys.argv[1])
