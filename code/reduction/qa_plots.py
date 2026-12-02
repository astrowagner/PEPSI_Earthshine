#!/usr/bin/env python3
"""QA plots and the S/N table for the LD-2026B-002 Nov 30 UT products.

1. O2 A band (CD6, m = 80, 7593-7705 A vacuum): BL (mean of all visits), DL
   (mean of the five DL frames), SKY (mean of the three), DL - SKY (co-add)
   and the ratio (DL - SKY)/BL, each divided by a running 95th-percentile
   continuum, for the fiber with the best DL - SKY S/N and for all fibers
   summed; plus a zoom on a few lines.
2. Broad-band ratio (DL - SKY)/BL of the co-add against wavelength for both
   arms and all fibers, before and after removing the residual scattered
   moonlight (scattered_light.py).
3. S/N table: for every frame and the DL - SKY products, per fiber, the
   median over orders (rows 2000-6000) of flux / sqrt(variance) per row,
   converted to per resolution element (x sqrt(2.15) rows; c/R = 1.2 km/s
   and 0.55-0.57 km/s per row), from the variance model. The residual-based
   (measured) values come from the template fits in velocity_per_order.csv.

Usage
-----
python3 qa_plots.py OUTDIR

Parameters
----------
OUTDIR : str
    Product folder (reads its velocity_per_order.csv; writes qa/ plots and
    sn_table.csv).

Returns
-------
None
    Writes OUTDIR/qa/o2_aband_{best,allfibers}.png, OUTDIR/qa/broadband_ratio.png,
    OUTDIR/sn_table.csv and prints the S/N summary.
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

RES_ROWS = 2.15
O2 = (7593.0, 7705.0)


def cont_norm(f, size=801, pct=95):
    """Return a spectrum divided by its running percentile envelope.

    Parameters
    ----------
    f : ndarray, shape (n,)
        Spectrum.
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


def sn_res_lookup(outdir):
    """Return residual-based S/N per resolution element from the template fits.

    Parameters
    ----------
    outdir : str
        Product folder with velocity_per_order.csv.

    Returns
    -------
    dict
        (arm, kind, data name, fiber label) -> median over orders of the
        residual S/N per row times sqrt(RES_ROWS).
    """
    out = {}
    path = os.path.join(outdir, "velocity_per_order.csv")
    if not os.path.exists(path):
        return out
    acc = {}
    for r in csv.DictReader(open(path)):
        try:
            v = float(r["sn_res_per_row"])
        except ValueError:
            continue
        if np.isfinite(v):
            acc.setdefault((r["arm"], r["kind"], r["data"], r["fiber"]), []).append(v)
    for k, v in acc.items():
        out[k] = float(np.median(v)) * np.sqrt(RES_ROWS)
    return out


def main(outdir):
    """Make the plots and the table; see the module docstring.

    Parameters
    ----------
    outdir : str
        Product folder.
    """
    os.makedirs(os.path.join(outdir, "qa"), exist_ok=True)
    rows = E.frame_log()
    cmap = plt.get_cmap("viridis")

    # 3. S/N table
    snres = sn_res_lookup(outdir)
    table = []
    for arm in ("r", "b"):
        prod = np.load(f"{E.ROOT}/work/products_{arm}.npz")
        items = [(r["name"], r["target"], *E.load_spec(r["name"])) for r in rows if r["arm_key"] == arm]
        items += [(n + "_dlsky", "DL-SKY", prod["dlsky"][k], prod["dlsky_var"][k]) for k, n in enumerate(prod["names"])]
        items += [("coadd_dlsky", "DL-SKY co-add", prod["coadd"], prod["coadd_var"])]
        for name, target, fl, va in items:
            sn = np.nanmedian(fl[:, :, 2000:6000] / np.sqrt(va[:, :, 2000:6000]), axis=(0, 2)) * np.sqrt(RES_ROWS)
            row = dict(arm=E.ARMS[arm], data=name, target=target)
            kind = {"DL": "DL vs BL(t)", "SKY": "SKY vs BL(t)", "DL-SKY": "DL-SKY vs BL(t)"}.get(target)
            for k in range(4):
                g = E.FIBER_INDEX[arm][k]
                row[f"F{k + 1}_sn_model"] = f"{sn[g]:.1f}"
                key = (E.ARMS[arm], kind, name.replace("_dlsky", ""), f"F{k + 1}") if kind else None
                row[f"F{k + 1}_sn_measured"] = f"{snres[key]:.1f}" if key in snres else ""
            table.append(row)
    with open(os.path.join(outdir, "sn_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys())); w.writeheader(); w.writerows(table)
    for r in table:
        if r["target"] in ("DL", "DL-SKY", "DL-SKY co-add", "SKY"):
            print(f"{r['arm']:4s} {r['data']:28s} {r['target']:14s} S/N per res. element (model / measured): " +
                  "  ".join(f"F{k + 1} {r[f'F{k + 1}_sn_model']:>5s}/{r[f'F{k + 1}_sn_measured']:>5s}" for k in range(4)))

    # 1. O2 A band
    arm = "r"
    wc = E.wavecal(arm)
    i = int(np.flatnonzero(wc["m"] == 80)[0])
    bl = E.visits(rows, arm, "BL"); dl = E.visits(rows, arm, "DL"); sky = E.visits(rows, arm, "SKY")
    prod = np.load(f"{E.ROOT}/work/products_{arm}.npz")
    BL = np.mean([x["flux"] for x in bl], axis=0)[i]
    DL = np.mean([x["flux"] for x in dl], axis=0)[i]
    SK = np.mean([x["flux"] for x in sky], axis=0)[i]
    CO = prod["coadd"][i]; COV = prod["coadd_var"][i]
    sn_co = np.nanmedian(CO[:, 2000:6000] / np.sqrt(COV[:, 2000:6000]), axis=1)
    best = int(np.nanargmax(sn_co))
    for tag, groups in (("best", [best]), ("allfibers", [0, 1, 2, 3])):
        # sum over fibers on the wavelength grid of the first group (lags are ~75-215 rows, so resample)
        g0 = groups[0]
        w0 = wc["wave"][i, g0]
        def onto(a):
            """Return a spectrum summed over the selected groups on the first group's wavelengths.

            Parameters
            ----------
            a : ndarray, shape (4, n)
                One order of a spectrum, per group.

            Returns
            -------
            ndarray, shape (n,)
                Sum over the groups in ``groups`` after linear interpolation
                onto the wavelengths of ``groups[0]``.
            """
            return np.nansum([np.interp(w0, wc["wave"][i, g], a[g], left=np.nan, right=np.nan) for g in groups], axis=0)
        spec = {"BL (Mean of 4 Visits)": onto(BL), "DL (Mean of 5)": onto(DL), "SKY (Mean of 3)": onto(SK),
                "DL - SKY (Co-Add)": onto(CO)}
        ratio = spec["DL - SKY (Co-Add)"] / spec["BL (Mean of 4 Visits)"]
        fig, axs = plt.subplots(2, 1, figsize=(15, 9), gridspec_kw=dict(height_ratios=[3, 1.4]))
        off = 0.0
        for k, (lab, f) in enumerate(spec.items()):
            n = cont_norm(f)
            if "DL - SKY" in lab:
                n = np.convolve(np.nan_to_num(n, nan=1.0), np.ones(5) / 5, mode="same")
            axs[0].plot(w0, n - off, lw=0.6, color=cmap(k / 4), label=lab + (" (5-Row Boxcar)" if "DL - SKY" in lab else ""))
            off += 1.1
        rn = cont_norm(np.convolve(np.nan_to_num(ratio, nan=0.0), np.ones(9) / 9, mode="same"), size=1501, pct=90)
        axs[1].plot(w0, rn, lw=0.6, color="k")
        for ax in axs:
            ax.set_xlim(*O2)
        axs[0].set_ylim(-3.6, 1.2)
        axs[0].legend(loc="lower left", fontsize=8, ncol=2)
        axs[0].set_ylabel("Normalized Flux (Offset)")
        axs[0].set_title(f"O2 A Band, Red Order m = 80, {'Fiber ' + E.FIBER_LABEL[arm][best] if tag == 'best' else 'Fibers F1-F4 Summed'} "
                         f"(LBT Frame, Vacuum)")
        axs[1].set_ylabel("(DL - SKY) / BL\n(9-Row Boxcar, Normalized)")
        axs[1].set_xlabel("Vacuum Wavelength, LBT Frame (Angstrom)")
        axs[1].set_ylim(0.0, 1.5)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "qa", f"o2_aband_{tag}.png"), dpi=110)
        plt.close(fig)

    # 2. broad-band ratio, before and after removing the residual scattered moonlight
    fig, axs = plt.subplots(2, 2, figsize=(15, 8.5), sharex="col")
    for col, arm in enumerate(("b", "r")):
        z = np.load(f"{E.ROOT}/work/products_{arm}.npz")
        zc = np.load(f"{E.ROOT}/work/scatter_fit_{arm}.npz")
        for row, (R, W, lab) in enumerate(((z["ratio_binned"], z["wave_binned"], "DL - SKY"),
                                           (zc["ratio_corr_binned"], zc["wave_binned"], f"DL - SKY - Scattered (Mean f_E(t) = {float(zc['f_e']):.2f})"))):
            ax = axs[row, col]
            for k in range(4):
                g = E.FIBER_INDEX[arm][k]
                for o in range(R.shape[1]):
                    ax.plot(W[o, g], R[-1, o, g] * 1e4, ".", ms=2, color=cmap(k / 3), label=f"F{k + 1}" if o == 0 else None)
            ax.set_ylabel(f"({lab}) / BL  [x 1e-4]", fontsize=9)
            ax.set_title(f"{E.ARMS[arm]} Arm: Broad-Band Ratio of the Co-Add, {'Uncorrected' if row == 0 else 'Scattered Moonlight Removed'}",
                         fontsize=10)
            ax.legend(markerscale=4, fontsize=8)
            ax.set_ylim(0, np.nanpercentile(z["ratio_binned"][-1] * 1e4, 98) * 1.3)
        axs[1, col].set_xlabel("Vacuum Wavelength (Angstrom)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "qa", "broadband_ratio.png"), dpi=110)
    print("wrote qa plots and sn_table.csv")


if __name__ == "__main__":
    main(sys.argv[1])
