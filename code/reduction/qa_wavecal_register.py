#!/usr/bin/env python3
"""Check the fiber wavelength registration on independent frames and summarize the checks.

Runs wavecal_register.py (main() with argument lists) for each arm:

1. split halves: registrations fitted on BL visits 1-2 and on BL visits 3-4,
   each applied to the other half (residual offsets of independent data),
   and the two compared with each other;
2. the registration of all BL visits (work/wavecal_register_<arm>.npz)
   applied to all BL visits (residuals of the fitted data), to all DL
   visits and to all SKY visits (independent frames at lower S/N that see
   the same solar spectrum).

The residual offsets of each check and fiber are pooled over the orders
(segments with peak correlation above wavecal_register.CC_MIN and |v| below
VMAX - 1); segments farther than max(5 sigma, 0.5 km/s) from their median
(sigma = 1.4826 x median absolute deviation) are counted as outliers (failed
correlations, frequent in the faint DL and SKY spectra) and left out of the
medians of the low-row end (t < -0.5, rows below 2025), the middle and the
high-row end (t > 0.5, rows above 6075). A registration error at the order
ends, where the ThAr solutions were worst, would show as a nonzero end
median in every check.

Usage
-----
python3 qa_wavecal_register.py OUT_CSV

Parameters
----------
OUT_CSV : str
    Summary table.

Returns
-------
None
    Writes work/qa/wavecal_register_<arm>_v12.npz and _v34.npz (half-data
    registrations, with PNGs), work/qa/wavecal_register_check_<arm>_<name>.npz
    (residual measurements), work/qa/qa_wavecal_register_<arm>.png (residual
    offsets versus row for every check and fiber, with medians in 8 row
    bins) and OUT_CSV with one row per arm, check and fiber: ``arm``,
    ``check``, ``fiber``, ``orders`` (orders with usable segments),
    ``segments`` (usable segments), ``outlier_frac``, ``median_kms`` and
    ``sigma_kms`` (median and robust standard deviation of the residual
    offsets), ``low_end_kms``, ``middle_kms`` and ``high_end_kms`` with
    their standard errors ``*_err_kms`` (1.2533 sigma / sqrt(n) of each
    row range, outliers excluded); for the split comparison
    ("v12_vs_v34", difference of the two half-data registrations over the
    rows covered by the segments used in both) ``median_kms``, ``sigma_kms``
    (standard deviation) and ``max_kms`` (largest absolute difference), the
    other columns empty.
"""
import csv
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import wavecal_register as W  # noqa: E402

T_DENSE = np.linspace(-1.0, 1.0, 201)
RANGES = (("low_end", -1.01, -0.5), ("middle", -0.5, 0.5), ("high_end", 0.5, 1.01))
FIELDS = ["arm", "check", "fiber", "orders", "segments", "outlier_frac", "median_kms", "sigma_kms",
          "low_end_kms", "low_end_err_kms", "middle_kms", "middle_err_kms", "high_end_kms", "high_end_err_kms",
          "max_kms"]


def residuals(path, arm, k):
    """Return the pooled residual segment offsets of one fiber in one check.

    Parameters
    ----------
    path : str
        Check file written by wavecal_register.py --apply.
    arm : str
        "r" or "b".
    k : int
        Fiber number (1, 3 or 4).

    Returns
    -------
    t, v : ndarray, shape (s,)
        Segment centers (t) and residual offsets (km/s) of the s usable
        segments of all orders.
    good : ndarray of bool, shape (s,)
        False for outliers (farther than max(5 sigma, 0.5 km/s) from the
        median).
    orders : int
        Orders with at least one usable segment.
    """
    z = np.load(path)
    g = E.FIBER_INDEX[arm][k - 1]
    tt, vv, cc = z["seg_t"][:, g], z["seg_v"][:, g], z["seg_cc"][:, g]
    ok = np.isfinite(vv) & (np.nan_to_num(cc, nan=-1) > W.CC_MIN) & (np.abs(np.nan_to_num(vv, nan=99)) < W.VMAX - 1)
    t, v = tt[ok], vv[ok]
    med = np.median(v)
    sig = 1.4826 * np.median(np.abs(v - med))
    return t, v, np.abs(v - med) <= max(5 * sig, 0.5), int(ok.any(axis=1).sum())


def summarize(path, arm, name):
    """Return the summary rows of one residual measurement.

    Parameters
    ----------
    path : str
        Check file written by wavecal_register.py --apply.
    arm : str
        "r" or "b".
    name : str
        Check label for the table.

    Returns
    -------
    list of dict
        One row per fiber (F1, F3, F4) with the FIELDS of the module
        docstring.
    """
    rows = []
    for k in (1, 3, 4):
        t, v, good, n_ord = residuals(path, arm, k)
        sig = 1.4826 * np.median(np.abs(v - np.median(v)))
        r = dict.fromkeys(FIELDS, "")
        r.update(arm=E.ARMS[arm], check=name, fiber=f"F{k}", orders=n_ord, segments=int(v.size),
                 outlier_frac=f"{1 - good.mean():.3f}", median_kms=f"{np.median(v):+.4f}", sigma_kms=f"{sig:.4f}")
        for label, lo, hi in RANGES:
            sel = good & (t >= lo) & (t < hi)
            if sel.sum() >= 3:
                s = 1.4826 * np.median(np.abs(v[sel] - np.median(v[sel])))
                r[f"{label}_kms"] = f"{np.median(v[sel]):+.4f}"
                r[f"{label}_err_kms"] = f"{1.2533 * s / np.sqrt(sel.sum()):.4f}"
        rows.append(r)
    return rows


def compare(path_a, path_b, arm, name):
    """Return the summary rows of the difference between two registrations.

    Parameters
    ----------
    path_a, path_b : str
        Registration files.
    arm : str
        "r" or "b".
    name : str
        Check label for the table.

    Returns
    -------
    list of dict
        One row per fiber: statistics of v_a(t) - v_b(t) over the orders
        registered in both and, in each order, the t range covered by the
        segments used in both (T_DENSE sampling).
    """
    za, zb = np.load(path_a), np.load(path_b)
    rows = []
    for k in (1, 3, 4):
        g = E.FIBER_INDEX[arm][k - 1]
        d = []
        both = za["registered"][:, g] & zb["registered"][:, g]
        for o in np.flatnonzero(both):
            ta = za["seg_t"][o, g][za["seg_used"][o, g]]
            tb = zb["seg_t"][o, g][zb["seg_used"][o, g]]
            sel = (T_DENSE >= max(ta.min(), tb.min())) & (T_DENSE <= min(ta.max(), tb.max()))
            d.append(np.polyval(za["v_coef"][o, g], T_DENSE[sel]) - np.polyval(zb["v_coef"][o, g], T_DENSE[sel]))
        d = np.concatenate(d)
        r = dict.fromkeys(FIELDS, "")
        r.update(arm=E.ARMS[arm], check=name, fiber=f"F{k}", orders=int(both.sum()), segments=0,
                 median_kms=f"{np.median(d):+.4f}", sigma_kms=f"{np.std(d):.4f}", max_kms=f"{np.max(np.abs(d)):.3f}")
        rows.append(r)
    return rows


def plot(arm, checks, path):
    """Plot the residual offsets of every check and fiber of one arm.

    Parameters
    ----------
    arm : str
        "r" or "b".
    checks : list of (str, str)
        (label, check file) pairs, one row of panels each.
    path : str
        Output PNG.

    Returns
    -------
    None
        Writes path: residual offset (km/s) versus detector row of the
        group, one panel per check (rows) and fiber (columns); outliers are
        not drawn; black points with error bars are the medians in 8 row
        bins (standard error 1.2533 sigma / sqrt(n)).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    cols = {1: colormaps["viridis"](0.0), 3: colormaps["viridis"](0.45), 4: colormaps["viridis"](0.85)}
    edges = np.linspace(-1, 1, 9)
    fig, axs = plt.subplots(len(checks), 3, figsize=(13, 2.6 * len(checks) + 0.8), sharex=True)
    for i, (label, f) in enumerate(checks):
        for j, k in enumerate((1, 3, 4)):
            ax = axs[i, j]
            t, v, good, _ = residuals(f, arm, k)
            sig = 1.4826 * np.median(np.abs(v - np.median(v)))
            ax.plot(t[good] * E.Y0 + E.Y0, v[good], ".", ms=2.5, color=cols[k], alpha=0.6)
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = good & (t >= lo) & (t < hi)
                if sel.sum() >= 3:
                    s = 1.4826 * np.median(np.abs(v[sel] - np.median(v[sel])))
                    ax.errorbar((lo + hi) / 2 * E.Y0 + E.Y0, np.median(v[sel]), 1.2533 * s / np.sqrt(sel.sum()),
                                fmt="o", ms=4, color="k", capsize=2)
            lim = max(4 * sig, 0.15)
            ax.set_ylim(-lim, lim)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_title(f"{label}: F{k} ({int(good.sum())} Segments, {1 - good.mean():.0%} Outliers)", fontsize=9)
            if j == 0:
                ax.set_ylabel("Residual Offset (km/s)")
            if i == len(checks) - 1:
                ax.set_xlabel("Detector Row")
    fig.suptitle(f"{E.ARMS[arm]} Arm: Residual Offsets From F2 After Registration", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(out_csv):
    """Run the checks of both arms and write the summary; see the module docstring.

    Parameters
    ----------
    out_csv : str
        Output CSV path.
    """
    q = f"{E.ROOT}/work/qa"
    os.makedirs(q, exist_ok=True)
    table = []
    for arm in ("r", "b"):
        reg, checks = {}, []
        for half in ("1,2", "3,4"):
            tag = "v" + half.replace(",", "")
            reg[tag] = f"{q}/wavecal_register_{arm}_{tag}.npz"
            W.main([arm, "--visits", half, "--out", reg[tag], "--plot", f"{q}/wavecal_register_{arm}_{tag}.png"])
        for half, other, label in (("3,4", "v12", "BL 3-4, Fit on BL 1-2"), ("1,2", "v34", "BL 1-2, Fit on BL 3-4")):
            name = f"BL_v{half.replace(',', '')}_with_{other}"
            path = f"{q}/wavecal_register_check_{arm}_{name}.npz"
            W.main([arm, "--visits", half, "--apply", reg[other], "--out", path])
            table += summarize(path, arm, name)
            checks.append((label, path))
        table += compare(reg["v12"], reg["v34"], arm, "v12_vs_v34")
        for target in ("BL", "DL", "SKY"):
            path = f"{q}/wavecal_register_check_{arm}_{target}_all.npz"
            W.main([arm, "--target", target, "--apply", "default", "--out", path])
            table += summarize(path, arm, f"{target}_all")
            if target != "BL":
                checks.append((f"All {target}", path))
        plot(arm, checks, f"{q}/qa_wavecal_register_{arm}.png")
        print(f"wrote {q}/qa_wavecal_register_{arm}.png")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(" ".join(f"{str(r[k]):>9}" if k != "check" else f"{r[k]:>16}" for k in FIELDS))
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
