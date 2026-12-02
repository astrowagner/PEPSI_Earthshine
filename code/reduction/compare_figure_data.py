#!/usr/bin/env python3
"""Compare two versions of the full-spectrum figure data (share_full_spectrum.py CSV) order by order.

For each arm and echelle order, from the rows of type "row" of each CSV:

- ``n_rows``: rows drawn;
- ``ratio_sigma``: robust scatter (1.4826 x median absolute deviation) of
  the normalized ratio (ratio_norm_boxcar9) over the finite rows of the
  middle half of the order's wavelength range (the order ends are left out,
  where the background matters most);
- ``ratio_nan_frac``: fraction of rows whose ratio was removed;
- ``ratio_end_dip``: median of the normalized ratio over the finite rows of
  the outer 10% of the order's wavelength range at both ends, minus its
  median over the middle half (negative for the order-end dips of
  release 1);
- ``bl_depth2``: mean of (1 - bl_norm)^2 over the finite rows, a measure of
  how deep and sharp the BL lines are (lines smeared by a wavelength
  misregistration between the summed fibers lower it).

Usage
-----
python3 compare_figure_data.py CSV_A CSV_B OUT_CSV

Parameters
----------
CSV_A, CSV_B : str
    fig_full_spectrum_blue_red_data.csv of the two versions (labeled "A" and
    "B").
OUT_CSV : str
    Output table.

Returns
-------
None
    Writes OUT_CSV (columns arm, order_m, then each statistic for A and B)
    and prints the per-arm medians of the statistics and of their B/A ratios.
"""
import csv
import sys
from collections import defaultdict
import numpy as np


def load(path):
    """Return the drawn rows of one figure-data CSV grouped by arm and order.

    Parameters
    ----------
    path : str
        CSV file.

    Returns
    -------
    dict
        {(arm, order_m): dict of ndarray} with ``wave``, ``ratio`` and ``bl``
        (NaN for empty fields), in file order.
    """
    out = defaultdict(lambda: defaultdict(list))
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] != "row":
                continue
            d = out[(r["arm"], int(r["order_m"]))]
            d["wave"].append(float(r["wavelength_vac_A"]))
            d["ratio"].append(float(r["ratio_norm_boxcar9"]) if r["ratio_norm_boxcar9"] else np.nan)
            d["bl"].append(float(r["bl_norm"]) if r["bl_norm"] else np.nan)
    return {k: {c: np.array(v) for c, v in d.items()} for k, d in out.items()}


def stats(d):
    """Return the statistics of one order; see the module docstring.

    Parameters
    ----------
    d : dict of ndarray
        ``wave``, ``ratio`` and ``bl`` of one order.

    Returns
    -------
    dict
        ``n_rows``, ``ratio_sigma``, ``ratio_nan_frac``, ``ratio_end_dip`` and
        ``bl_depth2``.
    """
    w, r, b = d["wave"], d["ratio"], d["bl"]
    lo, hi = np.percentile(w, [25, 75])
    mid = (w >= lo) & (w <= hi) & np.isfinite(r)
    rs = 1.4826 * np.median(np.abs(r[mid] - np.median(r[mid]))) if mid.sum() > 10 else np.nan
    p10, p90 = np.percentile(w, [10, 90])
    end = ((w <= p10) | (w >= p90)) & np.isfinite(r)
    dip = np.median(r[end]) - np.median(r[mid]) if end.sum() > 10 and mid.sum() > 10 else np.nan
    fb = np.isfinite(b)
    return dict(n_rows=int(w.size), ratio_sigma=rs, ratio_nan_frac=float(np.mean(~np.isfinite(r))),
                ratio_end_dip=float(dip), bl_depth2=float(np.mean((1 - b[fb]) ** 2)) if fb.any() else np.nan)


def main(csv_a, csv_b, out_csv):
    """Tabulate and print the comparison; see the module docstring.

    Parameters
    ----------
    csv_a, csv_b : str
        Input CSVs.
    out_csv : str
        Output CSV.
    """
    a, b = load(csv_a), load(csv_b)
    keys = sorted(set(a) & set(b), key=lambda k: (k[0], k[1]))
    names = ("n_rows", "ratio_sigma", "ratio_nan_frac", "ratio_end_dip", "bl_depth2")
    rows = []
    for k in keys:
        sa, sb = stats(a[k]), stats(b[k])
        row = dict(arm=k[0], order_m=k[1])
        for n in names:
            row[f"{n}_A"] = sa[n]
            row[f"{n}_B"] = sb[n]
        rows.append(row)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({c: (f"{v:.5g}" if isinstance(v, float) else v) for c, v in r.items()})
    for arm in sorted({k[0] for k in keys}):
        sel = [r for r in rows if r["arm"] == arm]
        line = [f"{arm}: {len(sel)} orders"]
        for n in names[1:]:
            va = np.array([r[f"{n}_A"] for r in sel], float)
            vb = np.array([r[f"{n}_B"] for r in sel], float)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.nanmedian(vb / va)
            line.append(f"{n} median A {np.nanmedian(va):.4g}, B {np.nanmedian(vb):.4g}, median B/A {ratio:.3f}")
        print("; ".join(line))
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
