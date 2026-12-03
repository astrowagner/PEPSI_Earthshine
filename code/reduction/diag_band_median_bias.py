#!/usr/bin/env python3
"""Measure the noise bias of median band levels in the Turnbull band ratio B(DL - SKY) / B(SKY - FAR).

The scaling f of turnbull_earthshine.py uses R = B(DL - SKY) / B(SKY - FAR),
with B(x) the sum over orders of a band level of the frame-mean spectrum x
over rows 2000-6000 outside the telluric windows (FAR airglow rows removed,
as in turnbull_earthshine.py). This script computes R per arm and fiber
image with three band levels: the median (the first per-fiber version of
turnbull_earthshine.py), the mean (adopted) and the mean after clipping
rows more than 5 sigma (1.4826 x the median absolute deviation) from the
median.

To test whether noise causes the difference between median and mean, the
high-S/N SKY - FAR is scaled to the DL - SKY level (by R from the means)
and given Gaussian noise with the variance of the frame-mean DL - SKY
(N_REAL realizations, seed SEED); the relative change of its median band sum
is the noise bias of the median at the S/N of DL - SKY, with the line
distribution of the real solar spectrum. If it matches the measured
median/mean ratio of R, the median is biased by noise and the mean is the
unbiased choice.

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 diag_band_median_bias.py OUT_CSV

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder (environment variable ES_ROOT, read by es_common.py).
OUT_CSV : str
    Output table.

Returns
-------
None
    Writes OUT_CSV (per arm and fiber image: median per-row S/N of the
    frame-mean DL - SKY, R by median, mean and clipped mean, the relative
    median/mean difference of R, and the noise bias of the median band sum
    with its rms over the realizations) and prints it.
"""
import csv
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402

SEED = 7
N_REAL = 5
CLIP_SIG = 5.0


def clipped_mean(v):
    """Return the mean of the values within CLIP_SIG robust sigma of their median.

    Parameters
    ----------
    v : ndarray, shape (k,)
        Values.

    Returns
    -------
    float
        Clipped mean (robust sigma = 1.4826 x median absolute deviation).
    """
    m = np.median(v)
    s = 1.4826 * np.median(np.abs(v - m))
    return float(np.mean(v[np.abs(v - m) < CLIP_SIG * s]))


def band_sum(x, y, g, tm, est):
    """Return the band sums of two spectra in one fiber group with a given band-level estimator.

    Parameters
    ----------
    x, y : ndarray, shape (o, 4, n)
        Spectra of o orders, 4 fiber groups and n rows.
    g : int
        Fiber group.
    tm : ndarray of bool, shape (o, 4, n)
        Telluric rows (turnbull_earthshine.telluric_mask).
    est : callable
        Band level over the rows (numpy.median, numpy.mean or clipped_mean).

    Returns
    -------
    bx, by : float
        Sums over the orders with at least 500 rows where both spectra are
        finite (rows 2000-6000 outside the telluric windows; the same rows
        for x and y).
    """
    bx = by = 0.0
    for i in range(x.shape[0]):
        xs, ys, ts = x[i, g, T.ROWS_C], y[i, g, T.ROWS_C], tm[i, g, T.ROWS_C]
        ok = np.isfinite(xs) & np.isfinite(ys) & ~ts
        if ok.sum() >= 500:
            bx += est(xs[ok]); by += est(ys[ok])
    return bx, by


def main(out_csv):
    """Compute the band ratios and the noise bias; see the module docstring.

    Parameters
    ----------
    out_csv : str
        Output table.
    """
    rng = np.random.default_rng(SEED)
    rows = E.frame_log()
    out = []
    for arm in ("b", "r"):
        frames, far = T.load_frames(rows, arm)
        ag = T.airglow_rows(far["flux"], far["var"])
        tm = T.telluric_mask(E.wavecal(arm)["wave"], arm)
        dls = np.where(ag, np.nan, np.mean([fr["dl"] - fr["sky"] for fr in frames], axis=0))
        dvar = np.sum([fr["dl_var"] + fr["sky_var"] for fr in frames], axis=0) / len(frames) ** 2
        skf = np.where(ag, np.nan, np.mean([fr["sky"] - far["flux"] for fr in frames], axis=0))
        for k, fib in enumerate(("F1", "F2", "F3", "F4")):
            g = E.FIBER_INDEX[arm][k]
            r = {name: np.divide(*band_sum(dls, skf, g, tm, est)) for name, est in
                 (("median", np.median), ("mean", np.mean), ("clipped mean", clipped_mean))}
            X = skf * r["mean"]
            sd = np.sqrt(np.where(np.isfinite(dvar) & (dvar > 0), dvar, 0.0))
            bias = [np.divide(*band_sum(X + rng.normal(0.0, 1.0, X.shape) * sd, X, g, tm, np.median)) - 1.0 for _ in range(N_REAL)]
            sn = float(np.nanmedian(dls[:, g, T.ROWS_C] / np.sqrt(dvar[:, g, T.ROWS_C])))
            out.append(dict(arm=E.ARMS[arm], fiber=fib, sn_per_row_dlsky=f"{sn:.1f}", R_median=f"{r['median']:.5f}", R_mean=f"{r['mean']:.5f}",
                            R_clipped_mean=f"{r['clipped mean']:.5f}", median_over_mean_minus_1=f"{r['median'] / r['mean'] - 1:+.4f}",
                            noise_bias_of_median=f"{np.mean(bias):+.4f}", noise_bias_rms=f"{np.std(bias):.4f}"))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for o in out:
        print(o)


if __name__ == "__main__":
    main(sys.argv[1])
