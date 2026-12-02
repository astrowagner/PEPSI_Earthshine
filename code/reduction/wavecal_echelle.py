#!/usr/bin/env python3
"""Solve the ThAr wavelength calibration of every order and fiber group of one PEPSI arm.

Starts from the orders that wavecal_global_search.py solved securely (at least
MIN_SEED matched lines, with m * lambda_center constant across them for
integer m, which fixes the absolute order numbers m). Then walks outward one
order at a time: each new order's cubic ln(lambda) polynomial in
t = (row - 4050) / 4050 is predicted by a linear fit of the neighboring solved
orders' coefficients against order index (the zero point as its residual from
the echelle relation ln(K / m)), and corrected by a local Hough search over a
scale factor on the dispersion terms (+-1.5%) and a zero-point offset
(+-WIN rows): every pair of a detected line and a list line inside the window
votes for an offset, and the offset with the most votes (1-row bins, summed
over 3 bins) wins. The result seeds wavecal.refine (matching tolerance
shrinking from 4 to 0.7 rows, cubic fit, 3-sigma clipping). The other three
fiber groups are displaced along the dispersion; each starts from the group-0
solution shifted by the row lag that maximizes the cross-correlation of its
ThAr spectrum with group 0, corrected by the same Hough search (+-1% scale,
+-WIN rows), and is refined the same way.

Usage
-----
python3 wavecal_echelle.py ARM THAR_NPZ SEED_ORDERS [AMP_MIN]

Parameters
----------
ARM : str
    "r" or "b".
THAR_NPZ : str
    Extracted ThAr frame (pepsi_extract.py output).
SEED_ORDERS : str
    Comma-separated order indices solved by wavecal_global_search.py (best
    trial, group as used there) that seed the walk.
AMP_MIN : float, default 20
    Lowest line-list amplitude used in refine (the Hough search uses lines
    with amplitude >= 50).

Returns
-------
None
    Writes work/wavecal_<ARM>.npz with ``coef`` (shape (o, 4, 4); per order
    and group the np.polyval coefficients of ln(lambda / Angstrom, vacuum) in
    t; NaN where unsolved), ``rms_ms`` and ``nlines`` (shape (o, 4)), ``m``
    (echelle order number per order index, 0 where unknown), ``K`` (median
    m * lambda_center, Angstrom) and ``group_lag`` (shape (o, 4); row lag L
    of each group relative to the seed group, b(row) = a(row + L), after the
    Hough correction), ``flag`` (shape (o, 4): 0 solved directly, 1 refined
    after transferring the seed-group solution with the fitted lag, 2
    transferred without refinement, -1 unsolved), and prints a table.
"""
import sys
import numpy as np
from numpy.polynomial import polynomial as P
from scipy.ndimage import median_filter

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import wavecal as W  # noqa: E402

Y0 = 4050.0
C_KMS = 299792.458
RANGE = {"r": (7300.0, 9200.0), "b": (4740.0, 5500.0)}
MIN_SEED = 25
WIN = 120.0
NGOOD = 20
RMS_MAX = 400.0


def hough(pos, lnl, c, frac=0.015, nf=31, win=WIN):
    """Return the best scaled and shifted copy of a predicted ln(lambda) polynomial.

    Parameters
    ----------
    pos : ndarray
        Detected line rows.
    lnl : ndarray
        Sorted ln(lambda) of the list lines used for voting.
    c : ndarray, shape (4,)
        Predicted np.polyval coefficients of ln(lambda) in t.
    frac : float, default 0.015
        Largest fractional change of the dispersion tried; c1, c2 and c3 scale
        as f, f^2 and f^3.
    nf : int, default 31
        Number of scale factors tried.
    win : float, default WIN
        Largest zero-point offset tried, rows.

    Returns
    -------
    c_best : ndarray, shape (4,)
        Coefficients with the most votes.
    votes : float
        Votes in the winning 3-row offset bin.
    """
    t = (pos - Y0) / Y0
    best = (c, -1.0)
    for f in np.linspace(1 - frac, 1 + frac, nf):
        cf = np.array([c[0] * f ** 3, c[1] * f ** 2, c[2] * f, c[3]])
        u = np.polyval(cf, t)
        dl = np.abs(np.polyval(np.polyder(cf), t)) / Y0      # ln(lambda) per row at each line
        lo = np.searchsorted(lnl, u - win * dl)
        hi = np.searchsorted(lnl, u + win * dl)
        off = np.concatenate([(lnl[a:b] - u[i]) / dl[i] for i, (a, b) in enumerate(zip(lo, hi))] or [np.zeros(0)])
        if off.size == 0:
            continue
        h, e = np.histogram(off, bins=np.arange(-win, win + 1.0, 1.0))
        h3 = np.convolve(h, np.ones(3), mode="same")
        j = int(np.argmax(h3))
        if h3[j] > best[1]:
            dlc = np.abs(cf[2]) / Y0
            sel = np.abs(off - 0.5 * (e[j] + e[j + 1])) < 1.5
            shift = np.median(off[sel]) if sel.any() else 0.5 * (e[j] + e[j + 1])
            best = (np.array([cf[0], cf[1], cf[2], cf[3] + shift * dlc]), float(h3[j]))
    return best


def shift_poly(c, dt):
    """Return np.polyval coefficients of p(t + dt) for a cubic p given in np.polyval order.

    Parameters
    ----------
    c : ndarray, shape (4,)
        Coefficients, highest power first.
    dt : float
        Shift in t units.

    Returns
    -------
    ndarray, shape (4,)
        Coefficients of the shifted polynomial, highest power first.
    """
    a = c[::-1]                      # lowest power first
    out = np.zeros(4)
    for k, ak in enumerate(a):       # expand ak (t + dt)^k
        out[: k + 1] += ak * P.polypow([dt, 1.0], k)[: k + 1]
    return out[::-1]


def row_lag(a, b, maxlag=400):
    """Return the row lag L that best aligns b(row) with a(row + L).

    Parameters
    ----------
    a, b : ndarray, shape (n,)
        ThAr spectra of two fiber groups of one order; n rows.
    maxlag : int, default 400
        Largest lag searched, rows.

    Returns
    -------
    float
        Lag in rows, refined by a parabola through the correlation peak.
    """
    def hp(x):
        """Return the square root of the positive part of a high-passed ThAr spectrum.

        Parameters
        ----------
        x : ndarray, shape (n,)
            ThAr spectrum.

        Returns
        -------
        ndarray, shape (n,)
            sqrt(max(x - 101-row running median, 0)), which keeps the line
            pattern while damping the brightest lines.
        """
        x = np.nan_to_num(x)
        y = x - median_filter(x, 101, mode="nearest")
        return np.sqrt(np.clip(y, 0, None))
    a, b = hp(a), hp(b)
    lags = np.arange(-maxlag, maxlag + 1)
    cc = np.array([np.dot(a[max(0, L):a.size + min(0, L)], b[max(0, -L):b.size - max(0, L)]) for L in lags])
    j = int(np.argmax(cc))
    if 0 < j < cc.size - 1:
        den = cc[j - 1] - 2 * cc[j] + cc[j + 1]
        return float(lags[j] + (0.5 * (cc[j - 1] - cc[j + 1]) / den if den < 0 else 0.0))
    return float(lags[j])


def main(arm, thar, seeds, amp_min):
    """Solve all orders and groups of one arm; see the module docstring.

    Parameters
    ----------
    arm : str
        "r" or "b".
    thar : str
        Extracted ThAr frame.
    seeds : list of int
        Seed order indices.
    amp_min : float
        Lowest list amplitude used in refine.
    """
    lo, hi = RANGE[arm]
    lw, _ = W.read_list(lo, hi, amp_min=amp_min)
    lv, _ = W.read_list(lo, hi, amp_min=50)
    lnv = np.sort(np.log(lv))
    z = np.load(f"work/wavecal_search_{arm}.npz")
    sg = int(z["group"])
    srch = {int(o): z["ref_coef"][0, i] for i, o in enumerate(z["orders"])}
    th = np.load(thar)
    spec = th["spec"]
    no = spec.shape[0]
    valid = [o for o in range(no) if th["nslice"][o].min() > 0]

    det = {}
    for o in valid:
        for g in range(4):
            p, a = W.detect(spec[o, g], nmax=250)
            s = (p > 30) & (p < spec.shape[2] - 30)
            det[o, g] = (p[s], a[s])

    coef = np.full((no, 4, 4), np.nan); rms = np.full((no, 4), np.nan); nl = np.zeros((no, 4), int)
    for o in seeds:
        c, r, n = W.refine(*det[o, sg], lw, srch[o], tols=(4.0, 2.0, 1.0, 0.7))
        coef[o, sg], rms[o, sg], nl[o, sg] = c, r, n
    lc = {o: np.exp(coef[o, sg, 3]) for o in seeds}
    best = None
    for m0 in range(20, 300):
        for step in (1, -1):
            mm = {o: m0 + step * (o - seeds[0]) for o in seeds}
            kk = np.array([mm[o] * lc[o] for o in seeds])
            disp = np.std(kk) / np.mean(kk)
            if best is None or disp < best[0]:
                best = (disp, m0, step)
    disp, m0, step = best
    morder = np.array([m0 + step * (o - seeds[0]) for o in range(no)])
    K = float(np.median([morder[o] * lc[o] for o in seeds]))
    print(f"{arm}: seeds {seeds} give m = {[int(morder[o]) for o in seeds]}, K = {K:.1f} A "
          f"(rel. scatter {disp:.1e}); fitting group {sg} outward", flush=True)

    def predict(o):
        """Return the predicted polynomial of order o from its solved neighbors.

        Parameters
        ----------
        o : int
            Order index.

        Returns
        -------
        ndarray, shape (4,)
            np.polyval coefficients: each coefficient is a linear fit against
            order index over the 4 nearest solved orders (constant if only 2),
            with the zero point taken relative to ln(K / m).
        """
        done = sorted([q for q in valid if np.isfinite(coef[q, sg, 3])], key=lambda q: abs(q - o))[:4]
        x = np.array(done, float)
        y = np.array([coef[q, sg] for q in done])
        y[:, 3] -= np.log(K / morder[done])
        c = np.array([np.polyval(np.polyfit(x, y[:, j], 1 if len(done) > 2 else 0), o) for j in range(4)])
        c[3] += np.log(K / morder[o])
        return c

    todo = [o for o in valid if o not in seeds]
    while todo:
        solved = [q for q in valid if np.isfinite(coef[q, sg, 3])]
        o = min(todo, key=lambda q: min(abs(q - s) for s in solved))
        todo.remove(o)
        c_pred = predict(o)
        c_h, votes = hough(det[o, sg][0], lnv, c_pred)
        c, r, n = W.refine(*det[o, sg], lw, c_h, tols=(4.0, 2.0, 1.0, 0.7))
        ok = np.isfinite(c[3]) and n >= NGOOD and r < RMS_MAX
        print(f"  order {o:2d} (m {morder[o]}): Hough votes {votes:4.0f}, offset {(c_h[3] - c_pred[3]) / (abs(c_pred[2]) / Y0):7.1f} rows, "
              f"matched {n:3d}, rms {r:6.0f} m/s {'ok' if ok else 'FAILED'}", flush=True)
        if ok:
            coef[o, sg], rms[o, sg], nl[o, sg] = c, r, n

    lag = np.zeros((no, 4))
    for o in valid:
        if not np.isfinite(coef[o, sg, 3]):
            continue
        for g in range(4):
            if g == sg:
                continue
            L = row_lag(spec[o, sg], spec[o, g])
            lag[o, g] = L
            c0 = shift_poly(coef[o, sg], L / Y0)
            c_h, votes = hough(det[o, g][0], lnv, c0, frac=0.01, nf=21, win=WIN)
            lag[o, g] = L + (c_h[3] - c0[3]) / (abs(c0[2]) / Y0)
            c, r, n = W.refine(*det[o, g], lw, c_h, tols=(4.0, 2.0, 1.0, 0.7))
            if np.isfinite(c[3]) and n >= NGOOD and r < RMS_MAX:
                coef[o, g], rms[o, g], nl[o, g] = c, r, n

    # Groups not solved on their own: shift the seed-group solution by the lag
    # predicted from a quadratic fit of the solved lags against order index,
    # refine with a tighter start, and fall back to the shifted solution.
    flag = np.where(np.isfinite(coef[..., 3]), 0, -1)
    for g in range(4):
        if g == sg:
            continue
        have = [o for o in valid if flag[o, g] == 0]
        if len(have) < 4:
            continue
        pl = np.polyfit(have, lag[have, g], 2)
        res = lag[have, g] - np.polyval(pl, have)
        print(f"  group {g}: lag fit from {len(have)} orders, rms {np.std(res):.2f} rows")
        for o in valid:
            if flag[o, g] == 0 or not np.isfinite(coef[o, sg, 3]):
                continue
            L = float(np.polyval(pl, o))
            c0 = shift_poly(coef[o, sg], L / Y0)
            c, r, n = W.refine(*det[o, g], lw, c0, tols=(2.0, 1.0, 0.7))
            if np.isfinite(c[3]) and n >= 12 and r < RMS_MAX:
                coef[o, g], rms[o, g], nl[o, g], flag[o, g] = c, r, n, 1
            else:
                coef[o, g], rms[o, g], nl[o, g], flag[o, g] = c0, rms[o, sg], 0, 2
            lag[o, g] = L

    print(f"{'order':>5} {'m':>4} {'lambda_c(A)':>11} {'d_center':>10} | " +
          " | ".join(f"g{g}: n  rms(m/s) lag" for g in range(4)))
    for o in valid:
        row = f"{o:5d} {morder[o]:4d} {np.exp(coef[o, sg, 3]):11.3f} {coef[o, sg, 2] / Y0:10.4e} | "
        row += " | ".join(f"{nl[o, g]:6d} {rms[o, g]:6.0f} {lag[o, g]:6.1f}{'*' if flag[o, g] == 1 else ('t' if flag[o, g] == 2 else ' ')}" for g in range(4))
        print(row)
    good = flag[valid] >= 0
    print(f"order-groups: {np.sum(flag[valid] == 0)} solved directly, {np.sum(flag[valid] == 1)} refined after "
          f"lag transfer (*), {np.sum(flag[valid] == 2)} transferred without refinement (t), "
          f"{np.sum(flag[valid] == -1)} unsolved, of {len(valid) * 4}; median rms {np.nanmedian(rms[valid][flag[valid] < 2]):.0f} m/s; "
          f"median lines {int(np.median(nl[valid][good & (flag[valid] < 2)]))}")
    np.savez(f"work/wavecal_{arm}.npz", coef=coef, rms_ms=rms, nlines=nl, flag=flag,
             m=np.where([o in valid for o in range(no)], morder, 0), K=K, group_lag=lag, seed_group=sg)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(",")],
         float(sys.argv[4]) if len(sys.argv) > 4 else 20.0)
