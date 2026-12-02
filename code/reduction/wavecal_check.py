#!/usr/bin/env python3
"""Check a PEPSI ThAr wavelength solution three independent ways.

1. Group lags: for every order the row lag L at which each fiber group
   reaches the seed group's wavelength at row 4050 (lambda_g(4050) =
   lambda_ref(4050 + L)), from the final polynomials. The groups sit at fixed
   positions along the slit, so L should vary smoothly with order; the rms
   about a quadratic in order index is reported in rows and m/s.
2. Order overlaps: adjacent orders share a few Angstrom at their ends, where
   the polynomials are least constrained. In the bright-limb solar spectrum
   of both orders (continuum-normalized by a running 99th-percentile
   envelope, EDGE rows dropped at each order end), absorption lines deeper
   than 0.08 are centroided (parabola through 7 rows) and matched between the
   orders within 0.03 Angstrom; the median velocity difference should be 0.
3. Line residuals: ThAr residuals (m/s) of the fitted lines against row, per
   order, plotted for the seed group.

Usage
-----
python3 wavecal_check.py ARM BL_NPZ OUTPNG

Parameters
----------
ARM : str
    "r" or "b".
BL_NPZ : str
    Extracted bright-limb frame used for the overlap test.
OUTPNG : str
    Output plot path (residuals and overlap velocities).

Returns
-------
None
    Prints the lag table and overlap velocities and writes OUTPNG.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import percentile_filter
from scipy.signal import find_peaks

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import wavecal as W  # noqa: E402

Y0 = 4050.0
C_KMS = 299792.458
NROW = 8100
EDGE = 150


def lam(c, rows):
    """Return wavelength (Angstrom) of polynomial c at the given rows.

    Parameters
    ----------
    c : ndarray, shape (4,)
        np.polyval coefficients of ln(lambda) in t = (row - 4050) / 4050.
    rows : ndarray
        Rows.

    Returns
    -------
    ndarray
        Wavelengths in Angstrom.
    """
    return np.exp(np.polyval(c, (np.asarray(rows, float) - Y0) / Y0))


def row_of(c, lnl, guess=Y0):
    """Return the row where polynomial c reaches ln(lambda) = lnl (Newton iteration).

    Parameters
    ----------
    c : ndarray, shape (4,)
        np.polyval coefficients of ln(lambda) in t.
    lnl : float
        Target ln(lambda / Angstrom).
    guess : float, default 4050
        Starting row.

    Returns
    -------
    float
        Row.
    """
    t = (guess - Y0) / Y0
    dc = np.polyder(c)
    for _ in range(30):
        t -= (np.polyval(c, t) - lnl) / np.polyval(dc, t)
    return t * Y0 + Y0


def norm(f, edge=EDGE):
    """Return a spectrum divided by its running 99th-percentile envelope.

    Parameters
    ----------
    f : ndarray, shape (n,)
        Spectrum; n rows.
    edge : int, default EDGE
        Rows set to NaN at each end (the flux falls off there).

    Returns
    -------
    ndarray, shape (n,)
        Normalized spectrum (NaN at the ends and where the envelope is not
        positive).
    """
    f = np.nan_to_num(f)
    env = percentile_filter(f, 99, size=301, mode="nearest")
    out = np.where(env > 0, f / np.where(env > 0, env, 1), np.nan)
    out[:edge] = np.nan
    out[-edge:] = np.nan
    return out


def solar_lines(fn, c, lo, hi, prom=0.08):
    """Return wavelengths of absorption-line centers in a normalized spectrum.

    Parameters
    ----------
    fn : ndarray, shape (n,)
        Continuum-normalized spectrum; n rows.
    c : ndarray, shape (4,)
        np.polyval coefficients of ln(lambda) in t for this order and group.
    lo, hi : float
        Wavelength window, Angstrom.
    prom : float, default 0.08
        Smallest line depth (prominence) kept.

    Returns
    -------
    ndarray
        Sorted line-center wavelengths (Angstrom): least-squares parabola
        through the 7 rows around each minimum.
    """
    rows = np.arange(fn.size)
    w = lam(c, rows)
    f = np.nan_to_num(fn, nan=1.0)
    pk, _ = find_peaks(-f, prominence=prom, distance=8)
    out = []
    for p in pk:
        if p < 4 or p > fn.size - 5 or not np.all(np.isfinite(fn[p - 3:p + 4])) or not (lo < w[p] < hi):
            continue
        a, b, _c = np.polyfit(np.arange(-3, 4), fn[p - 3:p + 4], 2)
        if a <= 0:
            continue
        x = -b / (2 * a)
        if abs(x) < 2:
            out.append(np.interp(p + x, rows, w))
    return np.sort(np.array(out))


def main(arm, bl, outpng):
    """Run the three checks; see the module docstring.

    Parameters
    ----------
    arm : str
        "r" or "b".
    bl : str
        Extracted bright-limb frame.
    outpng : str
        Output plot path.
    """
    z = np.load(f"work/wavecal_{arm}.npz")
    coef, flag, m = z["coef"], z["flag"], z["m"]
    sg = int(z["seed_group"])
    valid = [o for o in range(coef.shape[0]) if m[o] > 0]

    print("1. group lags (rows) from the final polynomials; flag t = transferred, * = refined after transfer")
    lags = np.full((coef.shape[0], 4), np.nan)
    for o in valid:
        lnl = np.polyval(coef[o, sg], 0.0)
        for g in range(4):
            if flag[o, g] >= 0:
                lags[o, g] = Y0 - row_of(coef[o, g], lnl)
    for g in range(4):
        if g == sg:
            continue
        own = [o for o in valid if flag[o, g] == 0]
        p = np.polyfit(own, lags[own, g], 2)
        res = lags[own, g] - np.polyval(p, own)
        d = np.abs(coef[own, sg, 2]) / Y0
        print(f"   group {g}: own solutions in {len(own)} orders, lag rms about a quadratic {np.std(res):.2f} rows "
              f"= {np.std(res * d) * C_KMS * 1000:.0f} m/s; worst {own[int(np.argmax(np.abs(res)))]}: {res[np.argmax(np.abs(res))]:+.2f} rows")

    print("2. velocity offset between adjacent orders in their overlap (bright-limb solar lines, every group):")
    print("   median over lines matched within 0.03 A; (n lines, rms m/s)")
    s = np.load(bl)["spec"]
    rows = np.arange(NROW)
    vel = np.full((coef.shape[0], 4), np.nan)
    for g in range(4):
        out = []
        for o in valid[:-1]:
            o2 = o + 1
            if o2 not in valid or flag[o, g] < 0 or flag[o2, g] < 0:
                continue
            w1, w2 = lam(coef[o, g], rows), lam(coef[o2, g], rows)
            lo, hi = max(w1.min(), w2.min()), min(w1.max(), w2.max())
            if hi - lo < 2.0:
                continue
            l1 = solar_lines(norm(s[o, g]), coef[o, g], lo, hi)
            l2 = solar_lines(norm(s[o2, g]), coef[o2, g], lo, hi)
            if l1.size < 3 or l2.size < 3:
                continue
            j = np.clip(np.searchsorted(l2, l1), 1, l2.size - 1)
            near = np.where(np.abs(l2[j] - l1) < np.abs(l2[j - 1] - l1), l2[j], l2[j - 1])
            ok = np.abs(near - l1) < 0.03
            if ok.sum() < 3:
                continue
            dv = (near[ok] - l1[ok]) / l1[ok] * C_KMS * 1000.0
            vel[o, g] = np.median(dv)
            out.append(f"{o}/{o2}: {vel[o, g]:+.0f} ({ok.sum()}, {1.4826 * np.median(np.abs(dv - np.median(dv))):.0f})")
        print(f"   group {g}: " + "; ".join(out))
    allv = vel[np.isfinite(vel)]
    print(f"   all overlaps: median {np.median(allv):+.0f} m/s, rms {np.std(allv):.0f} m/s, n = {allv.size}")

    lw, _ = W.read_list(*{"r": (7300.0, 9200.0), "b": (4740.0, 5500.0)}[arm], amp_min=20)
    th = np.load(f"work/extract/{'pepsir' if arm == 'r' else 'pepsib'}.20261130.019.npz")["spec"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    cmap = plt.get_cmap("viridis")
    for k, o in enumerate(valid):
        if flag[o, sg] != 0:
            continue
        pos, amp = W.detect(th[o, sg], nmax=250)
        sel = (pos > 30) & (pos < NROW - 30)
        c, rms, n = W.refine(pos[sel], amp[sel], lw, coef[o, sg], tols=(1.0, 0.7))
        t = (pos[sel] - Y0) / Y0
        lnp = np.polyval(c, t)
        lnl = np.sort(np.log(lw))
        j = np.clip(np.searchsorted(lnl, lnp), 1, lnl.size - 1)
        near = np.where(np.abs(lnl[j] - lnp) < np.abs(lnl[j - 1] - lnp), lnl[j], lnl[j - 1])
        res = (near - lnp) * C_KMS * 1000.0
        ok = np.abs(res) < 3 * max(rms, 50.0)
        ax[0].plot(pos[sel][ok], res[ok], ".", ms=3, color=cmap(k / max(len(valid) - 1, 1)), label=f"m {m[o]}" if k % 3 == 0 else None)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_xlabel("Row (Cropped Frame)")
    ax[0].set_ylabel("ThAr Residual (m/s)")
    ax[0].set_title(f"{'Red CD6' if arm == 'r' else 'Blue CD3'} ThAr Fit Residuals, Group {sg}")
    ax[0].legend(fontsize=7, ncol=3)
    for g in range(4):
        ok = np.isfinite(vel[:, g])
        ax[1].plot(np.flatnonzero(ok) + 0.5, vel[ok, g], "o-", color=cmap(g / 3), label=f"Group {g}")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_xlabel("Order Index (Overlap Between o and o+1)")
    ax[1].set_ylabel("Velocity Offset in Overlap (m/s)")
    ax[1].set_title("Bright-Limb Spectrum: Adjacent-Order Consistency")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outpng, dpi=120)
    print(f"wrote {outpng}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
