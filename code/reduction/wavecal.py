#!/usr/bin/env python3
"""Derive a ThAr wavelength solution for every order and fiber group of one PEPSI arm.

Uses the extracted ThAr frame (pepsi_extract.py output) and the PypeIt ThAr
line list (NIST + Murphy et al. wavelengths in Angstrom, taken as vacuum). For
the reference fiber group (the one with the brightest ThAr), each order's line
pattern is matched to the list by a grid search over the fractional dispersion
d = dlambda / lambda per row (both signs) and the zero point: detected line
positions and list lines are binned on a common ln(lambda) grid (2-row bins,
Gaussian-smoothed) and cross-correlated. The best match seeds an iterative fit
of ln(lambda) as a cubic polynomial in t = (row - 4050) / 4050, matching
detected lines to the nearest list line within a tolerance that shrinks from
4 to 0.6 rows, with 3-sigma clipping. The other three groups start from the
reference solution shifted by their median offset along the dispersion and are
refined the same way. Order numbers m follow from the solutions themselves:
m * lambda_center is nearly constant across an echelle, so m is the integer
that makes it most constant, which also checks the identifications.

Usage
-----
python3 wavecal.py ARM THAR_NPZ REF_GROUP

Parameters
----------
ARM : str
    "r" or "b".
THAR_NPZ : str
    Extracted ThAr frame.
REF_GROUP : int
    Fiber group used for the initial match (0..3).

Returns
-------
None
    Writes work/wavecal_<ARM>.npz with ``coef`` (shape (o, 4, 4); ln(lambda/A)
    polynomial in t, NaN where unsolved), ``rms_ms`` and ``nlines`` (shape
    (o, 4)), ``m`` (echelle order number per order index, 0 if unknown) and
    ``lam_center`` (Angstrom at row 4050 for the reference group), and prints
    a table per order.
"""
import sys
import numpy as np
from scipy.signal import find_peaks, fftconvolve
from scipy.ndimage import median_filter, gaussian_filter1d

C_MS = 299792458.0
Y0 = 4050.0
RANGES = {"r": (7380.0, 9110.0), "b": (4770.0, 5470.0)}
LINELIST = "work/linelists/ThAr_lines.dat"


def read_list(lo, hi, amp_min=20):
    """Return wavelengths (Angstrom) and amplitudes of ThAr list lines in [lo, hi].

    Parameters
    ----------
    lo, hi : float
        Wavelength range in Angstrom.
    amp_min : float, default 20
        Lowest list amplitude kept.

    Returns
    -------
    wave, amp : ndarray
        Line wavelengths and amplitudes.
    """
    w, a = [], []
    for line in open(LINELIST):
        if not line.startswith("|") or "wave" in line:
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        try:
            wl, amp = float(parts[1]), float(parts[4])
        except (ValueError, IndexError):
            continue
        if lo <= wl <= hi and amp >= amp_min:
            w.append(wl); a.append(amp)
    return np.array(w), np.array(a)


def detect(spec, nmax=250):
    """Return centroids (rows) and amplitudes of emission lines in a ThAr spectrum.

    Parameters
    ----------
    spec : ndarray, shape (n,)
        ThAr spectrum in ADU/s; n rows.
    nmax : int, default 250
        Largest number of lines returned (the brightest).

    Returns
    -------
    pos, amp : ndarray
        Parabola-refined peak rows and peak heights above the running median.
    """
    f = np.nan_to_num(spec)
    hp = f - median_filter(f, size=101, mode="nearest")
    noise = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    pk, prop = find_peaks(hp, height=8 * noise, distance=4)
    pk = pk[(pk > 3) & (pk < f.size - 4)]
    a = hp[pk]
    keep = np.argsort(a)[::-1][:nmax]
    pk, a = pk[keep], a[keep]
    y0, y1, y2 = hp[pk - 1], hp[pk], hp[pk + 1]
    den = y0 - 2 * y1 + y2
    off = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1), 0.0)
    return pk + np.clip(off, -0.5, 0.5), a


def grid_match(pos, amp, lw, la, dgrid):
    """Return (d, ln_lambda0, score) of the best linear match of detected lines to the list.

    Parameters
    ----------
    pos, amp : ndarray
        Detected line rows and heights.
    lw, la : ndarray
        List wavelengths (Angstrom) and amplitudes.
    dgrid : ndarray
        Trial fractional dispersions per row.

    Returns
    -------
    tuple
        Best d, ln(lambda) at row Y0, and the correlation score.
    """
    best = (np.nan, np.nan, -np.inf)
    lnl = np.log(lw); wl = np.sqrt(la); wo = np.sqrt(np.clip(amp, 0, None))
    for d in dgrid:
        b = 2.0 * abs(d)
        u = np.log1p(d * (pos - Y0))
        g0 = lnl.min() - 0.03
        nb = int((lnl.max() + 0.03 - g0) / b) + 1
        hl = np.zeros(nb); np.add.at(hl, ((lnl - g0) / b).astype(int), wl)
        umin = u.min()
        no = int((u.max() - umin) / b) + 1
        ho = np.zeros(no); np.add.at(ho, ((u - umin) / b).astype(int), wo)
        hl = gaussian_filter1d(hl, 1.0); ho = gaussian_filter1d(ho, 1.0)
        cc = fftconvolve(hl, ho[::-1], mode="valid")
        i = int(np.argmax(cc))
        score = cc[i] / (np.sqrt(np.sum(ho ** 2) * np.sum(hl ** 2) / nb * no) + 1e-30)
        if score > best[2]:
            best = (d, g0 + i * b - umin, score)
    return best


def refine(pos, amp, lw, coef, tols=(4.0, 2.0, 1.0, 0.6)):
    """Iteratively match lines to the list and fit ln(lambda) as a cubic in t.

    Parameters
    ----------
    pos, amp : ndarray
        Detected line rows and heights.
    lw : ndarray
        List wavelengths in Angstrom.
    coef : ndarray, shape (4,)
        Starting polynomial (np.polyval order) for ln(lambda) in t.
    tols : tuple of float
        Matching tolerances in rows, applied in turn.

    Returns
    -------
    coef : ndarray, shape (4,)
        Fitted polynomial, or NaN if fewer than 12 lines matched.
    rms_ms : float
        Fit rms in m/s.
    n : int
        Lines used in the final fit.
    """
    t = (pos - Y0) / Y0
    lnl = np.sort(np.log(lw))
    n = 0; rms = np.nan
    for tol in tols:
        lnp = np.polyval(coef, t)
        dlnl_drow = np.abs(np.polyval(np.polyder(coef), t)) / Y0
        j = np.clip(np.searchsorted(lnl, lnp), 1, lnl.size - 1)
        near = np.where(np.abs(lnl[j] - lnp) < np.abs(lnl[j - 1] - lnp), lnl[j], lnl[j - 1])
        ok = np.abs(near - lnp) < tol * dlnl_drow
        if ok.sum() < 12:
            return np.full(4, np.nan), np.nan, int(ok.sum())
        for _ in range(3):
            c = np.polyfit(t[ok], near[ok], 3)
            res = (near - np.polyval(c, t)) * C_MS
            sig = 1.4826 * np.median(np.abs(res[ok]))
            ok = ok & (np.abs(res) < max(3 * sig, 1.0))
        coef = c; n = int(ok.sum()); rms = float(np.std(res[ok]))
    return coef, rms, n


def main(arm, thar, ref_group):
    """Solve all orders and groups of one arm; see the module docstring.

    Parameters
    ----------
    arm : str
        "r" or "b".
    thar : str
        Extracted ThAr frame.
    ref_group : int
        Reference fiber group.
    """
    d = np.load(thar)
    spec = d["spec"]
    no = spec.shape[0]
    lo, hi = RANGES[arm]
    lw, la = read_list(lo, hi)
    coef = np.full((no, 4, 4), np.nan); rms = np.full((no, 4), np.nan); nl = np.zeros((no, 4), int)
    dets = {}
    for o in range(no):
        for g in range(4):
            if np.isfinite(spec[o, g]).sum() > 4000:
                dets[(o, g)] = detect(spec[o, g])
    orders = [o for o in range(no) if (o, ref_group) in dets]
    dgrid = np.r_[-np.geomspace(2.4e-6, 0.8e-6, 260), np.geomspace(0.8e-6, 2.4e-6, 260)]
    trial = {}
    mid = orders[len(orders) // 2 - 1:len(orders) // 2 + 2]
    for o in mid:
        p, a = dets[(o, ref_group)]
        trial[o] = grid_match(p, a, lw, la, dgrid)
    dbest = float(np.median([trial[o][0] for o in mid]))
    print(f"{arm}: grid search on orders {mid}: d = {[f'{trial[o][0]:.3e}' for o in mid]}, scores {[round(trial[o][2], 2) for o in mid]}")
    fine = dbest * np.linspace(0.97, 1.03, 61)
    for o in orders:
        p, a = dets[(o, ref_group)]
        dd, l0, sc = grid_match(p, a, lw, la, fine)
        c0 = np.array([0.0, 0.0, dd * Y0, l0])
        c, r_ms, n = refine(p, a, lw, c0)
        coef[o, ref_group], rms[o, ref_group], nl[o, ref_group] = c, r_ms, n
    for o in orders:
        if not np.all(np.isfinite(coef[o, ref_group])):
            continue
        for g in range(4):
            if g == ref_group or (o, g) not in dets:
                continue
            p, a = dets[(o, g)]
            pr, ar = dets[(o, ref_group)]
            best = (None, np.inf)
            for sh in np.arange(-320, 321, 1.0):
                c0 = coef[o, ref_group].copy()
                t_ref = ((pr + sh) - Y0) / Y0
                c_try = np.polyfit(((pr) - Y0) / Y0, np.polyval(c0, t_ref), 3)
                lnp = np.polyval(c_try, (p - Y0) / Y0)
                lnl = np.sort(np.log(lw))
                j = np.clip(np.searchsorted(lnl, lnp), 1, lnl.size - 1)
                dist = np.minimum(np.abs(lnl[j] - lnp), np.abs(lnl[j - 1] - lnp)) / (abs(dbest))
                cost = np.sum(np.minimum(dist, 3.0))
                if cost < best[1]:
                    best = (c_try, cost)
            c, r_ms, n = refine(p, a, lw, best[0], tols=(3.0, 1.5, 1.0, 0.6))
            coef[o, g], rms[o, g], nl[o, g] = c, r_ms, n
    lamc = np.array([np.exp(np.polyval(coef[o, ref_group], 0.0)) if np.all(np.isfinite(coef[o, ref_group])) else np.nan for o in range(no)])
    good = np.isfinite(lamc)
    mbest, spread = 0, np.inf
    m_idx = np.zeros(no, int)
    for m0 in range(40, 200):
        for sgn in (+1, -1):
            m = m0 + sgn * (np.arange(no) - np.flatnonzero(good)[0])
            if np.any(m[good] <= 0):
                continue
            k = m[good] * lamc[good]
            s = np.std(k) / np.mean(k)
            if s < spread:
                spread, mbest, m_idx = s, m0, m.copy()
    np.savez(f"work/wavecal_{arm}.npz", coef=coef, rms_ms=rms, nlines=nl, m=np.where(good, m_idx, 0), lam_center=lamc, ref_group=ref_group, Y0=Y0)
    print(f"{arm}: m*lambda_c relative scatter {spread:.2e} with m = {m_idx[good].tolist()}")
    for o in range(no):
        if good[o]:
            print(f"  order {o:2d} m={m_idx[o]:3d} lambda_c={lamc[o]:8.2f} A  rms(m/s) by group {np.round(rms[o], 0).tolist()}  lines {nl[o].tolist()}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
