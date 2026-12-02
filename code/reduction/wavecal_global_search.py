#!/usr/bin/env python3
"""Find the echelle dispersion law of one PEPSI arm from its ThAr frame by a global grid search.

Along every echelle order, ln(lambda) follows the same function of row (the
grating equation with an order-independent diffraction angle), offset by
-ln(m). Written as a polynomial in t = (row - 4050) / 4050,

    ln(lambda) = c0 + s c1 t - k c1^2 t^2 + s K3 c1^3 t^3,

s = +1 or -1 sets the direction of increasing wavelength, c1 > 0 the
dispersion at the detector center (d = c1 / 4050 per row), k the curvature
and K3 the cubic term. For incidence angle alpha, diffraction angle beta at the
detector center and S = sin(alpha) + sin(beta), the grating equation gives
k = (S sin(beta) + cos(beta)^2) / (2 cos(beta)^2), about 16.5 for an R4
grating (tan(theta_B) = 4) used at blaze, and K3 = 5.67 for the same case.
A linear model cannot match an R4 order: the dispersion changes by ~40% from
one end of the order to the other.

For each trial (s, c1, k) the detected ThAr lines of every order are mapped to
ln(lambda) - c0 and cross-correlated with the line list (both binned on a
common ln(lambda) grid; list lines broadened by a unit-peak Gaussian and
clipped at 1) to find each order's best c0. The trial score is the sum over
orders of the peak correlation, approximately the number of coincident lines.
The best trials are saved; each is then refined order by order with
wavecal.refine (cubic fit, shrinking match tolerance) and checked with the
echelle relation (m * lambda_center constant for integer m).

Usage
-----
python3 wavecal_global_search.py ARM THAR_NPZ GROUP [AMP_MIN]

Parameters
----------
ARM : str
    "r" or "b".
THAR_NPZ : str
    Extracted ThAr frame (pepsi_extract.py output).
GROUP : int
    Fiber group (0..3) whose ThAr spectrum is used.
AMP_MIN : float, default 100
    Lowest line-list amplitude kept.

Returns
-------
None
    Writes work/wavecal_search_<ARM>.npz with the 50 best trials (``s``,
    ``c1``, ``k``, ``score``, per-order ``c0`` and ``peak``, shape (50, o)
    for o orders) and the refinement of the best 10 (``ref_n``, ``ref_rms``,
    ``ref_coef``), and prints a summary.
"""
import sys
import numpy as np
from multiprocessing import Pool
from scipy.fft import rfft, irfft, next_fast_len

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import wavecal as W  # noqa: E402

Y0 = 4050.0
K3 = 5.67
RANGE = {"r": (7300.0, 9200.0), "b": (4740.0, 5500.0)}
BIN = 1.0e-5          # ln(lambda) bin of the coarse search (~8 rows at d = 1.3e-6)
SIG = 0.8             # Gaussian sigma of the list lines, bins
C1 = np.arange(0.8e-6, 2.0e-6, 2.4e-9) * Y0     # c1 grid, step 0.97 bin at t = 1
KGRID = np.arange(8.0, 24.01, 0.36)
NMAX = 40             # brightest detected lines per order

_G = {}


def _init(ts, hl_fft, nfft, nvalid, g0):
    """Store shared arrays in each worker process.

    Parameters
    ----------
    ts : list of ndarray
        Detected line positions per order as t = (row - 4050) / 4050.
    hl_fft : ndarray
        rfft of the broadened list histogram, length nfft // 2 + 1.
    nfft : int
        FFT length (list bins plus the widest order span, no wrap-around).
    nvalid : int
        Number of valid correlation lags (list bins).
    g0 : float
        ln(lambda / Angstrom) at the first list bin.
    """
    _G.update(ts=ts, hl=hl_fft, nfft=nfft, nvalid=nvalid, g0=g0)


def _score_c1(c1):
    """Score every (s, k) trial for one c1.

    Parameters
    ----------
    c1 : float
        Dispersion coefficient (ln(lambda) per unit t at the center).

    Returns
    -------
    list of tuple
        (score, s, c1, k, c0 per order, peak per order) for every trial.
    """
    ts, hl, nfft, nvalid = _G["ts"], _G["hl"], _G["nfft"], _G["nvalid"]
    no = len(ts)
    out = []
    for s in (1.0, -1.0):
        for k in KGRID:
            ho = np.zeros((no, nfft))
            umin = np.empty(no)
            for o, t in enumerate(ts):
                u = s * c1 * t - k * c1 ** 2 * t ** 2 + s * K3 * c1 ** 3 * t ** 3
                umin[o] = u.min()
                ho[o, np.rint((u - umin[o]) / BIN).astype(int)] = 1.0
            cc = irfft(np.conj(rfft(ho, axis=1)) * hl[None, :], n=nfft, axis=1)[:, :nvalid]
            j = np.argmax(cc, axis=1)
            pk = cc[np.arange(no), j]
            out.append((float(pk.sum()), s, c1, k, _G["g0"] + j * BIN - umin, pk))
    return out


def main(arm, thar, group, amp_min):
    """Run the search and refinement; see the module docstring.

    Parameters
    ----------
    arm : str
        "r" or "b".
    thar : str
        Extracted ThAr frame.
    group : int
        Fiber group used.
    amp_min : float
        Lowest line-list amplitude kept.
    """
    lo, hi = RANGE[arm]
    lw, la = W.read_list(lo, hi, amp_min=amp_min)
    lnl = np.log(lw)
    g0 = np.log(lo) - 0.02
    nvalid = int((np.log(hi) + 0.02 - g0) / BIN) + 1
    span = int((2 * C1.max() + KGRID.max() * C1.max() ** 2 + 2 * K3 * C1.max() ** 3) / BIN) + 4
    nfft = next_fast_len(nvalid + span)
    x = np.arange(-int(4 * SIG) - 1, int(4 * SIG) + 2)
    hl = np.zeros(nfft)
    for i in np.rint((lnl - g0) / BIN).astype(int):
        hl[i + x] = np.maximum(hl[i + x], np.exp(-0.5 * (x / SIG) ** 2))
    hl_fft = rfft(hl)

    z = np.load(thar)
    spec = z["spec"][:, group]
    orders = [o for o in range(spec.shape[0]) if np.isfinite(spec[o]).sum() > 4000 and z["nslice"][o, group] > 0]
    ts, pos_all, amp_all = [], [], []
    for o in orders:
        pos, amp = W.detect(spec[o], nmax=250)
        sel = (pos > 50) & (pos < spec.shape[1] - 50)
        pos, amp = pos[sel], amp[sel]
        pos_all.append(pos); amp_all.append(amp)
        b = np.argsort(amp)[::-1][:NMAX]
        ts.append((pos[b] - Y0) / Y0)
    print(f"{arm}: {lw.size} list lines (amp >= {amp_min}) in {lo:.0f}-{hi:.0f} A; orders {orders}; "
          f"{len(C1)} x {len(KGRID)} x 2 trials", flush=True)

    with Pool(2, initializer=_init, initargs=(ts, hl_fft, nfft, nvalid, g0)) as pool:
        res = [r for chunk in pool.imap(_score_c1, C1, chunksize=8) for r in chunk]
    res.sort(key=lambda r: -r[0])
    top = res[:50]
    sc = np.array([r[0] for r in res])
    print(f"score distribution: median {np.median(sc):.1f}, 99.9th pct {np.percentile(sc, 99.9):.1f}, best {sc[0]:.1f}")
    for r in top[:10]:
        print(f"  score {r[0]:6.1f}  s {r[1]:+.0f}  d {r[2] / Y0:.4e}  k {r[3]:5.2f}  "
              f"lambda_c(A) {np.round(np.exp(r[4][[0, len(orders) // 2, -1]]), 1)}")

    ref_n = np.zeros((10, len(orders)), int); ref_rms = np.full((10, len(orders)), np.nan)
    ref_coef = np.full((10, len(orders), 4), np.nan)
    for i, r in enumerate(top[:10]):
        s, c1, k = r[1], r[2], r[3]
        for oi in range(len(orders)):
            c = np.array([s * K3 * c1 ** 3, -k * c1 ** 2, s * c1, r[4][oi]])
            c, rms, n = W.refine(pos_all[oi], amp_all[oi], lw, c, tols=(6.0, 3.0, 1.5, 0.8))
            ref_n[i, oi], ref_rms[i, oi], ref_coef[i, oi] = n, rms, c
        lc = np.exp(ref_coef[i, :, 3])
        ok = np.isfinite(lc)
        msg = ""
        if ok.sum() >= 3:
            best = None
            for m0 in range(40, 200):
                for sign in (1, -1):
                    mm = m0 + sign * np.arange(len(orders))
                    if mm.min() < 20:
                        continue
                    kk = mm[ok] * lc[ok]
                    disp = np.std(kk) / np.mean(kk)
                    if best is None or disp < best[0]:
                        best = (disp, m0, sign)
            msg = f"echelle check: m(order {orders[0]}) = {best[1]}, step {best[2]:+d}, std(m*lambda_c)/mean = {best[0]:.2e}"
        print(f"trial {i}: matched lines per order {ref_n[i].tolist()}; median rms {np.nanmedian(ref_rms[i]):.0f} m/s; {msg}", flush=True)

    np.savez(f"work/wavecal_search_{arm}.npz", orders=np.array(orders), group=group, amp_min=amp_min,
             s=np.array([r[1] for r in top]), c1=np.array([r[2] for r in top]),
             k=np.array([r[3] for r in top]), score=np.array([r[0] for r in top]),
             c0=np.array([r[4] for r in top]), peak=np.array([r[5] for r in top]),
             ref_n=ref_n, ref_rms=ref_rms, ref_coef=ref_coef)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 100.0)
