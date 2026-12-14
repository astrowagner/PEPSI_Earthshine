#!/usr/bin/env python3
"""Compare the SDS4PEPSI reduction of the night of 2026 Nov 30 (I. Ilyin) with ours.

Ilyin's products are, per arm, the weighted average over the five DL frames of
the ratio DL/BL (``*.dxs.dvd.avr``) and of the difference DL - BL
(``*.dxs.sub.avr``) of continuum-normalized spectra: optimal extraction, the
two telescopes combined (dxs), orders merged, air wavelengths, each frame
shifted by the radial velocity in its SSTVEL keyword. Pixels that he masked
carry Var = 0. There is no sky subtraction, so DL/BL contains the scattered
moonlight. His FITS headers record the BL used for the first DL frame only.

This script builds the same quantities from our v0.5 extraction and compares:

1. Our DL/BL: for each DL frame and order, the sum over the target fiber
   images F2 and F3 (turnbull_earthshine.es_groups) of DL over the same sum of
   BL, on the wavelengths of fiber group 0 (turnbull_earthshine.onto), with its
   variance; then the inverse-variance mean over the DL frames. The BL of a DL
   frame is, as in our reduction, the BL visits interpolated in time to the DL
   mid-time ("time-interpolated", turnbull_earthshine.load_frames); the other
   choices in BL_PAIRINGS pair each DL frame with one BL visit (nearest, next,
   previous, first, last) or with the plain or inverse-variance mean of the BL
   visits. EDGE rows at each order end are dropped.
2. Wavelength mapping, his wavelength = ours x (1 + v/c). Red arm, per order:
   the v that maximizes the correlation of the two flattened ratios (each
   divided by its running median over FLAT_A; his masked pixels and rows where
   our BL is below DEEP of its continuum left out), searched over VGRID and
   refined to FINE_STEP with a parabola. The median over orders with
   correlation > 0.3 of v minus the vacuum-to-air conversion (vac_air_kms,
   Morton 2000) is the offset v_off, applied to both arms. Then, per order of
   both arms, the further offset at which the correlation of the two flattened
   ratios peaks within +-SHARED_SEARCH, refined with a parabola, over the clean
   pixels where that order has the largest weight in the merge (step 3): the
   two reductions share the photon noise, so the correlation peaks where their
   pixels line up.
3. Our ratio, BL and DL merged onto his pixels (taken to our frame with the
   mapping of step 2): the orders that cover a pixel are combined with
   inverse-variance weights.
4. Noise. Formal S/N per pixel of DL/BL on his grid (his from Var; ours
   propagated, with linearly interpolated variances), medians in SNR_BIN_A
   bins. Our per-row variance, tested by the scatter of the frames: at clean
   rows, chi^2/(K - 1) of the K frames' flattened DL/BL about their weighted
   mean, with the DL variance alone, its median over the median of a chi^2
   distribution with K - 1 degrees of freedom divided by K - 1, per order
   (1 if the variances are right). The per-pixel noise from second
   differences, 1.4826 MAD of y_i - (y_i-1 + y_i+1)/2 over sqrt(1.5), at clean
   pixels (the pixel and both neighbors clean): his on his grid, ours for F2
   alone and F3 alone on their own rows, each over its formal noise there.
   Clean pixels: our BL at least CLEAN of its continuum (running 95th
   percentile over CONT_A), outside es_common.TELLURIC and TELLURIC_WINDOWS.
5. Telluric residuals in DL/BL (red arm): at pixels where our BL is
   LINE_DEPTH deep (unsaturated telluric lines; selected on BL, so that the
   selection does not depend on the noise of either ratio) in each window of
   DEPTH_WINDOWS, the mean depth 1 - y of the flattened ratios, his and ours,
   for each BL pairing; and the correlation of the two over the window in
   BIN_A bins.
6. The O2 A band in DL - BL (his DL/BL masks it): ours from DL and BL
   divided by the blaze (es_common.blaze, summed over F2 and F3 the same way),
   merged onto his grid, each normalized by a straight line through its
   medians in the two O2A_CONT windows, and subtracted. In the saturated cores
   (our normalized BL below CORE) no light passes the local atmosphere, so
   DL - BL there is the zero level of DL as a fraction of its continuum: the
   median for both. Then, for both, a straight line fitted to DL - BL in
   O2A_CONT is subtracted, and DL - BL is integrated over O2A; and the two
   are correlated in BIN_A bins in the band head and in the P branch. Ours
   for each BL pairing.
7. Figures: the O2 A band head in DL - BL, two H2O regions and the blue Mg b
   region in DL/BL, his and ours (time-interpolated BL, and BL of the next
   visit), with the differences; the formal S/N per pixel of both, also scaled
   by the measured over the formal noise; the per-order wavelength offsets.

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 compare_sds4pepsi.py SDS_DIR OUT_DIR

Parameters
----------
REDUCTION_ROOT : str
    v0.5 reduction folder (environment variable ES_ROOT, read by es_common.py).
SDS_DIR : str
    Folder with pepsi<arm>.20261130.003.dxs.dvd.avr and .sub.avr, arm b and r.
OUT_DIR : str
    Output folder (created if missing).

Returns
-------
None
    Writes in OUT_DIR: compare_sds4pepsi.csv (columns arm, quantity, value);
    compare_sds4pepsi_orders.csv (per order: velocities and noise tests);
    compare_sds4pepsi_bl_pairings.csv (per BL pairing and window: depths and
    correlation); compare_sds4pepsi_o2a.csv (per BL pairing: the O2 A band in
    DL - BL); compare_sds4pepsi_<arm>.npz (his and our spectra on his
    grid, with the masks); fig_compare_sds4pepsi_spectra.png and
    fig_compare_sds4pepsi_noise.png. Prints the table.
"""
import csv
import os
import sys

import numpy as np
from astropy.io import fits
from scipy.stats import chi2 as chi2_dist

import es_common as E
import turnbull_earthshine as T

C_KMS = 299792.458
EDGE = 200                                   # rows dropped at each order end
FLAT_A = 5.0                                 # running-median window for flattening, A
CONT_A = 5.0                                 # running 95th-percentile window for the BL continuum, A
DEEP = 0.3                                   # BL below this fraction of its continuum: left out
CLEAN = 0.97                                 # BL at least this fraction of its continuum: clean pixel
CORE = 0.05                                  # normalized BL below this: saturated core of the O2 A band
LINE_DEPTH = (0.05, 0.7)                     # BL depth range of the telluric line pixels
BIN_A = 0.1                                  # bins for the feature comparison and the display, A
VGRID = np.arange(-120.0, 120.001, 0.5)      # red arm: coarse velocity search, km/s
FINE_STEP = 0.02                             # fine velocity search step, km/s
SHARED_SEARCH = 1.5                          # shared-noise offset search half-width, km/s
SHARED_STEP = 0.05                           # shared-noise offset search step, km/s
SNR_BIN_A = 10.0                             # bins for the S/N display, A
TELLURIC_WINDOWS = {"r": [(7594.0, 7700.0), (8100.0, 8330.0), (8900.0, 9060.0)], "b": []}
DEPTH_WINDOWS = [(8100.0, 8330.0), (8900.0, 9060.0), (7680.0, 7700.0)]
O2A = (7594.0, 7700.0)
O2A_CONT = ((7575.0, 7590.0), (7705.0, 7720.0))
BL_PAIRINGS = ("time-interpolated", "nearest", "next", "previous", "first", "last", "mean", "inverse-variance mean")
PANELS = [("r", 7594.0, 7640.0, "O$_2$ A Band Head: DL $-$ BL", "sub"),
          ("r", 8220.0, 8260.0, "H$_2$O near 8240 $\\AA$: DL/BL", "dvd"),
          ("r", 8960.0, 9000.0, "H$_2$O near 8980 $\\AA$: DL/BL", "dvd"),
          ("b", 5165.0, 5185.0, "Blue Arm, Mg b Region: DL/BL", "dvd")]


def vac_air_kms(wave_vac):
    """Return the velocity of the vacuum-to-air conversion (Morton 2000), km/s.

    Parameters
    ----------
    wave_vac : float or ndarray
        Vacuum wavelengths, A.

    Returns
    -------
    float or ndarray
        -c (n - 1) / n, with n the refractive index of air: the velocity that
        takes a vacuum wavelength to air.
    """
    s2 = (1.0e4 / np.asarray(wave_vac, float)) ** 2
    n = 1.0 + 8.34254e-5 + 2.406147e-2 / (130.0 - s2) + 1.5998e-4 / (38.9 - s2)
    return -C_KMS * (n - 1.0) / n


def telluric_rows(w, arm):
    """Return True where a wavelength lies in a window of es_common.TELLURIC or TELLURIC_WINDOWS.

    Parameters
    ----------
    w : ndarray
        Wavelengths in our frame, A, any shape.
    arm : str
        "r" or "b".

    Returns
    -------
    ndarray of bool, same shape as w
    """
    m = np.zeros(np.shape(w), bool)
    for a, b in list(E.TELLURIC[arm]) + TELLURIC_WINDOWS[arm]:
        m |= (w >= a) & (w <= b)
    return m


def read_sds(path):
    """Read one SDS4PEPSI spectrum (DataVector table) and its header.

    Parameters
    ----------
    path : str
        FITS file with columns Arg (wavelength, A), Fun, Var and Mask.

    Returns
    -------
    dict
        ``w``, ``f``, ``v`` (ndarray, shape (k,), with k the number of pixels),
        ``valid`` (bool, shape (k,): Var > 0 and Mask false) and ``header``.
    """
    with fits.open(path) as hl:
        d = hl[1].data
        v = np.asarray(d["Var"], float)
        return dict(w=np.asarray(d["Arg"], float), f=np.asarray(d["Fun"], float), v=v,
                    valid=(v > 0) & ~np.asarray(d["Mask"], bool), header=hl[0].header.copy())


def running_stat(y, width, q=50.0):
    """Return the running percentile q of y over width samples, ignoring NaN.

    Parameters
    ----------
    y : ndarray, shape (n,)
        Values, NaN allowed.
    width : int
        Window in samples (made odd).
    q : float, default 50
        Percentile.

    Returns
    -------
    ndarray, shape (n,)
        Running percentile; NaN where the window holds fewer than width/4 finite values.
    """
    width = int(width) | 1
    h = width // 2
    yp = np.pad(y, h, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(yp, width)
    nfin = np.sum(np.isfinite(win), axis=1)
    out = np.full(y.size, np.nan)
    ok = nfin >= width // 4
    out[ok] = np.nanpercentile(win[ok], q, axis=1)
    return out


def flatten(w, y, width_a=FLAT_A):
    """Return y divided by its running median over width_a.

    Parameters
    ----------
    w : ndarray, shape (n,)
        Wavelengths, A (increasing).
    y : ndarray, shape (n,)
        Spectrum, NaN allowed.
    width_a : float, default FLAT_A
        Window, A.

    Returns
    -------
    ndarray, shape (n,)
        y over its running median.
    """
    step = np.nanmedian(np.diff(w))
    return y / running_stat(y, max(int(round(width_a / step)), 5))


def continuum(w, y, width_a=CONT_A):
    """Return the running 95th percentile of y over width_a, a continuum for an absorption spectrum.

    Parameters
    ----------
    w, y : ndarray, shape (n,)
        Wavelengths (A, increasing) and spectrum, NaN allowed.
    width_a : float, default CONT_A
        Window, A.

    Returns
    -------
    ndarray, shape (n,)
        Continuum estimate.
    """
    step = np.nanmedian(np.diff(w))
    return running_stat(y, max(int(round(width_a / step)), 5), q=95.0)


def sorted_apply(fn, w, y):
    """Apply fn(w, y) to one order in increasing wavelength and return the result in row order.

    Parameters
    ----------
    fn : callable
        flatten or continuum.
    w, y : ndarray, shape (n,)
        Wavelengths (A) and values of one order.

    Returns
    -------
    ndarray, shape (n,)
    """
    o = np.argsort(w)
    out = np.full(w.size, np.nan)
    out[o] = fn(w[o], y[o])
    return out


def load_arm(arm):
    """Return the DL frames, BL visits, wavelengths, target fiber groups and order numbers of one arm.

    Parameters
    ----------
    arm : str
        "r" or "b".

    Returns
    -------
    dict
        ``frames`` (turnbull_earthshine.load_frames), ``blv`` (es_common.visits
        of BL, in time order), ``wave`` (o, 4, n): wavelengths of o orders, 4
        fiber groups and n rows, A; ``gs``: target groups; ``m`` (o,): orders.
    """
    rows = E.frame_log()
    frames, _ = T.load_frames(rows, arm)
    wc = E.wavecal(arm)
    return dict(frames=frames, blv=E.visits(rows, arm, "BL"), wave=wc["wave"], gs=T.es_groups(arm), m=np.asarray(wc["m"]))


def bl_for(pairing, fr, blv):
    """Return the BL count rates and variances paired with one DL frame.

    Parameters
    ----------
    pairing : str
        One of BL_PAIRINGS.
    fr : dict
        DL frame (turnbull_earthshine.load_frames), with its time-interpolated
        BL in ``bl`` and ``bl_var``.
    blv : list of dict
        BL visits in time order (es_common.visits).

    Returns
    -------
    flux, var : ndarray, shape (o, 4, n)
    """
    if pairing == "time-interpolated":
        return fr["bl"], fr["bl_var"]
    if pairing in ("mean", "inverse-variance mean"):
        f = np.array([v["flux"] for v in blv])
        v = np.array([v["var"] for v in blv])
        with np.errstate(invalid="ignore", divide="ignore"):
            if pairing == "mean":
                return np.nanmean(f, axis=0), np.nansum(v, axis=0) / len(blv) ** 2
            w = 1.0 / v
            return np.nansum(f * w, axis=0) / np.nansum(w, axis=0), 1.0 / np.nansum(w, axis=0)
    t = np.array([v["mjd"] for v in blv])
    j = {"nearest": int(np.argmin(np.abs(t - fr["mjd"]))),
         "next": min(int(np.searchsorted(t, fr["mjd"])), len(blv) - 1),
         "previous": max(int(np.searchsorted(t, fr["mjd"])) - 1, 0),
         "first": 0, "last": len(blv) - 1}[pairing]
    return blv[j]["flux"], blv[j]["var"]


def ratio_orders(d, pairing="time-interpolated", group=None):
    """Return our inverse-variance mean DL/BL over the DL frames per order, with the mean DL and BL.

    Parameters
    ----------
    d : dict
        load_arm output.
    pairing : str, default "time-interpolated"
        BL pairing, one of BL_PAIRINGS.
    group : int or None, default None
        None: F2 + F3 summed on the wavelengths of fiber group 0
        (turnbull_earthshine.onto); an int: that fiber group alone, on its own rows.

    Returns
    -------
    dict
        ``wave`` (o, n): wavelengths, A; ``ratio``, ``var`` (o, n): mean DL/BL
        and its variance from the DL and BL variances; ``dl``, ``bl`` (o, n):
        DL and BL count rates averaged over the frames. NaN at the EDGE rows at
        each order end and where data are missing.
    """
    frames, blv, wave, gs = d["frames"], d["blv"], d["wave"], d["gs"]
    nord, n = wave.shape[0], wave.shape[2]
    acc, wsum, bsum, dsum, cnt = (np.zeros((nord, n)) for _ in range(5))
    for fr in frames:
        b, bv = bl_for(pairing, fr, blv)
        for i in range(nord):
            if group is None:
                num, nv = T.onto(fr["dl"], wave, i, gs), T.onto(fr["dl_var"], wave, i, gs)
                den, dv = T.onto(b, wave, i, gs), T.onto(bv, wave, i, gs)
            else:
                num, nv, den, dv = fr["dl"][i, group], fr["dl_var"][i, group], b[i, group], bv[i, group]
            with np.errstate(invalid="ignore", divide="ignore"):
                r = num / den
                v = (nv + r ** 2 * dv) / den ** 2
            ok = np.isfinite(r) & np.isfinite(v) & (v > 0)
            acc[i, ok] += r[ok] / v[ok]
            wsum[i, ok] += 1.0 / v[ok]
            dsum[i, ok] += num[ok]
            bsum[i, ok] += den[ok]
            cnt[i, ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dict(ratio=np.where(wsum > 0, acc / wsum, np.nan), var=np.where(wsum > 0, 1.0 / wsum, np.nan),
                   dl=np.where(cnt > 0, dsum / cnt, np.nan), bl=np.where(cnt > 0, bsum / cnt, np.nan))
    for a in out.values():
        a[:, :EDGE] = np.nan
        a[:, n - EDGE:] = np.nan
    out["wave"] = wave[:, 0, :] if group is None else wave[:, group, :]
    return out


def clean_rows(w, bl, arm):
    """Return the clean rows of one order: BL at least CLEAN of its continuum, outside the telluric windows.

    Parameters
    ----------
    w, bl : ndarray, shape (n,)
        Wavelengths (A) and BL of one order.
    arm : str
        "r" or "b".

    Returns
    -------
    ndarray of bool, shape (n,)
    """
    cont = sorted_apply(continuum, w, bl)
    with np.errstate(invalid="ignore"):
        return (bl >= CLEAN * cont) & ~telluric_rows(w, arm)


def chi2_test(d, arm):
    """Return, per order, the frames' scatter in DL/BL over the scatter that our DL variances predict.

    Parameters
    ----------
    d : dict
        load_arm output.
    arm : str
        "r" or "b".

    Returns
    -------
    ratio : ndarray, shape (o,)
        Median over clean rows of chi^2/(K - 1) of the K frames' flattened
        DL/BL (F2 + F3, time-interpolated BL) about their weighted mean, with
        the DL variance alone, over the median of chi^2_(K-1)/(K - 1); NaN for
        orders with fewer than 100 clean rows.
    rows : ndarray of int, shape (o,)
        Clean rows used.
    """
    frames, wave, gs = d["frames"], d["wave"], d["gs"]
    nord, n = wave.shape[0], wave.shape[2]
    k = len(frames)
    expect = chi2_dist.median(k - 1) / (k - 1)
    out, nrows = np.full(nord, np.nan), np.zeros(nord, int)
    for i in range(nord):
        w0 = wave[i, 0]
        fl, fv, dens = [], [], []
        for fr in frames:
            num, nv, den = T.onto(fr["dl"], wave, i, gs), T.onto(fr["dl_var"], wave, i, gs), T.onto(fr["bl"], wave, i, gs)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = num / den
            r[:EDGE] = np.nan
            r[n - EDGE:] = np.nan
            med = sorted_apply(lambda a, b: running_stat(b, max(int(round(FLAT_A / np.nanmedian(np.diff(a)))), 5)), w0, r)
            fl.append(r / med)
            fv.append(nv / den ** 2 / med ** 2)
            dens.append(den)
        fl, fv = np.array(fl), np.array(fv)
        use = clean_rows(w0, np.nanmean(np.array(dens), axis=0), arm)
        use &= np.all(np.isfinite(fl), axis=0) & np.all(np.isfinite(fv) & (fv > 0), axis=0)
        if use.sum() < 100:
            continue
        wgt = 1.0 / fv[:, use]
        mean = np.sum(fl[:, use] * wgt, axis=0) / np.sum(wgt, axis=0)
        chi = np.sum((fl[:, use] - mean) ** 2 * wgt, axis=0) / (k - 1)
        out[i], nrows[i] = np.median(chi) / expect, use.sum()
    return out, nrows


def second_diff_noise(y, use):
    """Return the per-pixel noise from second differences at the pixels where use holds for the pixel and both neighbors.

    Parameters
    ----------
    y : ndarray, shape (n,)
        Values.
    use : ndarray of bool, shape (n,)
        Pixels allowed.

    Returns
    -------
    noise : float
        1.4826 MAD of y_i - (y_i-1 + y_i+1)/2 over sqrt(1.5): the noise per
        pixel for independent pixels.
    count : int
        Number of second differences used.
    """
    d = y[1:-1] - 0.5 * (y[:-2] + y[2:])
    ok = use[1:-1] & use[:-2] & use[2:] & np.isfinite(d)
    d = d[ok]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(1.5)), int(ok.sum())


def single_fiber_noise(d, arm):
    """Return, for F2 and F3 alone on their own rows, the per-row noise from second differences and the formal noise.

    Parameters
    ----------
    d : dict
        load_arm output.
    arm : str
        "r" or "b".

    Returns
    -------
    dict
        Fiber name -> (empirical, formal, count): medians over clean rows of all
        orders, as relative noise of the flattened DL/BL.
    """
    out = {}
    for g in d["gs"]:
        fib = f"F{E.FIBER_INDEX[arm].index(g) + 1}"
        r = ratio_orders(d, group=g)
        dl_, fl_ = [], []
        for i in range(r["wave"].shape[0]):
            w = r["wave"][i]
            rf = sorted_apply(flatten, w, r["ratio"][i])
            use = clean_rows(w, r["bl"][i], arm) & np.isfinite(rf)
            dd = rf[1:-1] - 0.5 * (rf[:-2] + rf[2:])
            ok = use[1:-1] & use[:-2] & use[2:] & np.isfinite(dd)
            dl_.append(dd[ok])
            fl_.append(np.sqrt(r["var"][i][1:-1][ok]) / np.abs(r["ratio"][i][1:-1][ok]))
        dd = np.concatenate(dl_)
        out[fib] = (float(1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(1.5)), float(np.median(np.concatenate(fl_))), int(dd.size))
    return out


def corr_at(v, w_o, y_o, wh, yh):
    """Return the correlation of our flattened spectrum with his shifted by v.

    Parameters
    ----------
    v : float
        Velocity, km/s (his wavelength = ours x (1 + v/c)).
    w_o, y_o : ndarray, shape (n,)
        Our wavelengths (A) and flattened ratio, NaN allowed.
    wh, yh : ndarray, shape (k,)
        His wavelengths (A, increasing) and flattened ratio at valid pixels.

    Returns
    -------
    float
        Pearson correlation over rows where both are finite; NaN if fewer than 500.
    """
    x = np.interp(w_o * (1.0 + v / C_KMS), wh, yh, left=np.nan, right=np.nan)
    ok = np.isfinite(x) & np.isfinite(y_o)
    if ok.sum() < 500:
        return np.nan
    return np.corrcoef(x[ok], y_o[ok])[0, 1]


def parabola_peak(x, c):
    """Return the position and value of the maximum of c(x), refined with a parabola through the peak and its neighbors.

    Parameters
    ----------
    x, c : ndarray, shape (k,)
        Positions (uniform steps) and values, NaN allowed.

    Returns
    -------
    xp, cp : float
        Refined position and the largest sampled value; NaN if c has no finite value.
    """
    if not np.any(np.isfinite(c)):
        return np.nan, np.nan
    j = int(np.nanargmax(c))
    xp = x[j]
    if 0 < j < x.size - 1 and np.all(np.isfinite(c[j - 1:j + 2])):
        a, b, _ = np.polyfit(x[j - 1:j + 2] - x[j], c[j - 1:j + 2], 2)
        if a < 0:
            xp = x[j] - b / (2 * a)
    return float(xp), float(c[j])


def best_velocity(w_o, y_o, wh, yh, grid):
    """Return the velocity on grid, refined, that maximizes corr_at, with the correlation there.

    Parameters
    ----------
    w_o, y_o, wh, yh : ndarray
        As in corr_at.
    grid : ndarray, shape (k,)
        Coarse velocities to search, km/s.

    Returns
    -------
    v : float
        Velocity, km/s, refined on a FINE_STEP grid with a parabola; NaN if no correlation.
    r : float
        Correlation at the fine-grid maximum.
    """
    c = np.array([corr_at(v, w_o, y_o, wh, yh) for v in grid])
    if not np.any(np.isfinite(c)):
        return np.nan, np.nan
    v0 = grid[np.nanargmax(c)]
    fine = np.arange(v0 - 1.0, v0 + 1.0 + FINE_STEP / 2, FINE_STEP)
    return parabola_peak(fine, np.array([corr_at(v, w_o, y_o, wh, yh) for v in fine]))


def shared_offset(w_his, yh, use, w_o, y_o):
    """Return the velocity offset at which our flattened ratio of one order correlates best with his at clean pixels.

    Parameters
    ----------
    w_his : ndarray, shape (k,)
        His pixels' wavelengths taken to our frame, A.
    yh : ndarray, shape (k,)
        His flattened ratio, NaN allowed.
    use : ndarray of bool, shape (k,)
        His pixels allowed (clean pixels).
    w_o, y_o : ndarray, shape (n,)
        Our wavelengths (A) and flattened ratio of one order.

    Returns
    -------
    dv : float
        Further velocity of his wavelengths relative to ours, km/s, within
        +-SHARED_SEARCH (parabola-refined); NaN for fewer than 300 pixels.
    peak : float
        Correlation at the peak.
    count : int
        Pixels used.
    """
    fin = np.isfinite(y_o) & np.isfinite(w_o)
    o = np.argsort(w_o[fin])
    wo, yo = w_o[fin][o], y_o[fin][o]
    sel = use & np.isfinite(yh) & (w_his > wo[0]) & (w_his < wo[-1])
    if sel.sum() < 300:
        return np.nan, np.nan, int(sel.sum())
    grid = np.arange(-SHARED_SEARCH, SHARED_SEARCH + SHARED_STEP / 2, SHARED_STEP)
    c = np.array([np.corrcoef(np.interp(w_his[sel] / (1.0 + dv / C_KMS), wo, yo), yh[sel])[0, 1] for dv in grid])
    dv, peak = parabola_peak(grid, c)
    return dv, peak, int(sel.sum())


def dominant_order(w_o, wave, var):
    """Return, per pixel, the index of the order with the largest inverse-variance weight there.

    Parameters
    ----------
    w_o : ndarray, shape (k,)
        His pixels' wavelengths taken to our frame, A.
    wave, var : ndarray, shape (o, n)
        Our order wavelengths (A) and variances.

    Returns
    -------
    ndarray of int, shape (k,)
        Order index; -1 where no order covers the pixel.
    """
    best, dom = np.zeros(w_o.size), np.full(w_o.size, -1)
    for i in range(wave.shape[0]):
        ok = np.isfinite(var[i]) & (var[i] > 0) & np.isfinite(wave[i])
        if ok.sum() < 100:
            continue
        o = np.argsort(wave[i, ok])
        wi, vi = wave[i, ok][o], var[i, ok][o]
        inside = (w_o >= wi[0]) & (w_o <= wi[-1])
        wt = np.zeros(w_o.size)
        wt[inside] = 1.0 / np.interp(w_o[inside], wi, vi)
        better = wt > best
        dom[better] = i
        best[better] = wt[better]
    return dom


def merge_onto(w_o, wave, vals, var):
    """Return our per-order values merged onto a set of wavelengths with inverse-variance weights.

    Parameters
    ----------
    w_o : ndarray, shape (k,)
        His pixels' wavelengths taken to our frame, A.
    wave, vals, var : ndarray, shape (o, n)
        Our order wavelengths, values and variances (the weights).

    Returns
    -------
    r, rv : ndarray, shape (k,)
        Weighted mean over the orders that cover each pixel and the inverse of
        the summed weights (the variance where vals is the quantity of var);
        NaN where no order does.
    """
    num, den = np.zeros(w_o.size), np.zeros(w_o.size)
    for i in range(wave.shape[0]):
        ok = np.isfinite(vals[i]) & np.isfinite(var[i]) & (var[i] > 0)
        if ok.sum() < 100:
            continue
        o = np.argsort(wave[i, ok])
        wi, ri, vi = wave[i, ok][o], vals[i, ok][o], var[i, ok][o]
        inside = (w_o >= wi[0]) & (w_o <= wi[-1])
        v = np.interp(w_o[inside], wi, vi)
        num[inside] += np.interp(w_o[inside], wi, ri) / v
        den[inside] += 1.0 / v
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan), np.where(den > 0, 1.0 / den, np.nan)


def binned(w, y, width):
    """Return the mean of y in bins of width (A) of w.

    Parameters
    ----------
    w, y : ndarray, shape (n,)
        Wavelengths (A) and values; call with finite values only.
    width : float
        Bin width, A.

    Returns
    -------
    wb, yb : ndarray, shape (k,)
        Bin centers and means, with k the number of bins holding at least 3 values.
    """
    idx = np.floor((w - w.min()) / width).astype(int)
    cnt = np.bincount(idx)
    keep = cnt >= 3
    return np.bincount(idx, w)[keep] / cnt[keep], np.bincount(idx, y)[keep] / cnt[keep]


def line_depths(w, hf, of, bl_depth):
    """Return the mean telluric residual depth of his and our flattened DL/BL in each of DEPTH_WINDOWS.

    Parameters
    ----------
    w : ndarray, shape (k,)
        His pixels in our frame, A.
    hf, of : ndarray, shape (k,)
        His and our flattened DL/BL, NaN where not valid.
    bl_depth : ndarray, shape (k,)
        1 - our BL over its continuum.

    Returns
    -------
    list of dict
        Per window: ``window``, ``n`` (line pixels: BL depth within
        LINE_DEPTH), ``depth_his`` and ``depth_ours`` (mean of 1 - y there),
        ``ratio`` (his over ours) and ``corr`` (of the two over the whole
        window in BIN_A bins).
    """
    out = []
    for lo, hi in DEPTH_WINDOWS:
        s = (w >= lo) & (w <= hi) & np.isfinite(hf) & np.isfinite(of)
        sel = s & (bl_depth >= LINE_DEPTH[0]) & (bl_depth <= LINE_DEPTH[1])
        _, xo = binned(w[s], of[s] - 1.0, BIN_A)
        _, xh = binned(w[s], hf[s] - 1.0, BIN_A)
        dh, do = float(np.mean(1.0 - hf[sel])), float(np.mean(1.0 - of[sel]))
        out.append(dict(window=f"{lo:.0f}-{hi:.0f}", n=int(sel.sum()), depth_his=dh, depth_ours=do, ratio=dh / do,
                        corr=float(np.corrcoef(xh, xo)[0, 1])))
    return out


def straight_norm(w, y):
    """Return y divided by the straight line through its medians in the two O2A_CONT windows.

    Parameters
    ----------
    w, y : ndarray, shape (k,)
        Wavelengths in our frame (A) and spectrum, NaN allowed.

    Returns
    -------
    ndarray, shape (k,)
    """
    pts = []
    for lo, hi in O2A_CONT:
        s = (w >= lo) & (w <= hi) & np.isfinite(y)
        pts.append((np.median(w[s]), np.median(y[s])))
    (x1, y1), (x2, y2) = pts
    return y / (y1 + (y2 - y1) * (w - x1) / (x2 - x1))


def baseline_removed(w, s):
    """Return s minus the straight line fitted to it in the two O2A_CONT windows, and the line's mean there.

    Parameters
    ----------
    w, s : ndarray, shape (k,)
        Wavelengths in our frame (A) and DL - BL, NaN allowed.

    Returns
    -------
    ndarray, shape (k,)
        s minus the line.
    float
        Mean of the line over the O2A_CONT pixels.
    """
    c = np.zeros(w.size, bool)
    for lo, hi in O2A_CONT:
        c |= (w >= lo) & (w <= hi)
    c &= np.isfinite(s)
    p = np.polyfit(w[c] - O2A[0], s[c], 1)
    return s - np.polyval(p, w - O2A[0]), float(np.mean(np.polyval(p, w[c] - O2A[0])))


def main(sds_dir, out_dir, check=None):
    """Run the comparison; see the module docstring.

    Parameters
    ----------
    sds_dir, out_dir : str
        See the module docstring.
    check : callable or None, default None
        f(fig, path), called after each figure is saved and before it is closed
        (for a layout check).

    Returns
    -------
    None
        Writes the tables, the npz files and the figures in out_dir.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    table, order_rows, pair_rows, o2_rows, res = [], [], [], [], {}
    v_off = np.nan

    def add(arm, q, v):
        """Append one row (arm, quantity, value) to the output table."""
        table.append(dict(arm=E.ARMS[arm], quantity=q, value=v))

    for arm in ("r", "b"):
        his = read_sds(os.path.join(sds_dir, f"pepsi{arm}.20261130.003.dxs.dvd.avr"))
        hsub = read_sds(os.path.join(sds_dir, f"pepsi{arm}.20261130.003.dxs.sub.avr"))
        bad = ~his["valid"]
        add(arm, "his DL/BL: pixels masked (Var = 0); their range, A (air)",
            f"{bad.sum()} of {bad.size}" + (f"; {his['w'][bad].min():.3f}-{his['w'][bad].max():.3f}" if bad.any() else ""))
        add(arm, "his DL - BL: pixels masked (Var = 0)", f"{np.sum(~hsub['valid'])} of {hsub['w'].size}")
        d = load_arm(arm)
        base = ratio_orders(d)
        wave, ratio, var, bl = base["wave"], base["ratio"], base["var"], base["bl"]
        nord, n = wave.shape
        lam = np.nanmedian(wave, axis=1)
        # 2a: red-arm velocity from the telluric residuals; v_off for both arms
        v_tell, c_tell = np.full(nord, np.nan), np.full(nord, np.nan)
        if arm == "r":
            hf0 = flatten(his["w"], np.where(his["valid"], his["f"], np.nan))
            ok = np.isfinite(hf0)
            for i in range(nord):
                cont = sorted_apply(continuum, wave[i], bl[i])
                with np.errstate(invalid="ignore"):
                    yo = np.where(bl[i] >= DEEP * cont, ratio[i], np.nan)
                v_tell[i], c_tell[i] = best_velocity(wave[i], sorted_apply(flatten, wave[i], yo), his["w"][ok], hf0[ok], VGRID)
            resid = v_tell - vac_air_kms(lam)
            good = np.isfinite(v_tell) & (c_tell > 0.3)
            v_off = float(np.median(resid[good]))
            add(arm, "velocity of his wavelengths relative to ours from the telluric residuals, minus vacuum to air, "
                     "orders with correlation > 0.3: median (adopted for both arms), min, max, km/s",
                f"{v_off:.3f}, {resid[good].min():.3f}, {resid[good].max():.3f} ({good.sum()} of {nord} orders)")
        # 3: his pixels in our frame; ours merged onto them
        w_of = his["w"] / (1.0 + (vac_air_kms(his["w"]) + v_off) / C_KMS)
        r_m, v_m = merge_onto(w_of, wave, ratio, var)
        b_m, _ = merge_onto(w_of, wave, bl, var)
        bcont = continuum(his["w"], b_m)
        with np.errstate(invalid="ignore"):
            valid = his["valid"] & np.isfinite(r_m) & np.isfinite(v_m) & np.isfinite(b_m) & (b_m >= DEEP * bcont)
            clean = valid & (b_m >= CLEAN * bcont) & ~telluric_rows(w_of, arm)
        hf = flatten(his["w"], np.where(valid, his["f"], np.nan))
        of = flatten(his["w"], np.where(valid, r_m, np.nan))
        add(arm, "pixels valid in both (his Var > 0, ours finite, our BL >= 0.3 of its continuum); clean pixels",
            f"{valid.sum()}; {clean.sum()}")
        # 2b: per-order offset from the shared noise, at the clean pixels where that order dominates the merge
        dom = dominant_order(w_of, wave, var)
        sh = np.array([shared_offset(w_of, hf, clean & (dom == i), wave[i], sorted_apply(flatten, wave[i], ratio[i]))
                       for i in range(nord)])
        okv = np.isfinite(sh[:, 0])
        add(arm, "per-order offset of his wavelengths from the adopted mapping, from the shared noise at clean pixels: "
                 "median, min, max, m/s; median peak correlation",
            f"{1e3 * np.median(sh[okv, 0]):.0f}, {1e3 * sh[okv, 0].min():.0f}, {1e3 * sh[okv, 0].max():.0f} ({okv.sum()} of {nord} orders); "
            f"{np.median(sh[okv, 1]):.3f}")
        # 4: noise
        chi, chi_n = chi2_test(d, arm)
        chi_med = float(np.nanmedian(chi))
        add(arm, "our frame-to-frame scatter of DL/BL over the scatter predicted by our DL variances (variance ratio): "
                 "median over orders, min, max; implied empirical/formal noise",
            f"{chi_med:.3f}, {np.nanmin(chi):.3f}, {np.nanmax(chi):.3f} ({np.sum(np.isfinite(chi))} orders); {np.sqrt(chi_med):.3f}")
        for fib, (emp, frm, cnt) in single_fiber_noise(d, arm).items():
            add(arm, f"our {fib} alone on its own rows, clean rows: empirical (second differences) / formal noise per row",
                f"{emp:.5f} / {frm:.5f} = {emp / frm:.3f} ({cnt} differences)")
        n_h, k_h = second_diff_noise(hf, clean)
        f_h = float(np.median(np.sqrt(his["v"][clean]) / np.abs(his["f"][clean])))
        add(arm, "his DL/BL at clean pixels: empirical (second differences) / formal noise per pixel",
            f"{n_h:.5f} / {f_h:.5f} = {n_h / f_h:.3f} ({k_h} differences)")
        sn_h = np.abs(his["f"][valid]) / np.sqrt(his["v"][valid])
        sn_o = np.abs(r_m[valid]) / np.sqrt(v_m[valid])
        wb, sh_b = binned(his["w"][valid], sn_h, SNR_BIN_A)
        _, so_b = binned(his["w"][valid], sn_o, SNR_BIN_A)
        scale_o, scale_h = 1.0 / np.sqrt(chi_med), f_h / n_h
        add(arm, "formal S/N per pixel of DL/BL on his grid, median of 10 A bins: his / ours; ratio",
            f"{np.median(sh_b):.1f} / {np.median(so_b):.1f}; {np.median(sh_b / so_b):.3f}")
        add(arm, "same, scaled by the measured over the formal noise (his by his pixel scatter, ours by our frame scatter): his / ours",
            f"{np.median(sh_b) * scale_h:.1f} / {np.median(so_b) * scale_o:.1f}")
        add(arm, "his DL - BL against his DL/BL - 1: correlation over valid pixels",
            f"{np.corrcoef(hsub['f'][valid], his['f'][valid] - 1)[0, 1]:.3f}")
        for i in range(nord):
            order_rows.append(dict(arm=E.ARMS[arm], m=int(d["m"][i]), lambda_A=f"{lam[i]:.1f}", vac_air_kms=f"{vac_air_kms(lam[i]):.3f}",
                                   v_telluric_kms=f"{v_tell[i]:.3f}", v_telluric_minus_vac_air_kms=f"{v_tell[i] - vac_air_kms(lam[i]):.3f}",
                                   corr_telluric=f"{c_tell[i]:.3f}", shared_offset_ms=f"{1e3 * sh[i, 0]:.0f}", shared_peak_corr=f"{sh[i, 1]:.3f}",
                                   shared_pixels=int(sh[i, 2]), chi2_ratio=f"{chi[i]:.3f}", chi2_rows=int(chi_n[i])))
        r = dict(w=w_of, hf=hf, of=of, wb=wb, sh=sh_b, so=so_b, scale_h=scale_h, scale_o=scale_o, lam=lam, shared=sh[:, 0])
        save = dict(wave_ours_frame=w_of, wave_his=his["w"], his_dvd=his["f"], his_var=his["v"], his_sub=hsub["f"],
                    his_valid=his["valid"], ours_dvd=r_m, ours_var=v_m, ours_bl=b_m, ours_bl_cont=bcont, valid=valid, clean=clean,
                    v_off_kms=v_off)
        # 5 and 6: telluric residuals for each BL pairing; O2 A band in DL - BL (red arm)
        if arm == "r":
            with np.errstate(invalid="ignore", divide="ignore"):
                bl_depth = 1.0 - b_m / bcont
            pair = {}
            for p in BL_PAIRINGS:
                rp = base if p == "time-interpolated" else ratio_orders(d, p)
                rpm, _ = merge_onto(w_of, wave, rp["ratio"], rp["var"])
                ofp = flatten(his["w"], np.where(valid, rpm, np.nan))
                pair[p] = (rp, ofp)
                for row in line_depths(w_of, hf, ofp, bl_depth):
                    pair_rows.append(dict(pairing=p, **{k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in row.items()}))
            blz = E.blaze(arm)
            blz_o = np.array([T.onto(blz, d["wave"], i, d["gs"]) for i in range(nord)])
            dl_b, _ = merge_onto(w_of, wave, base["dl"] / blz_o, var)
            sub_his = np.where(hsub["valid"], hsub["f"], np.nan)
            his_d, his_base = baseline_removed(w_of, sub_his)
            bl_n0 = straight_norm(w_of, merge_onto(w_of, wave, base["bl"] / blz_o, var)[0])
            inband = (w_of >= O2A[0]) & (w_of <= O2A[1])
            with np.errstate(invalid="ignore"):
                core = inband & (bl_n0 < CORE) & np.isfinite(sub_his)
            dw = np.gradient(w_of)
            subs = {}
            for p in BL_PAIRINGS:
                bl_b, _ = merge_onto(w_of, wave, pair[p][0]["bl"] / blz_o, var)
                raw = straight_norm(w_of, dl_b) - straight_norm(w_of, bl_b)
                ours_d, ours_base = baseline_removed(w_of, raw)
                subs[p] = ours_d
                both = inband & np.isfinite(his_d) & np.isfinite(ours_d)
                row = dict(pairing=p, core_pixels=int(core.sum()), core_median_his=f"{np.median(sub_his[core]):.4f}",
                           core_median_ours=f"{np.nanmedian(raw[core]):.4f}", baseline_his=f"{his_base:.4f}", baseline_ours=f"{ours_base:.4f}",
                           integral_his_mA=f"{1e3 * np.sum(his_d[both] * dw[both]):.1f}",
                           integral_ours_mA=f"{1e3 * np.sum(ours_d[both] * dw[both]):.1f}")
                for lo, hi in ((7594.0, 7620.0), (7650.0, 7700.0)):
                    s = both & (w_of >= lo) & (w_of < hi)
                    _, xh = binned(w_of[s], his_d[s], BIN_A)
                    _, xo = binned(w_of[s], ours_d[s], BIN_A)
                    row[f"corr_{lo:.0f}_{hi:.0f}"] = f"{np.corrcoef(xh, xo)[0, 1]:.3f}"
                o2_rows.append(row)
                if p in ("time-interpolated", "next"):
                    add(arm, f"O2 A band in DL - BL, ours with BL {p}: median in the saturated cores (our BL < {CORE} of continuum), "
                             "his / ours; baseline level in the continuum windows, his / ours",
                        f"{row['core_median_his']} / {row['core_median_ours']} ({core.sum()} pixels); {his_base:.4f} / {ours_base:.4f}")
                    add(arm, f"O2 A band in DL - BL, ours with BL {p}: integral over {O2A[0]:.0f}-{O2A[1]:.0f} A after the baseline, "
                             "his / ours, mA; correlation in 0.1 A bins at 7594-7620 and 7650-7700 A",
                        f"{row['integral_his_mA']} / {row['integral_ours_mA']}; {row['corr_7594_7620']}, {row['corr_7650_7700']}")
            r.update(of_next=pair["next"][1], his_sub=his_d, sub_interp=subs["time-interpolated"], sub_next=subs["next"])
            save.update(ours_dvd_next=merge_onto(w_of, wave, pair["next"][0]["ratio"], pair["next"][0]["var"])[0],
                        his_sub_baselined=his_d, ours_sub_interp_baselined=subs["time-interpolated"], ours_sub_next_baselined=subs["next"],
                        o2a_core=core)
        np.savez(os.path.join(out_dir, f"compare_sds4pepsi_{arm}.npz"), **save)
        res[arm] = r
    for name, rows_ in (("compare_sds4pepsi.csv", table), ("compare_sds4pepsi_orders.csv", order_rows),
                        ("compare_sds4pepsi_bl_pairings.csv", pair_rows), ("compare_sds4pepsi_o2a.csv", o2_rows)):
        with open(os.path.join(out_dir, name), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows_[0].keys()))
            wr.writeheader()
            wr.writerows(rows_)
    for row in table:
        print(f"{row['arm']:4s} | {row['quantity']}: {row['value']}")
    for row in pair_rows:
        print(f"BL {row['pairing']:22s} {row['window']:>9s}: depth his {row['depth_his']}, ours {row['depth_ours']}, "
              f"ratio {row['ratio']}, corr {row['corr']} ({row['n']} px)")
    for row in o2_rows:
        print(f"O2 A DL - BL, BL {row['pairing']:22s}: cores his {row['core_median_his']}, ours {row['core_median_ours']}; "
              f"integral his {row['integral_his_mA']}, ours {row['integral_ours_mA']} mA; corr {row['corr_7594_7620']}, {row['corr_7650_7700']}")
    make_figures(res, out_dir, plt, check)


def make_figures(res, out_dir, plt, check=None):
    """Draw the spectra figure and the noise and wavelength figure.

    Parameters
    ----------
    res : dict
        Per arm ("r", "b"): ``w`` (his pixels in our frame, A), ``hf`` and
        ``of`` (his and our flattened DL/BL), ``wb``, ``sh``, ``so`` (10 A bin
        centers and the formal S/N per pixel of his and ours), ``scale_h`` and
        ``scale_o`` (measured over formal S/N), ``lam`` (order central
        wavelengths, A), ``shared`` (per-order offset, km/s); red also
        ``of_next`` (ours with the BL of the next visit), ``his_sub``,
        ``sub_interp``, ``sub_next`` (DL - BL after the baseline).
    out_dir : str
        Output folder.
    plt : module
        matplotlib.pyplot.
    check : callable or None, default None
        f(fig, path), called after saving and before closing each figure.

    Returns
    -------
    None
        Writes fig_compare_sds4pepsi_spectra.png and fig_compare_sds4pepsi_noise.png.
    """
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": True, "axes.spines.right": True,
                         "xtick.direction": "out", "ytick.direction": "out", "axes.titlelocation": "left", "axes.titleweight": "normal",
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    cmap = plt.get_cmap("viridis")
    c_his, c_int, c_next = cmap(0.0), cmap(0.42), cmap(0.72)
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 4.4), sharex="col", gridspec_kw=dict(height_ratios=[2.2, 1]))
    for j, (arm, lo, hi, title, kind) in enumerate(PANELS):
        d = res[arm]
        w = d["w"]
        if kind == "sub":
            series = [(d["his_sub"], c_his, "SDS4PEPSI (Ilyin)"), (d["sub_interp"], c_int, "Ours, BL Interpolated in Time"),
                      (d["sub_next"], c_next, "Ours, BL of the Next Visit")]
        else:
            series = [(d["hf"], c_his, "SDS4PEPSI (Ilyin)"), (d["of"], c_int, "Ours, BL Interpolated in Time")]
            if "of_next" in d:
                series.append((d["of_next"], c_next, "Ours, BL of the Next Visit"))
        s = (w >= lo) & (w <= hi)
        for y, _, _ in series:
            s &= np.isfinite(y)
        binned_series = [(binned(w[s], y[s], BIN_A), c, lab) for y, c, lab in series]
        for k in list(range(1, len(binned_series))) + [0]:          # SDS4PEPSI drawn last, on top
            (wb, yb), c, lab = binned_series[k]
            axs[0, j].plot(wb, yb, color=c, lw=0.6, label=lab, zorder=3 if k == 0 else 2)
        (wb, yh), _, _ = binned_series[0]
        for (_, yb), c, lab in binned_series[1:]:
            axs[1, j].plot(wb, yh - yb, color=c, lw=0.6)
        axs[1, j].axhline(0, color="0.5", lw=0.5)
        axs[0, j].set_title(title)
        axs[1, j].set_xlim(lo, hi)
        axs[1, j].xaxis.set_major_locator(MaxNLocator(3))
    axs[0, 0].set_ylabel("DL $-$ BL, Normalized")
    axs[0, 1].set_ylabel("DL/BL, Flattened")
    axs[1, 0].set_ylabel("SDS4PEPSI $-$ Ours")
    fig.supxlabel("Vacuum Wavelength, LBT Frame ($\\AA$)", fontsize=8)
    h, lab = axs[0, 0].get_legend_handles_labels()
    order = [lab.index(x) for x in ("SDS4PEPSI (Ilyin)", "Ours, BL Interpolated in Time", "Ours, BL of the Next Visit")]
    fig.legend([h[k] for k in order], [lab[k] for k in order], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    # Methods: fig_compare_sds4pepsi_spectra.png
    # 1. SDS4PEPSI: Ilyin's weighted averages over the five DL frames of continuum-normalized DL/BL and DL - BL (both telescopes, optimal extraction), his masked pixels left out, his air wavelengths taken to our vacuum LBT frame (vacuum-to-air conversion plus the velocity offset measured on the red-arm telluric residuals).
    # 2. Ours: v0.5 extraction, F2 + F3 summed, inverse-variance mean over the five DL frames, orders merged onto his pixels; BL either interpolated in time to each DL frame (our reduction) or taken from the BL visit that follows each DL frame.
    # 3. DL/BL panels: pixels where our BL is below 0.3 of its continuum left out of all; each spectrum divided by its 5 A running median.
    # 4. O2 A panel: our DL and BL divided by the blaze and each normalized by a straight line through its medians at 7575-7590 and 7705-7720 A, then subtracted; for all three spectra a straight line fitted to DL - BL in those windows subtracted.
    # 5. Means in 0.1 A bins; bottom row: SDS4PEPSI minus each of ours.
    path = os.path.join(out_dir, "fig_compare_sds4pepsi_spectra.png")
    fig.savefig(path)
    if check is not None:
        check(fig, path)
    plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.8))
    for j, arm in enumerate(("b", "r")):
        d = res[arm]
        a = axs[0, j]
        a.plot(d["wb"], d["sh"], "o", ms=2.5, color=c_his, label="SDS4PEPSI, Formal")
        a.plot(d["wb"], d["sh"] * d["scale_h"], "o", ms=2.5, mfc="none", mew=0.6, color=c_his,
               label="SDS4PEPSI, Scaled to Its Pixel Scatter")
        a.plot(d["wb"], d["so"], "s", ms=2.5, color=c_int, label="Ours, Formal")
        a.plot(d["wb"], d["so"] * d["scale_o"], "s", ms=2.5, mfc="none", mew=0.6, color=c_int,
               label="Ours, Scaled to Its Frame-to-Frame Scatter")
        a.set_title(f"{E.ARMS[arm]} Arm: S/N per Pixel of DL/BL")
        a.set_ylabel("S/N per Pixel (Median, 10 $\\AA$ Bins)")
        a.set_ylim(bottom=0)
        b = axs[1, j]
        ok = np.isfinite(d["shared"])
        b.plot(d["lam"][ok], 1e3 * d["shared"][ok], "s", ms=3, color="0.2")
        b.axhline(0, color="0.5", lw=0.5)
        b.set_title(f"{E.ARMS[arm]} Arm: Offset of His Wavelengths per Order")
        b.set_ylabel("Velocity Offset (m/s)")
        b.set_xlabel("Vacuum Wavelength, LBT Frame ($\\AA$)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    # Methods: fig_compare_sds4pepsi_noise.png
    # 1. Top: S/N per pixel of the five-frame DL/BL over pixels valid in both, medians in 10 A bins. Formal: Ilyin's from his variance column; ours propagated from the DL and BL variances, orders merged onto his pixels with linearly interpolated variances.
    # 2. Scaled: his S/N divided by the ratio of his pixel-to-pixel scatter (second differences at clean continuum pixels) to his formal noise; ours divided by the square root of the ratio of the scatter of our five DL frames about their mean to the scatter our DL variances predict (median chi-square per degree of freedom over its expectation, median over orders).
    # 3. Bottom: per order, the velocity offset of his wavelengths from the adopted mapping (vacuum to air plus one offset measured on the red-arm telluric residuals) at which his and our flattened DL/BL correlate best, over the clean pixels where that order carries the largest weight in the merge (the two reductions share the photon noise there); parabola-refined peak within +-1.5 km/s.
    path = os.path.join(out_dir, "fig_compare_sds4pepsi_noise.png")
    fig.savefig(path)
    if check is not None:
        check(fig, path)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
