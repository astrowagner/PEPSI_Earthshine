#!/usr/bin/env python3
"""Extract every traced slice of a PEPSI frame and combine the slices of each order.

For one raw frame this subtracts the bias (pepsi_io.load_trimmed) and a smooth
scattered-light background measured between the orders, then sums each slice
in a boxcar of +/- HW px (fractional edge pixels) around its trace. With the
~19 px slice spacing the boxcars tile each order, so the sum over slices is
the order's total flux. Cosmic rays and bad pixels are rejected across the seven slices of a fiber
group: at each row the group flux is the median over slices of flux/share
(shares from the frame itself, median over blocks of 200 rows), and a slice
that departs from its share of it by more than CLIP sigma (variance from the
expected counts and read noise) and by more than 25% is replaced by its share.
This replacement is applied only to exposures of at least CR_MIN_EXPTIME (60 s;
FAR, DL and SKY). In the bright short exposures (15 s BL, ThAr, etalon) it
fired on 2-8% of slice-rows, mostly in absorption- and emission-line cores
where the 25% threshold is small, and distorted the line profiles: with it,
the blue F3 BL template was offset by about -200 m/s from the faint frames
(diag_cr_blue.py). Cosmic rays in 15 s are rare compared with the signal.
Set ES_NO_CR=1 to skip the replacement for every frame. The 28 slices of an order form
four fiber groups of seven (slots 7g..7g+6; where work/slice_groups_<arm>.npz
exists, its ThAr-based assignment replaces slot // 7, moving or dropping
slices that belong to another fiber or mix two); each group's spectra sit at a
different zero point along the dispersion (offsets of ~70 rows per group),
so groups are kept separate. Within a group, slices are first shifted by the
staircase offsets (``intra``) in work/slice_shifts_<arm>.npz so that they
align with the group's middle slot, then combined. Fluxes are ADU/s (bias and
background subtracted, divided by EXPTIME); no flat field is applied.

Usage
-----
python3 pepsi_extract.py ARM OUTDIR FILE [FILE ...]

Parameters
----------
ARM : str
    "r" or "b"; selects work/traces_<ARM>.npz.
OUTDIR : str
    Directory for the outputs.
FILE : str
    Raw frames of that arm.

Returns
-------
None
    Writes OUTDIR/<frame>.npz per frame with ``spec``/``spec_var`` (per order
    and fiber group, shape (o, 4, n), ADU/s and (ADU/s)^2; o orders, n = 8100
    cropped rows, NaN where a group has no slices or no valid rows),
    ``nslice`` (slices per order and group, shape (o, 4)), ``ncr`` (rejected
    slice-rows, shape (o, 4); 0 for exposures shorter than CR_MIN_EXPTIME)
    and, with ES_SAVE_SLICES=1, the unshifted per-slice ``flux`` and ``var``
    (shape (s, n)) with their ``order`` and ``slot``; in that mode the group
    map is not applied and ``bg`` (median background per order, ADU/s
    per pixel), plus header values ``exptime``, ``mjd_mid``, ``object``,
    ``airmass``, ``ra2000``, ``de2000``, ``lbtra``, ``lbtde``, ``imagetyp``,
    ``crosdis`` and ``fiber``.
"""
import os
import sys
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pepsi_io import load_trimmed, GAIN, READ_NOISE_ADU, NROW

HW, CLIP, BG_BLOCK, BG_MASK = 9.5, 6.0, 50, 11.0
NO_CR = os.environ.get("ES_NO_CR", "0") == "1"   # diagnostic switch: ES_NO_CR=1 skips the cosmic-ray replacement
CR_MIN_EXPTIME = 60.0   # s; shorter (bright) exposures are not cosmic-ray corrected, see the module docstring
SAVE_SLICES = os.environ.get("ES_SAVE_SLICES", "0") == "1"   # also save unshifted per-slice spectra (for slice_groups.py)


def centers(arm):
    """Return slice trace centers, order index and slot for every slice.

    Parameters
    ----------
    arm : str
        "r" or "b".

    Returns
    -------
    xc : ndarray, shape (s, 8100)
        Trace center column of each slice at every cropped row; s slices
        (slices whose trace fit failed are dropped).
    order, slot : ndarray of int, shape (s,)
        Order index and slicer slot of each slice.
    """
    z = np.load(f"work/traces_{arm}.npz")
    t = (np.arange(NROW) - float(z["T0"])) / float(z["TS"])
    ok = np.all(np.isfinite(z["coef"]), axis=1)
    xc = np.array([np.polyval(c, t) for c in z["coef"][ok]])
    return xc, z["order"][ok], z["group"][ok]


def background(img, xc):
    """Return a smooth scattered-light map from pixels more than BG_MASK px from every slice.

    Parameters
    ----------
    img : ndarray, shape (8100, 10560)
        Bias-subtracted image in ADU; bad pixels NaN.
    xc : ndarray, shape (s, 8100)
        Slice centers.

    Returns
    -------
    bg : ndarray, shape (8100, 10560), float32
        Background in ADU; a running median (301 px) of the unmasked pixels of
        each block of BG_BLOCK rows, linearly interpolated across masked
        columns and between blocks.
    """
    ncol = img.shape[1]
    mids, prof = [], []
    cols = np.arange(ncol)
    for r0 in range(0, img.shape[0], BG_BLOCK):
        r1 = min(r0 + BG_BLOCK, img.shape[0]); rm = (r0 + r1) // 2
        p = np.nanmedian(img[r0:r1], axis=0)
        mask = np.zeros(ncol, bool)
        for c in xc[:, rm]:
            lo, hi = int(max(c - BG_MASK, 0)), int(min(c + BG_MASK + 1, ncol))
            mask[lo:hi] = True
        good = ~mask & np.isfinite(p)
        sm = median_filter(np.where(good, p, np.nan)[good], size=31, mode="nearest") if good.sum() > 50 else np.zeros(1)
        prof.append(np.interp(cols, cols[good], sm) if good.sum() > 50 else np.zeros(ncol))
        mids.append(rm)
    prof = np.array(prof); mids = np.array(mids)
    rows = np.arange(img.shape[0])
    out = np.empty(img.shape, np.float32)
    j = np.clip(np.searchsorted(mids, rows) - 1, 0, len(mids) - 2)
    f = np.clip((rows - mids[j]) / (mids[j + 1] - mids[j]), 0, 1)
    for r in rows:
        out[r] = (1 - f[r]) * prof[j[r]] + f[r] * prof[j[r] + 1]
    return out


def boxcar(cum, x0, x1):
    """Return integrals of a row-wise cumulative sum between fractional column edges.

    Parameters
    ----------
    cum : ndarray, shape (8100, m + 1)
        Cumulative sum along columns with a leading zero column; cum[:, j] is
        the sum of pixels 0..j-1, and pixel j covers edge coordinates [j, j+1).
    x0, x1 : ndarray, shape (8100,)
        Lower and upper edges in edge coordinates (pixel center + 0.5).

    Returns
    -------
    ndarray, shape (8100,)
        Sum of the pixel values between the edges, with fractional end pixels.
    """
    r = np.arange(cum.shape[0])
    def at(e):
        """Return the cumulative sum along each row interpolated at fractional column e.

        Parameters
        ----------
        e : ndarray, shape (n,)
            Fractional column (boxcar edge) per row.

        Returns
        -------
        ndarray, shape (n,)
            Cumulative flux up to e, linear within the pixel.
        """
        e = np.clip(e, 0, cum.shape[1] - 1.000001)
        j = np.floor(e).astype(int)
        return cum[r, j] + (e - j) * (cum[r, j + 1] - cum[r, j])
    return at(x1) - at(x0)


def extract(path, arm, xc, order, slot, shifts=None, group=None):
    """Extract one frame; see the module docstring.

    Parameters
    ----------
    path : str
        Raw frame.
    arm : str
        "r" or "b".
    xc, order, slot : ndarray
        From centers().
    shifts : ndarray, shape (s,), or None
        Offset of each slice along the dispersion in rows; None for no shift.
    group : ndarray of int, shape (s,), or None
        Fiber group of each slice (-1 = not used); None for slot // 7.

    Returns
    -------
    dict
        Arrays and header values listed in the module docstring.
    """
    img, h = load_trimmed(path)
    t = float(h["EXPTIME"])
    bg = background(img, xc)
    sub = img - bg
    bad = ~np.isfinite(sub)
    sub[bad] = 0.0
    var = READ_NOISE_ADU ** 2 + np.clip(img - 0, 0, None) / GAIN
    var[bad] = 0.0
    cum = np.zeros((sub.shape[0], sub.shape[1] + 1)); np.cumsum(sub, axis=1, out=cum[:, 1:])
    cumv = np.zeros_like(cum); np.cumsum(var, axis=1, out=cumv[:, 1:])
    cumb = np.zeros_like(cum); np.cumsum(bad.astype(np.float64), axis=1, out=cumb[:, 1:])
    del sub, var
    ns = xc.shape[0]
    flux = np.empty((ns, NROW), np.float32); fvar = np.empty((ns, NROW), np.float32)
    for k in range(ns):
        e0, e1 = xc[k] + 0.5 - HW, xc[k] + 0.5 + HW
        f = boxcar(cum, e0, e1); v = boxcar(cumv, e0, e1); nb = boxcar(cumb, e0, e1)
        scale = (2 * HW) / np.clip(2 * HW - nb, 1.0, None)
        flux[k] = f * scale / t; fvar[k] = v * scale ** 2 / t ** 2
    del cum, cumv, cumb
    rows = np.arange(NROW, dtype=float)
    raw_slices = (flux.copy(), fvar.copy()) if SAVE_SLICES else None
    if shifts is not None:
        for k in range(ns):
            if abs(shifts[k]) > 0.01:
                src = rows + shifts[k]
                out = (src < 0) | (src > NROW - 1)
                flux[k] = np.where(out, np.nan, np.interp(src, rows, flux[k]))
                fvar[k] = np.where(out, np.nan, np.interp(src, rows, fvar[k]))
    grp = slot // 7 if group is None else group
    no = int(order.max()) + 1
    spec = np.full((no, 4, NROW), np.nan); svar = np.full((no, 4, NROW), np.nan)
    nsl = np.zeros((no, 4), int); ncr = np.zeros((no, 4), int); bgo = np.zeros(no)
    for o in range(no):
        idx_o = np.flatnonzero(order == o)
        if idx_o.size == 0:
            continue
        mid = int(np.median(xc[idx_o, NROW // 2]))
        bgo[o] = float(np.nanmedian(bg[:, max(mid - 5, 0):mid + 5])) / t
        for g in range(4):
            idx = idx_o[grp[idx_o] == g]
            nsl[o, g] = idx.size
            if idx.size < 3:
                continue
            F = flux[idx].astype(np.float64); V = fvar[idx].astype(np.float64)
            valid = np.isfinite(F) & np.isfinite(V)
            F0 = np.where(valid, F, 0.0); V0 = np.where(valid, V, 0.0)
            tot = F0.sum(0)
            share = np.empty_like(F)
            for b0 in range(0, NROW, 200):
                blk = slice(b0, min(b0 + 200, NROW))
                sh = np.nanmedian(np.where(valid[:, blk], F[:, blk], np.nan) / np.where(np.abs(tot[blk]) > 0, tot[blk], np.nan), axis=1)
                share[:, blk] = np.nan_to_num(sh)[:, None]
            share /= np.clip(share.sum(0, keepdims=True), 1e-12, None)
            cover = np.where(valid, share, 0).sum(0)
            usable = valid & (share > 0.03)
            ratio = np.where(usable, F0 / np.where(share > 0.03, share, 1.0), np.nan)
            est = np.nanmedian(ratio, axis=0)
            est = np.where(np.isfinite(est), est, tot / np.clip(cover, 1e-3, None))
            expect = share * est
            vmod = (READ_NOISE_ADU ** 2 * 2 * HW + np.clip(expect * t, 0, None) / GAIN) / t ** 2
            dev = np.abs(F0 - expect)
            bad_cr = valid & (dev > CLIP * np.sqrt(vmod)) & (dev > 0.25 * np.abs(expect))
            if NO_CR or t < CR_MIN_EXPTIME:
                bad_cr = np.zeros_like(bad_cr)
            F0 = np.where(bad_cr, expect, F0)
            V0 = np.where(bad_cr, vmod, V0)
            ncr[o, g] = int(bad_cr.sum())
            ok = cover > 0.6
            spec[o, g] = np.where(ok, F0.sum(0) / np.clip(cover, 1e-3, None), np.nan)
            svar[o, g] = np.where(ok, V0.sum(0) / np.clip(cover, 1e-3, None) ** 2, np.nan)
    from astropy.time import Time
    jd = float(h.get("JD-OBS", np.nan))
    extra = dict(flux=raw_slices[0], var=raw_slices[1], order=order, slot=slot) if SAVE_SLICES else {}
    return dict(**extra, spec=spec.astype(np.float32), spec_var=svar.astype(np.float32), nslice=nsl,
                ncr=ncr, bg=bgo, exptime=t, mjd_mid=jd - 2400000.5, object=str(h.get("OBJECT", "")),
                airmass=float(h.get("AIRMASS", np.nan)), ra2000=str(h.get("RA2000", "")), de2000=str(h.get("DE2000", "")),
                lbtra=str(h.get("LBTRA", "")), lbtde=str(h.get("LBTDE", "")), imagetyp=str(h.get("IMAGETYP", "")),
                crosdis=str(h.get("CROSDIS", "")), fiber=str(h.get("FIBER", "")))


def slice_setup(arm):
    """Return the slices, their fiber groups and their offsets along the dispersion.

    Parameters
    ----------
    arm : str
        "r" or "b".

    Returns
    -------
    xc, order, slot : ndarray
        From centers().
    shifts : ndarray, shape (s,), or None
        Offsets in rows: from work/slice_groups_<arm>.npz (slice_groups.py)
        if it exists, else ``intra`` of work/slice_shifts_<arm>.npz; None if
        neither exists.
    group : ndarray of int, shape (s,)
        Fiber group per slice from work/slice_groups_<arm>.npz (-1 = not
        used), or slot // 7 if that file does not exist.
    """
    xc, order, slot = centers(arm)
    shp = f"work/slice_shifts_{arm}.npz"
    shifts = None
    if os.path.exists(shp):
        z = np.load(shp)
        assert np.array_equal(z["order"], order) and np.array_equal(z["slot"], slot), "slice list changed since the shifts were measured"
        shifts = z["intra"].astype(float).copy()
    group = slot // 7
    gp = f"work/slice_groups_{arm}.npz"
    if os.path.exists(gp) and not SAVE_SLICES:
        z = np.load(gp)
        assert np.array_equal(z["order"], order) and np.array_equal(z["slot"], slot), "slice list changed since the groups were assigned"
        group = z["group"].astype(int)
        shifts = np.where(group >= 0, z["shift"], 0.0).astype(float)
    return xc, order, slot, shifts, group


def main(arm, outdir, files):
    """Extract each file and save one .npz per frame.

    Parameters
    ----------
    arm : str
        "r" or "b".
    outdir : str
        Output directory.
    files : list of str
        Raw frames.
    """
    os.makedirs(outdir, exist_ok=True)
    xc, order, slot, shifts, group = slice_setup(arm)
    for f in files:
        name = os.path.basename(f).replace(".fits.gz", "")
        d = extract(f, arm, xc, order, slot, shifts, None if SAVE_SLICES else group)
        np.savez(os.path.join(outdir, name + ".npz"), **d)
        print(f"{name}: exptime {d['exptime']:.1f} s, CR/bad slice-rows rejected {int(d['ncr'].sum())}, "
              f"median group flux {np.nanmedian(d['spec']):.3g} ADU/s, median bg {np.nanmedian(d['bg']):.3g} ADU/s/px", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
