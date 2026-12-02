#!/usr/bin/env python3
"""Make a quick-look earthshine spectrum of the O2 A-band order from raw PEPSI frames.

Trims and bias-subtracts the 16 amplifiers of each raw red-arm frame (overscan
median per amplifier), divides by EXPTIME, traces the order that holds the O2
A band in the bright-limb (BL) frame, and sums all fiber slices across the
order at each detector row, minus the median of the inter-order gaps on both
sides. The earthshine is DL - SKY in ADU/s. No flat field, no wavelength
calibration and no slice registration are applied; the x axis is the trimmed
detector row along the dispersion. For a first look only.

Usage
-----
python3 quicklook_earthshine.py BL_FILE DL_FILE SKY_FILE OUT_PNG [ORDER_COL]

Parameters
----------
BL_FILE, DL_FILE, SKY_FILE : str
    Raw PEPSI red-arm frames (``pepsir.*.fits.gz``) of the bright limb, dark
    limb and adjacent sky.
OUT_PNG : str
    Path of the figure to write.
ORDER_COL : float, default 1865
    Trimmed column of the order's center at row 6000; 1865 is the CD6 order
    with the densest line forest (O2 A band) per quicklook_find_o2_order.py.

Returns
-------
None
    Writes OUT_PNG and a NumPy file OUT_PNG with suffix ``.npz`` holding the
    extracted rows, BL, DL, SKY and DL - SKY in ADU/s.
"""
import sys
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def trimmed(path):
    """Return the trimmed, bias-subtracted image in ADU/s and the primary header.

    Parameters
    ----------
    path : str
        Raw PEPSI frame with one 10960 x 10660 image extension of 16 amplifiers
        (8 across, 2 high; 1320 x 5280 image pixels plus 50 overscan columns each).

    Returns
    -------
    img : ndarray, shape (10560, 10560)
        Image in ADU/s; rows run along the dispersion.
    hdr : astropy.io.fits.Header
        Primary header.
    """
    with fits.open(path) as hl:
        raw = hl[1].data.astype(np.float32)
        hdr = hl[0].header
    img = np.empty((10560, 10560), np.float32)
    for k in range(8):
        c0 = 1370 * k
        lo_bias = np.median(raw[100:5200, c0 + 1325:c0 + 1368])
        hi_bias = np.median(raw[5480:10560, c0 + 1325:c0 + 1368])
        img[0:5280, 1320 * k:1320 * (k + 1)] = raw[0:5280, c0:c0 + 1320] - lo_bias
        img[5280:10560, 1320 * k:1320 * (k + 1)] = raw[5380:10660, c0:c0 + 1320] - hi_bias
    return img / float(hdr["EXPTIME"]), hdr


def segments(profile, thresh):
    """Return (start, stop) column pairs where profile exceeds thresh, merging gaps under 40 px.

    Parameters
    ----------
    profile : ndarray, shape (n,)
        Cross-dispersion profile; n is the number of columns.
    thresh : float
        Threshold in the profile's units.

    Returns
    -------
    segs : list of tuple of int
        Start and stop columns of each order.
    """
    above = profile > thresh
    d = np.diff(np.r_[0, above.astype(int), 0])
    segs = list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] < 40:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [m for m in merged if m[1] - m[0] > 200]


def main(bl_file, dl_file, sky_file, out_png, order_col=1865.0):
    """Trace the O2 A-band order, extract BL, DL, SKY and plot DL - SKY.

    Parameters
    ----------
    bl_file, dl_file, sky_file : str
        Raw red-arm frames.
    out_png : str
        Output figure path.
    """
    bl, hbl = trimmed(bl_file)
    dl, hdl = trimmed(dl_file)
    sky, hsky = trimmed(sky_file)
    rows = np.arange(1600, 9500, 50)
    prof = np.median(bl[5980:6020], axis=0)
    prof = np.convolve(prof, np.ones(61) / 61, mode="same")
    segs = segments(prof, 0.3 * np.percentile(prof, 99))
    seg = min(segs, key=lambda s: abs(0.5 * (s[0] + s[1]) - float(order_col)))
    half = 0.5 * (seg[1] - seg[0])
    centers = {}
    c = 0.5 * (seg[0] + seg[1])
    for r in list(range(6000, 9500, 50)) + list(range(5950, 1550, -50)):
        if r == 5950:
            c = centers[6000]
        p = np.median(bl[r - 10:r + 10], axis=0)
        lo, hi = int(c - half - 60), int(c + half + 60)
        w = np.clip(p[lo:hi] - np.median(p[lo:hi]), 0, None)
        c = lo + np.sum(np.arange(hi - lo) * w) / np.sum(w)
        centers[r] = c
    rr = np.array(sorted(centers)); cc = np.array([centers[r] for r in rr])
    coef = np.polyfit(rr, cc, 3)
    yrows = np.arange(1600, 9500)
    xc = np.polyval(coef, yrows)
    hw = int(half + 5)
    def extract(img):
        """Return the background-subtracted boxcar sum of one frame along the order trace.

        Parameters
        ----------
        img : ndarray, shape (ny, nx)
            Bias-subtracted image in ADU/s; ny, nx are its rows and columns.

        Returns
        -------
        ndarray, shape (len(yrows),)
            Flux per row, ADU/s.
        """
        out = np.empty(yrows.size, np.float64)
        for i, (y, x) in enumerate(zip(yrows, xc)):
            x = int(round(x))
            bg = np.median(np.r_[img[y, x - hw - 70:x - hw - 15], img[y, x + hw + 15:x + hw + 70]])
            out[i] = np.sum(img[y, x - hw:x + hw + 1]) - bg * (2 * hw + 1)
        return out
    BL, DL, SKY = extract(bl), extract(dl), extract(sky)
    ES = DL - SKY
    np.savez(out_png.replace(".png", ".npz"), rows=yrows, bl=BL, dl=DL, sky=SKY, es=ES, trace_coef=coef, halfwidth=hw)
    good = (yrows < 5230) | (yrows > 5330)
    k = 25
    sm = lambda a: np.convolve(a, np.ones(k) / k, mode="same")
    fig, axs = plt.subplots(3, 1, figsize=(13, 11))
    ax = axs[0]
    ax.plot(yrows[good], BL[good] / np.nanmedian(BL[good]), lw=0.4, color="0.3", label="BL (Moonshine), Normalized")
    ax.plot(yrows[good], ES[good] / np.nanmedian(ES[good]), lw=0.4, color="C1", alpha=0.8, label="DL - SKY (Earthshine), Normalized")
    ax.set_xlabel("Detector Row Along Dispersion (Pixel)"); ax.set_ylabel("Normalized Flux")
    ax.set_ylim(0, 1.8); ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Quick Look: O2 A-Band Order, CD6 Red Arm, All Fiber Slices Summed (No Flat, No Wavelength Solution)")
    ax = axs[1]
    sl = slice(np.searchsorted(yrows, 6400), np.searchsorted(yrows, 7200))
    ax.plot(yrows[sl], BL[sl] / np.nanmedian(BL[good]), lw=0.7, color="0.3", label="BL")
    ax.plot(yrows[sl], ES[sl] / np.nanmedian(ES[good]), lw=0.7, color="C1", label="DL - SKY")
    ax.set_xlabel("Detector Row Along Dispersion (Pixel)"); ax.set_ylabel("Normalized Flux"); ax.legend(fontsize=9)
    ax.set_title("Zoom: Rows 6400-7200")
    ax = axs[2]
    ax.plot(yrows[good], DL[good], lw=0.3, color="C1", alpha=0.6, label=f"DL ({hdl['EXPTIME']:.0f} S, Mid {hdl['TIME-OBS']} Start)")
    ax.plot(yrows[good], SKY[good], lw=0.3, color="C0", alpha=0.6, label=f"SKY ({hsky['EXPTIME']:.0f} S)")
    ax.plot(yrows[good], sm(ES)[good], lw=1.0, color="k", label="DL - SKY, 25-Pixel Boxcar")
    ax.set_xlabel("Detector Row Along Dispersion (Pixel)"); ax.set_ylabel("ADU/S (Order Sum)"); ax.legend(fontsize=9)
    ax.set_title("DL, SKY And DL - SKY In ADU/S")
    fig.tight_layout(); fig.savefig(out_png, dpi=90)
    print("trace center at rows 2000/6000/9000:", [round(float(np.polyval(coef, r)), 1) for r in (2000, 6000, 9000)], "half-width", hw)
    print("median ADU/s over order: BL %.1f  DL %.2f  SKY %.2f  DL-SKY %.2f  ratio (DL-SKY)/BL %.2e" % (np.nanmedian(BL[good]), np.nanmedian(DL[good]), np.nanmedian(SKY[good]), np.nanmedian(ES[good]), np.nanmedian(ES[good]) / np.nanmedian(BL[good])))


if __name__ == "__main__":
    main(*sys.argv[1:6])
