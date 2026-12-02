#!/usr/bin/env python3
"""Read raw PEPSI frames into trimmed, bias-subtracted detector images.

The raw image extension of a PEPSI frame holds 16 amplifiers, 8 across and 2
high. Each amplifier has 1320 x 5280 image pixels plus 50 overscan columns and
50 overscan rows (AMPSEC/IMASEC in the primary header). This module removes
the overscan, subtracts each amplifier's bias row by row from the median of
its overscan columns (smoothed over 101 rows), reassembles the 10560 x 10560
detector, keeps the illuminated rows (TRIMSEC rows 1501-9600), and masks the
bad columns listed in BCOL1-4. Rows of the returned image run along the
dispersion; columns run across the orders.
"""
import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

ROW0, ROW1 = 1500, 9600          # 0-based illuminated rows of the trimmed detector (TRIMSEC rows 1501-9600)
NROW, NCOL = ROW1 - ROW0, 10560
GAIN = 2.28                      # e-/ADU (header GAIN1-16 agree to 0.2%)
READ_NOISE_ADU = 1.30            # rms of the overscan in ADU, measured on pepsir.20261130.001 amplifier 1


def raw_to_trimmed_col(col):
    """Convert a 1-based raw column to a 0-based trimmed detector column.

    Parameters
    ----------
    col : int
        Raw column, 1-based, as in the BCOLn header cards.

    Returns
    -------
    int or None
        Trimmed column, 0-based; None if col falls in an overscan strip.
    """
    k, off = divmod(col - 1, 1370)
    return 1320 * k + off if off < 1320 else None


def load_trimmed(path, crop=True):
    """Return the bias-subtracted detector image of one raw frame and its header.

    Parameters
    ----------
    path : str
        Raw PEPSI frame (``pepsi[br].*.fits.gz``).
    crop : bool, default True
        Keep only the illuminated rows ROW0:ROW1; otherwise return all 10560 rows.

    Returns
    -------
    img : ndarray, shape (n, 10560), float32
        Image in ADU, bias subtracted, bad columns set to NaN; n is 8100 when
        cropped and 10560 otherwise.
    hdr : astropy.io.fits.Header
        Primary header.
    """
    with fits.open(path) as hl:
        raw = hl[1].data.astype(np.float32)
        hdr = hl[0].header
    img = np.empty((10560, 10560), np.float32)
    for k in range(8):
        c0 = 1370 * k
        for half, (r0, r1, t0) in enumerate(((0, 5280, 0), (5380, 10660, 5280))):
            ovs = np.median(raw[r0:r1, c0 + 1325:c0 + 1368], axis=1)
            ovs = median_filter(ovs, size=101, mode="nearest")
            img[t0:t0 + 5280, 1320 * k:1320 * (k + 1)] = raw[r0:r1, c0:c0 + 1320] - ovs[:, None]
    for n in range(1, 5):
        card = hdr.get(f"BCOL{n}")
        if card:
            c = int(card.strip("[]").split(":")[0])
            tc = raw_to_trimmed_col(c)
            if tc is not None:
                img[:, tc] = np.nan
    if crop:
        img = img[ROW0:ROW1]
    return img, hdr


def master(paths):
    """Return the median of several frames in ADU/s and the mean exposure time.

    Parameters
    ----------
    paths : list of str
        Raw frames taken with the same setup.

    Returns
    -------
    med : ndarray, shape (8100, 10560), float32
        Pixel-wise median of the bias-subtracted, cropped frames divided by EXPTIME.
    exptime : float
        Mean EXPTIME of the inputs in s.
    """
    stack, ts = [], []
    for p in paths:
        im, h = load_trimmed(p)
        stack.append(im / float(h["EXPTIME"]))
        ts.append(float(h["EXPTIME"]))
    return np.median(np.stack(stack), axis=0).astype(np.float32), float(np.mean(ts))
