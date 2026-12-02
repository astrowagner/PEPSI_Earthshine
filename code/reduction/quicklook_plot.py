#!/usr/bin/env python3
"""Plot the quick-look O2 A-band order: DL and SKY, and binned DL - SKY against scaled BL.

Reads the .npz written by quicklook_earthshine.py, masks the amplifier seam
rows, bins every spectrum in blocks of NBIN detector rows, and scales BL by
the median ratio median(DL - SKY) / median(BL) so the shapes can be compared.

Usage
-----
python3 quicklook_plot.py NPZ OUT_PNG [NBIN]

Parameters
----------
NPZ : str
    File from quicklook_earthshine.py (rows, bl, dl, sky, es in ADU/s).
OUT_PNG : str
    Figure to write.
NBIN : int, default 20
    Detector rows per bin.

Returns
-------
None
    Writes OUT_PNG and prints the BL scale factor.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

z = np.load(sys.argv[1]); out = sys.argv[2]; nb = int(sys.argv[3]) if len(sys.argv) > 3 else 20
rows, bl, dl, sky, es = z["rows"], z["bl"], z["dl"], z["sky"], z["es"]
good = (rows < 5230) | (rows > 5330)
n = (rows.size // nb) * nb
def binned(a):
    """Return the mean of a in blocks of nb rows, NaN where any seam row falls in the block."""
    b = np.where(good, a, np.nan)[:n].reshape(-1, nb)
    return np.nanmean(b, axis=1) if True else None
def binned_median(a):
    """Return the median of a in blocks of nb rows (robust to cosmic rays)."""
    b = np.where(good, a, np.nan)[:n].reshape(-1, nb)
    return np.nanmedian(b, axis=1)
rb = rows[:n].reshape(-1, nb).mean(axis=1)
scale = np.nanmedian(es[good]) / np.nanmedian(bl[good])
fig, axs = plt.subplots(2, 1, figsize=(13, 8.5))
ax = axs[0]
ax.plot(rb, binned_median(dl), lw=0.8, color="C1", label="DL (600 S)")
ax.plot(rb, binned_median(sky), lw=0.8, color="C0", label="SKY (480 S)")
ax.set_ylabel("ADU/S (Order Sum)"); ax.set_xlabel("Detector Row Along Dispersion (Pixel)")
ax.set_title(f"Quick Look, O2 A-Band Order (CD6): DL And SKY, Median In {nb}-Row Bins")
ax.legend(fontsize=9)
ax = axs[1]
ax.plot(rb, binned_median(bl) * scale, lw=0.9, color="0.35", label=f"BL x {scale:.2e} (Moonshine, Scaled)")
ax.plot(rb, binned_median(es), lw=0.9, color="k", label="DL - SKY (Earthshine)")
ax.axhline(0, color="0.7", lw=0.6)
ax.set_ylabel("ADU/S (Order Sum)"); ax.set_xlabel("Detector Row Along Dispersion (Pixel)")
ax.set_title("Earthshine (DL - SKY) Against Scaled Moonshine; No Flat, No Wavelength Solution, No Scattered-Light Fit")
ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(out, dpi=95)
print("BL scale factor (median DL-SKY / median BL): %.3e" % scale)
