#!/usr/bin/env python3
"""Build the PEPSI master flats of one arm and extract them into blaze functions.

The D100 "traces" frames (continuum lamp through all four fibers) of the
evening before (set A, 2026-11-29 ~22:45 UT) and the morning after (set B,
2026-11-30 ~13:18 UT) the earthshine sequence are bias-subtracted, cropped and
median-combined in ADU/s with pepsi_io.master. If an earlier master exists at
the output path it is compared before being replaced. Each master is then
extracted exactly like the science frames (pepsi_extract.extract with
pepsi_extract.slice_setup: same traces, fiber groups, slice shifts, boxcar and
background), giving one lamp spectrum per order and
fiber group. The blaze function is set B divided by its median over rows
500-7600 of each order and group; the ratio A/B measures how stable the
flat field was over the night.

Usage
-----
python3 make_blaze.py ARM

Parameters
----------
ARM : str
    "r" or "b".

Returns
-------
None
    Writes work/mflat_<red|blue>_{A,B}.npy (master flats, shape (8100, 10560),
    ADU/s), work/extract/mflat_<ARM>_{A,B}.npz (pepsi_extract output) and
    work/blaze_<ARM>.npz with ``blaze`` (shape (o, 4, 8100); normalized set-B
    lamp spectrum, NaN where unextracted) and ``ab_ratio_rms`` (shape (o, 4);
    rms of A/B divided by its median over rows 500-7600), and prints a summary.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pepsi_io as IO  # noqa: E402
import pepsi_extract as PE  # noqa: E402

CAL = os.environ.get("ES_CAL", "/mnt/user-data/uploads/Downloads")   # folder with the calibration frames
SETS = {"r": {"A": [f"pepsir.20261129.{n}" for n in (206, 207, 208, 209)],
              "B": [f"pepsir.20261130.0{n}" for n in (21, 22, 23, 24)]},
        "b": {"A": [f"pepsib.20261129.{n}" for n in (220, 221, 222, 223)],
              "B": [f"pepsib.20261130.0{n}" for n in (21, 22, 23, 24)]}}
NAME = {"r": "red", "b": "blue"}


def main(arm):
    """Build, compare, extract and normalize; see the module docstring.

    Parameters
    ----------
    arm : str
        "r" or "b".
    """
    xc, order, slot, shifts, group = PE.slice_setup(arm)
    spec = {}
    for s, frames in SETS[arm].items():
        out = f"work/mflat_{NAME[arm]}_{s}.npy"
        med, t = IO.master([os.path.join(CAL, f + ".fits.gz") for f in frames])
        if os.path.exists(out):
            old = np.load(out, mmap_mode="r")
            diff = max(float(np.nanmax(np.abs(np.asarray(old[i:i + 900], dtype=np.float64) - med[i:i + 900])))
                       for i in range(0, med.shape[0], 900))
            print(f"{arm} set {s}: existing {out} differs from the rebuilt master by at most {diff:.3g} ADU/s")
        np.save(out, med)
        PE.load_trimmed = lambda p, _m=med: (_m.copy(), {"EXPTIME": 1.0, "IMAGETYP": "master flat"})
        d = PE.extract(out, arm, xc, order, slot, shifts, group)
        np.savez(f"work/extract/mflat_{arm}_{s}.npz", **d)
        spec[s] = d["spec"].astype(np.float64)
        print(f"{arm} set {s}: {len(frames)} frames, EXPTIME {t:.3f} s, median lamp spectrum {np.nanmedian(spec[s]):.4g} ADU/s", flush=True)
    b = spec["B"]
    sl = slice(500, 7600)
    norm = np.nanmedian(b[:, :, sl], axis=2)
    blaze = b / np.where(norm > 0, norm, np.nan)[:, :, None]
    ratio = spec["A"] / b
    rr = ratio[:, :, sl] / np.nanmedian(ratio[:, :, sl], axis=2)[:, :, None]
    ab = np.nanstd(rr, axis=2)
    np.savez(f"work/blaze_{arm}.npz", blaze=blaze.astype(np.float32), ab_ratio_rms=ab,
             ab_ratio_median=np.nanmedian(ratio[:, :, sl], axis=2))
    print(f"{arm}: blaze written; A/B ratio median per group {np.round(np.nanmedian(np.nanmedian(ratio[:, :, sl], axis=2), axis=0), 4)}, "
          f"rms along the order (median) {np.nanmedian(ab):.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
