#!/usr/bin/env python3
"""Write the LD-2026B-002 frame log for the PEPSI frames of 2026-11-30 UT.

Reads the primary header of every raw science frame, assigns its target from
the executed sequence (reduction note section 3: FAR, BL x2, DL, SKY, DL,
BL x2, DL, SKY, DL, BL x2, DL, SKY, BL x2, i.e. frames 000-016), checks that
against the header NOTE and against the telescope pointing relative to the
Moon's centre (LBTRA/LBTDE minus RA2000/DE2000, both J2000; offsets in arcsec
east and north; the header pointing is ~150" from the planned DL position, so
it cannot separate DL from SKY), and records
exposure time, start and mid-exposure UT (mid from JD-OBS, which equals the
start plus EXPTIME/2), airmass, cross-disperser, fiber, the photon-counter sums
of both sides, the quick-look SNR the observatory wrote, and, for the 15-s
bright-limb frames, the peak raw count in the spectra (3x3 median filtered, so
cosmic rays do not count) as a saturation check.

Usage
-----
python3 make_frame_log.py RAW_DIR OUT_CSV

Parameters
----------
RAW_DIR : str
    Folder with the raw ``pepsi[br].20261130.0NN.fits.gz`` frames.
OUT_CSV : str
    Output CSV path.

Returns
-------
None
    Writes OUT_CSV (one row per frame; columns listed in COLUMNS) and prints a
    per-target summary.
"""
import glob
import os
import sys
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.coordinates import Angle
import astropy.units as u
from scipy.ndimage import median_filter

EXPECTED = {"BL": (884.0, -326.7), "DL": (-884.5, 325.9), "SKY": (-940.9, 346.7)}   # reduction note section 4, at 10:34 UT
SEQUENCE = ["FAR", "BL", "BL", "DL", "SKY", "DL", "BL", "BL", "DL", "SKY", "DL", "BL", "BL", "DL", "SKY", "BL", "BL"]
VISIT = [0, 1, 1, 1, 1, 2, 2, 2, 3, 2, 4, 3, 3, 5, 3, 4, 4]   # BL visit, DL number or SKY number within its target class
COLUMNS = ["file", "arm", "cd", "fiber", "sides", "object", "note", "target", "visit", "target_from_offsets", "exptime_s",
           "start_ut", "mid_ut", "airmass", "offset_e_arcsec", "offset_n_arcsec", "offset_dist_from_expected_arcsec",
           "sx_pc_sum", "dx_pc_sum", "header_snr", "bl_peak_raw_adu", "sn_measured", "notes"]


def offsets(h):
    """Return the pointing offset (east, north) in arcsec of LBTRA/LBTDE from RA2000/DE2000.

    Parameters
    ----------
    h : astropy.io.fits.Header
        Primary header.

    Returns
    -------
    tuple of float
        East and north offsets in arcsec.
    """
    ra_p, de_p = Angle(h["LBTRA"], unit=u.hourangle), Angle(h["LBTDE"], unit=u.deg)
    ra_m, de_m = Angle(h["RA2000"], unit=u.hourangle), Angle(h["DE2000"], unit=u.deg)
    de = np.radians(0.5 * (de_p.deg + de_m.deg))
    dra = ((ra_p.deg - ra_m.deg + 180) % 360) - 180
    return dra * 3600 * np.cos(de), (de_p.deg - de_m.deg) * 3600


def main(raw_dir, out_csv):
    """Build and write the frame log.

    Parameters
    ----------
    raw_dir : str
        Raw frame folder.
    out_csv : str
        Output CSV.
    """
    rows = []
    for f in sorted(glob.glob(os.path.join(raw_dir, "pepsi[br].20261130.0[0-9][0-9].fits.gz"))):
        h = fits.getheader(f, 0)
        t = float(h["EXPTIME"])
        mid = Time(float(h["JD-OBS"]), format="jd", scale="utc")
        start = Time(f"{h['DATE-OBS']}T{h['TIME-OBS']}", scale="utc")
        e, n = offsets(h)
        if np.hypot(e, n) > 3600:
            target, dist = "FAR", np.nan
        else:
            target, dist = min(((k, np.hypot(e - v[0], n - v[1])) for k, v in EXPECTED.items()), key=lambda x: x[1])
        nn = int(os.path.basename(f).split(".")[2])
        seq = SEQUENCE[nn]
        notes = []
        note = str(h.get("NOTE", ""))
        if note.upper() != seq:
            notes.append(f"header NOTE '{note}' but sequence position {nn:03d} is {seq}")
        sx, dx = h.get("SXPCSUM", -1), h.get("DXPCSUM", -1)
        sides = "+".join(k for k, v in (("SX", sx), ("DX", dx)) if isinstance(v, (int, float)) and v > 0) or "none"
        if seq != "FAR" and sides != "SX+DX":
            notes.append(f"photon counters SX {sx} DX {dx}")
        if abs((mid - start).sec - t / 2) > 1.0:
            notes.append("JD-OBS is not start+EXPTIME/2")
        if str(h.get("FIBER")) != "100":
            notes.append("fiber not D100")
        peak = ""
        if abs(t - 15.0) < 0.01:
            d = fits.getdata(f, 1).astype(np.float32)
            peak = int(np.max(median_filter(d[1100:9600:2, ::2], size=3)))
        rows.append(dict(file=os.path.basename(f), arm=h["ARM"], cd=h["CROSDIS"], fiber=h["FIBER"], sides=sides, object=h["OBJECT"],
                         note=note, target=seq, visit=VISIT[nn], target_from_offsets=target, exptime_s=f"{t:.3f}",
                         start_ut=start.isot, mid_ut=mid.isot,
                         airmass=h.get("AIRMASS", ""), offset_e_arcsec=f"{e:.1f}", offset_n_arcsec=f"{n:.1f}",
                         offset_dist_from_expected_arcsec="" if np.isnan(dist) else f"{dist:.1f}",
                         sx_pc_sum=h.get("SXPCSUM", ""), dx_pc_sum=h.get("DXPCSUM", ""), header_snr=h.get("SNR", ""),
                         bl_peak_raw_adu=peak, sn_measured="", notes="; ".join(notes)))
    import csv
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(Counter((r["arm"], r["target"], r["exptime_s"]) for r in rows))
    for r in rows:
        if r["arm"] == "Red":
            print(r["file"], r["target"], r["visit"], r["target_from_offsets"], r["exptime_s"], r["mid_ut"][11:19], r["airmass"], r["offset_e_arcsec"], r["offset_n_arcsec"],
                  r["offset_dist_from_expected_arcsec"], r["sx_pc_sum"], r["dx_pc_sum"], r["header_snr"], r["bl_peak_raw_adu"], r["note"], r["notes"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
