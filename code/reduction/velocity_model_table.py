#!/usr/bin/env python3
"""Evaluate the LD-2026B-002 velocity model at every frame's header mid-exposure time.

Imports frames() from the program's own Reduction/velocity_frames.py (which
uses Opportunistic/dv_model.py and astropy's builtin ephemeris) and evaluates
it, unchanged, at the mid-exposure UT of each science frame in the frame log.
Values are in m/s, positive = redshift, in the LBT frame (telluric lines at 0).

Usage
-----
python3 velocity_model_table.py FRAME_LOG SCRIPTS_DIR OUT_CSV

Parameters
----------
FRAME_LOG : str
    frame_log.csv written by make_frame_log.py (columns file, arm, target,
    mid_ut).
SCRIPTS_DIR : str
    The program's LD-2026B-002_scripts folder.
OUT_CSV : str
    Output table.

Returns
-------
None
    Writes OUT_CSV with columns file, arm, target, mid_ut, moon_alt_deg,
    airmass_model, dv_ms (Earth O2/H2O lines in earthshine relative to
    telluric), v_bl_ms (solar lines in moonshine), v_dl_ms (solar lines in
    earthshine) and v_dl_minus_v_bl_ms, and prints it.
"""
import csv
import os
import sys
import numpy as np


def main(frame_log, scripts_dir, out_csv):
    """Build the table; see the module docstring.

    Parameters
    ----------
    frame_log : str
        Frame log CSV.
    scripts_dir : str
        LD-2026B-002_scripts folder.
    out_csv : str
        Output CSV.
    """
    sys.path.insert(0, os.path.join(scripts_dir, "Reduction"))
    import velocity_frames as vf   # also puts ../Opportunistic on sys.path and imports dv_model
    from astropy.time import Time
    from astropy.coordinates import AltAz, get_body
    rows = list(csv.DictReader(open(frame_log)))
    out = []
    cache = {}
    for r in rows:
        ts = r["mid_ut"][:19]
        if ts not in cache:
            t = Time(ts, scale="utc")
            m = get_body("moon", t, location=vf.dm.LBT).transform_to(AltAz(obstime=t, location=vf.dm.LBT))
            dv, vb, vd = vf.frames(t)
            cache[ts] = (m.alt.deg, 1.0 / np.sin(m.alt.rad), dv, vb, vd)
        alt, x, dv, vb, vd = cache[ts]
        out.append(dict(file=r["file"], arm=r["arm"], target=r["target"], mid_ut=ts, moon_alt_deg=f"{alt:.2f}",
                        airmass_model=f"{x:.3f}", dv_ms=f"{dv:.1f}", v_bl_ms=f"{vb:.1f}", v_dl_ms=f"{vd:.1f}",
                        v_dl_minus_v_bl_ms=f"{vd - vb:.1f}"))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    for o in out:
        print(" ".join(f"{v:>10s}" if k != "file" else f"{v:28s}" for k, v in o.items()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
