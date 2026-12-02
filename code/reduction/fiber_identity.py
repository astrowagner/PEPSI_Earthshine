#!/usr/bin/env python3
"""Per-fiber flux table used to test which fiber images are target and sky fibers.

For every science frame, sums over the 15 orders the median count rate of
rows 2000-6000 of each fiber image (F1-F4) and divides by the mean over the
four fibers. In the bright-limb (BL) frames the on-axis target fibers of the
two telescopes sample the same lunar position, so their ratio should stay
constant while the sky fibers, 6 arcsec off axis (Strassmeier et al. 2015,
AN 336, 324, Sect. 3.1), sample the steep limb region differently as the
pointing changes. The table also lists the photon-counter sums of the two
telescopes (SXPCSUM, DXPCSUM) from the frame log.

Usage
-----
python3 fiber_identity.py OUT_CSV

Parameters
----------
OUT_CSV : str
    Output table.

Returns
-------
None
    Writes OUT_CSV (one row per frame and arm: relative fluxes of F1-F4, the
    ratios F3/F2 and F1/F4, (F3+F4)/(F1+F2) and SXPCSUM/DXPCSUM) and prints
    the scatter of F3/F2 and F1/F4 over the BL frames.
"""
import csv
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402


def main(out_csv):
    """Build the table; see the module docstring.

    Parameters
    ----------
    out_csv : str
        Output table.
    """
    rows = E.frame_log()
    out = []
    for arm in ("b", "r"):
        for r in rows:
            if r["arm_key"] != arm or r["target"] == "FAR":
                continue
            f, _ = E.load_spec(r["name"])
            tot = np.nansum(np.nanmedian(f[:, :, 2000:6000], axis=2), axis=0)
            fib = np.array([tot[E.FIBER_INDEX[arm][k]] for k in range(4)])
            rel = fib / fib.mean()
            sx, dx = float(r["sx_pc_sum"]), float(r["dx_pc_sum"])
            out.append(dict(arm=E.ARMS[arm], frame=r["name"], target=r["target"], visit=r["visit"],
                            F1=f"{rel[0]:.3f}", F2=f"{rel[1]:.3f}", F3=f"{rel[2]:.3f}", F4=f"{rel[3]:.3f}",
                            F3_over_F2=f"{fib[2] / fib[1]:.3f}", F1_over_F4=f"{fib[0] / fib[3]:.3f}",
                            F34_over_F12=f"{(fib[2] + fib[3]) / (fib[0] + fib[1]):.3f}",
                            sx_over_dx_counter=f"{sx / dx:.3f}" if dx > 0 else ""))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    for arm in ("Blue", "Red"):
        bl = [o for o in out if o["arm"] == arm and o["target"] == "BL"]
        a = np.array([float(o["F3_over_F2"]) for o in bl]); b = np.array([float(o["F1_over_F4"]) for o in bl])
        print(f"{arm} BL frames (N = {len(bl)}): F3/F2 = {a.mean():.2f} (rms {a.std() / a.mean() * 100:.0f}%, range {a.min():.2f}-{a.max():.2f});"
              f" F1/F4 = {b.mean():.2f} (rms {b.std() / b.mean() * 100:.0f}%, range {b.min():.2f}-{b.max():.2f})")
        ds = [o for o in out if o["arm"] == arm and o["target"] in ("DL", "SKY")]
        print(f"{arm} DL and SKY frames (N = {len(ds)}): relative F1-F4 = " +
              " ".join(f"{np.mean([float(o[k]) for o in ds]):.2f}" for k in ("F1", "F2", "F3", "F4")))


if __name__ == "__main__":
    main(sys.argv[1])
