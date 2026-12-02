#!/usr/bin/env python3
"""Add the measured S/N to the frame log.

For each frame, writes per-fiber S/N per resolution element (2.15 rows) as
"F1/F2/F3/F4" strings:

- sn_model: median over orders (rows 2000-6000) of flux / sqrt(variance),
  from the variance model (photon noise + read noise), sn_table.csv.
- sn_measured: from the scatter of the residuals of the template fits
  (velocity_per_order.csv, median over orders of median model / robust rms
  per row). DL and SKY frames: fit against BL(t); the BL template noise is
  negligible, but template mismatch adds to the residuals, so these are
  lower limits. BL frames: frame 2 fitted against frame 1 of the same visit,
  so the residuals hold the noise of both frames; the value is multiplied by
  sqrt(2) and given to both frames. FAR: not measured (no solar lines).

Usage
-----
python3 finalize_frame_log.py FRAME_LOG OUTDIR

Parameters
----------
FRAME_LOG : str
    Frame log from make_frame_log.py.
OUTDIR : str
    Product folder with sn_table.csv and velocity_per_order.csv; the updated
    log is written to OUTDIR/frame_log.csv.

Returns
-------
None
    Writes OUTDIR/frame_log.csv (input columns, sn_measured filled, sn_model
    added after it).
"""
import csv
import os
import sys
import numpy as np

RES_ROWS = 2.15


def main(frame_log, outdir):
    """Merge the S/N values; see the module docstring.

    Parameters
    ----------
    frame_log : str
        Input frame log.
    outdir : str
        Product folder.
    """
    rows = list(csv.DictReader(open(frame_log)))
    sn = {r["data"]: r for r in csv.DictReader(open(os.path.join(outdir, "sn_table.csv")))}
    acc = {}
    for r in csv.DictReader(open(os.path.join(outdir, "velocity_per_order.csv"))):
        try:
            v = float(r["sn_res_per_row"])
        except ValueError:
            continue
        if not np.isfinite(v):
            continue
        if r["kind"] in ("DL vs BL(t)", "SKY vs BL(t)"):
            keys = [r["data"]]
            f = 1.0
        elif r["kind"] == "BL frame 2 vs frame 1":
            keys = [x.strip() for x in r["data"].split(" vs ")]
            f = np.sqrt(2.0)
        else:
            continue
        for k in keys:
            acc.setdefault((k, r["fiber"]), []).append(v * f)
    cols = list(rows[0].keys())
    if "sn_model" not in cols:
        i = cols.index("sn_measured")
        cols = cols[:i + 1] + ["sn_model"] + cols[i + 1:]
    for r in rows:
        name = r["file"].replace(".fits.gz", "")
        meas = [acc.get((name, f"F{k + 1}")) for k in range(4)]
        r["sn_measured"] = "/".join(f"{np.median(m) * np.sqrt(RES_ROWS):.0f}" if m else "-" for m in meas) if any(meas) else ""
        s = sn.get(name)
        r["sn_model"] = "/".join(f"{float(s[f'F{k + 1}_sn_model']):.0f}" for k in range(4)) if s else ""
    with open(os.path.join(outdir, "frame_log.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    for r in rows:
        if "pepsir" in r["file"]:
            print(f"{r['file']:28s} {r['target']:4s} sn_measured {r['sn_measured']:>16s}  sn_model {r['sn_model']:>16s}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
