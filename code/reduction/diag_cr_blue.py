#!/usr/bin/env python3
"""Test whether the cosmic-ray replacement in the bright BL frames causes the blue faint-frame offsets.

In the 15 s blue BL frames the extraction replaces 2-4% of slice-rows in
groups 1-3 (0.1-0.4% in faint frames), so the BL template's line profiles
could differ from those of SKY and DL. This script rebuilds the blue BL
templates from frames extracted with the replacement switched off
(pepsi_extract.py with ES_NO_CR=1, written to work/extract_nocr/), refits
SKY vs BL(t) and DL - SKY vs BL(t) exactly as measure_velocities.py does
(rows 200-7600, same template model), and prints the per-fiber results next
to the standard ones from velocity_table.csv. It was run on the products made
before the fix (cosmic-ray replacement in every frame), where it showed the
blue F3 offset of ~+195 m/s disappear (reduced/diag_cr_blue_prefix.csv);
pepsi_extract.py now skips the replacement for exposures under 60 s, so on
current products both columns agree. Make the inputs with
ES_NO_CR=1 python3 pepsi_extract.py b work/extract_nocr <blue BL frames>.

Usage
-----
python3 diag_cr_blue.py OUTDIR

Parameters
----------
OUTDIR : str
    Product folder with velocity_table.csv; writes diag_cr_blue.csv there.

Returns
-------
None
    Writes OUTDIR/diag_cr_blue.csv (measurement, frame, fiber, standard and
    no-replacement velocities) and prints it.
"""
import csv
import os
import sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import measure_velocities as MV  # noqa: E402

_G = {}


def _task(key):
    """Fit one (job, order, group) in a worker.

    Parameters
    ----------
    key : tuple of int
        (job index, order index, group).

    Returns
    -------
    tuple of float
        Velocity and error (m/s), NaN if unusable.
    """
    j, i, g = key
    D, Dv, T, Tv = _G["jobs"][j][2:6]
    lnw = _G["lnw"][i, g]
    m = np.zeros(E.NROW, bool); m[MV.ROWS["b"][0]:MV.ROWS["b"][1]] = True
    if not np.all(np.isfinite(lnw)):
        return np.nan, np.nan
    r = MV.fit_velocity(lnw, D[i, g], Dv[i, g], T[i, g], Tv[i, g], m)
    return r["v"], r["err"]


def main(outdir):
    """Run the comparison; see the module docstring.

    Parameters
    ----------
    outdir : str
        Product folder.
    """
    rows = E.frame_log()
    arm = "b"
    wc = E.wavecal(arm)
    vis = {}
    for r in rows:
        if r["arm_key"] == arm and r["target"] == "BL":
            vis.setdefault(int(r["visit"]), []).append(r)
    bl = []
    for v in sorted(vis):
        fl, va = zip(*[(np.load(f"{E.ROOT}/work/extract_nocr/{r['name']}.npz")["spec"][E.ORDERS].astype(float),
                        np.load(f"{E.ROOT}/work/extract_nocr/{r['name']}.npz")["spec_var"][E.ORDERS].astype(float)) for r in vis[v]])
        bl.append(dict(mjd=float(np.mean([r["mjd"] for r in vis[v]])), flux=np.mean(fl, 0), var=np.sum(va, 0) / len(fl) ** 2))
    prod = np.load(f"{E.ROOT}/work/products_{arm}.npz")
    names = list(prod["names"])
    jobs = []
    for r in rows:
        if r["arm_key"] != arm or r["target"] not in ("SKY", "DL"):
            continue
        T, Tv, _, _ = E.interp_time(r["mjd"], [x["mjd"] for x in bl], [x["flux"] for x in bl], [x["var"] for x in bl])
        if r["target"] == "SKY":
            fl, va = E.load_spec(r["name"])
            jobs.append(("SKY vs BL(t)", r["name"], fl, va, T, Tv))
        else:
            k = names.index(r["name"])
            jobs.append(("DL-SKY vs BL(t)", r["name"], prod["dlsky"][k], prod["dlsky_var"][k], T, Tv))
    _G.update(jobs=jobs, lnw=np.log(wc["wave"]))
    keys = [(j, i, g) for j in range(len(jobs)) for i in range(15) for g in range(4)]
    with Pool(2) as pool:
        res = dict(zip(keys, pool.map(_task, keys, chunksize=4)))
    std = {(r["kind"], r["data"]): r for r in csv.DictReader(open(os.path.join(outdir, "velocity_table.csv"))) if r["arm"] == "Blue"}
    out = []
    for j, (kind, name, *_rest) in enumerate(jobs):
        for k in range(4):
            g = E.FIBER_INDEX[arm][k]
            v = np.array([res[(j, i, g)][0] for i in range(15)]); e = np.array([res[(j, i, g)][1] for i in range(15)])
            m, err, n = MV.combine(v, e)
            s = std.get((kind, name), {}).get(f"F{k + 1}_ms", "")
            out.append(dict(kind=kind, frame=name, fiber=f"F{k + 1}", standard_ms=s.split(" (")[0],
                            no_cr_replacement_ms=f"{m:.1f} +- {err:.1f}"))
            print(f"{kind:16s} {name}  F{k + 1}: standard {s.split(' (')[0]:>16s}   BL without CR replacement {m:7.1f} +- {err:5.1f}")
    with open(os.path.join(outdir, "diag_cr_blue.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main(sys.argv[1])
