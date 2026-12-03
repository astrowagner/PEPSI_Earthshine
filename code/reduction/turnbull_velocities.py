#!/usr/bin/env python3
"""Measure the solar-line velocity of the Turnbull earthshine spectrum against the bright limb.

For each arm, DL frame and fiber image g, the earthshine spectrum of
turnbull_earthshine.py before its division by BL,

    E_g = (DL - SKY) - (f_g - 1)(SKY - FAR),

with variance var_DL + f_g^2 var_SKY + (f_g - 1)^2 var_FAR, the adopted f
of that fiber image (``f_fiber`` in turnbull_es_<arm>.npz) and the FAR
airglow rows removed (turnbull_earthshine.airglow_rows), is fitted order by
order against BL(t), the BL visits interpolated to the DL mid-time, with the
template fit of measure_velocities.py (fit_velocity: cubic continuum, 100
m/s then 10 m/s grid, one 5-sigma clip; telluric windows excluded in CD6).
The chi^2 curves on the 100 m/s grid are summed over orders and over the
fiber images of the earthshine spectrum (turnbull_earthshine.FIBERS_ES, F2
and F3), and stacked over all DL frames, over the first and second half of
the night, and per frame, as in velocity_global.py (vertex of a parabola
through the 7 grid points around the minimum; error from chi^2 + 1 scaled
by the square root of the median reduced chi^2 of the order fits); each
fiber image is also stacked on its own over all frames. The velocity of the
earthshine relative to the moonshine is the stacked velocity minus the SKY
velocity of the same fiber images (SKY chi^2 curves of
work/velocity_fits.npz, stacked the same way), expected at the model
v_DL - v_BL (~+986 m/s). Because each f_g is set from the solar-line
earthshine fraction of its fiber image, this tests the two-component model
and its implementation, not the size of f.

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 turnbull_velocities.py TURNBULL_DIR

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder with work/ and reduced_local/ (environment variable
    ES_ROOT, read by es_common.py).
TURNBULL_DIR : str
    Folder with the turnbull_earthshine.py outputs; results are written there.

Returns
-------
None
    Writes TURNBULL_DIR/turnbull_velocity_table.csv (stacked velocities per
    arm: all frames, halves and single frames for the summed fiber images,
    and each fiber image over all frames, with the SKY offset, the model and
    their ratio), TURNBULL_DIR/turnbull_velocity_per_order.csv (every order
    and fiber fit) and TURNBULL_DIR/turnbull_velocity_fits.npz (``vgrid``
    (m/s), ``curves`` (shape (k, 4, nv): chi^2 summed over orders per fiber
    group for k = 10 frames), ``arm``, ``frame``, ``expected`` (model
    v_DL - v_BL, m/s), ``chi2r_median`` and ``chi2r_arms``), and prints the
    table.
"""
import csv
import os
import sys
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import measure_velocities as MV  # noqa: E402
from velocity_global import vertex  # noqa: E402
import turnbull_earthshine as T  # noqa: E402

_G = {}


def _fit(key):
    """Fit one (order, group) of the current frame in a worker process.

    Parameters
    ----------
    key : tuple of int
        (order index, group).

    Returns
    -------
    dict or None
        measure_velocities.fit_velocity output, None if the order has too few
        usable rows or no wavelength solution.
    """
    i, g = key
    lnw = _G["lnw"][i, g]
    m = _G["rowmask"] & ~_G["tell"][i, g]
    if m.sum() < 500 or not np.all(np.isfinite(lnw)):
        return None
    return MV.fit_velocity(lnw, _G["D"][i, g], _G["Dv"][i, g], _G["T"][i, g], _G["Tv"][i, g], m)


def sky_velocity(arm, groups):
    """Return the stacked SKY-versus-BL velocity of a set of fiber groups.

    Parameters
    ----------
    arm : str
        "r" or "b".
    groups : list of int
        Fiber groups summed.

    Returns
    -------
    tuple of float
        Velocity and error (m/s; error scaled by the square root of the median
        reduced chi^2 of the SKY order fits).
    """
    A = E.ARMS[arm]
    z = np.load(f"{E.ROOT}/work/velocity_fits.npz")
    sel = np.flatnonzero((z["curve_arm"] == A) & (z["curve_kind"] == "SKY vs BL(t)"))
    chi = [float(r["chi2r"]) for r in csv.DictReader(open(f"{E.ROOT}/reduced_local/velocity_per_order.csv"))
           if r["arm"] == A and r["kind"] == "SKY vs BL(t)" and int(r["group"]) in groups and r["chi2r"] not in ("", "nan")]
    v, e = vertex(z["vgrid"], z["curves"][sel][:, groups, :].sum(axis=(0, 1)))
    return v, e * np.sqrt(max(np.median(chi), 1.0))


def main(tdir):
    """Fit, stack and write the tables; see the module docstring.

    Parameters
    ----------
    tdir : str
        Folder with the turnbull_earthshine.py outputs.
    """
    rows = E.frame_log()
    model = {r["file"].replace(".fits.gz", ""): r for r in csv.DictReader(open(f"{E.ROOT}/work/velocity_model.csv"))}
    curves, arms, frames, expected, per_order, table, chi2med = [], [], [], [], [], [], {}
    for arm in ("r", "b"):
        A = E.ARMS[arm]
        fvec = np.asarray(np.load(os.path.join(tdir, f"turnbull_es_{arm}.npz"))["f_fiber"], float)
        fb = fvec[None, :, None]
        wc = E.wavecal(arm)
        r0, r1 = MV.ROWS[arm]
        rowmask = np.zeros(E.NROW, bool); rowmask[r0:r1] = True
        tell = np.zeros(wc["wave"].shape, bool)
        for lo, hi in E.TELLURIC[arm]:
            tell |= (wc["wave"] >= lo) & (wc["wave"] <= hi)
        frs, far = T.load_frames(rows, arm)
        ag = T.airglow_rows(far["flux"], far["var"])
        c2r = []
        for fr in frs:
            D = np.where(ag, np.nan, (fr["dl"] - fr["sky"]) - (fb - 1.0) * (fr["sky"] - far["flux"]))
            Dv = fr["dl_var"] + fb ** 2 * fr["sky_var"] + (fb - 1.0) ** 2 * far["var"]
            _G.update(lnw=np.log(wc["wave"]), rowmask=rowmask, tell=tell, D=D, Dv=Dv, T=fr["bl"], Tv=fr["bl_var"])
            keys = [(i, g) for i in range(D.shape[0]) for g in range(4)]
            with Pool(min(4, os.cpu_count() or 1)) as pool:
                res = dict(zip(keys, pool.map(_fit, keys)))
            cur = np.zeros((4, MV.VCOARSE.size))
            for (i, g), rr in res.items():
                if rr is None:
                    continue
                per_order.append(dict(arm=A, data=fr["name"], order_m=int(wc["m"][i]), group=g, fiber=E.FIBER_LABEL[arm][g],
                                      f=f"{fvec[g]:.4f}", v_ms=f"{rr['v']:.1f}", err_ms=f"{rr['err']:.1f}", chi2r=f"{rr['chi2r']:.2f}",
                                      npix=rr["npix"], sn_res_per_row=f"{rr['sn_res']:.2f}"))
                if np.isfinite(rr["chi2r"]) and g in T.es_groups(arm):
                    c2r.append(rr["chi2r"])
                if np.all(np.isfinite(rr["curve"])):
                    cur[g] += rr["curve"]
            curves.append(cur); arms.append(A); frames.append(fr["name"])
            expected.append(float(model[fr["name"]]["v_dl_minus_v_bl_ms"]))
            print(f"{A}: {fr['name']} fitted (f per fiber {np.round(fvec, 4).tolist()})", flush=True)
        chi2med[A] = float(np.median(c2r))
    curves, arms, frames, expected = np.array(curves), np.array(arms), np.array(frames), np.array(expected)
    np.savez(os.path.join(tdir, "turnbull_velocity_fits.npz"), vgrid=MV.VCOARSE, curves=curves, arm=arms, frame=frames,
             expected=expected, chi2r_median=np.array([chi2med["Red"], chi2med["Blue"]]), chi2r_arms=np.array(["Red", "Blue"]))
    for arm in ("r", "b"):
        A = E.ARMS[arm]
        gs = T.es_groups(arm)
        sel = np.flatnonzero(arms == A)
        scale = np.sqrt(max(chi2med[A], 1.0))
        stacks = {"all": (sel, gs), "first half": (sel[: (sel.size + 1) // 2], gs), "second half": (sel[(sel.size + 1) // 2:], gs)}
        stacks.update({str(frames[j]): (np.array([j]), gs) for j in sel})
        stacks.update({f"all, {E.FIBER_LABEL[arm][g]} only": (sel, [g]) for g in range(4)})
        for name, (idx, grp) in stacks.items():
            v, e = vertex(MV.VCOARSE, curves[idx][:, grp, :].sum(axis=(0, 1)))
            e *= scale
            vs, vse = sky_velocity(arm, grp)
            expv = float(np.mean(expected[idx]))
            ves, vese = v - vs, float(np.hypot(e, vse))
            table.append(dict(arm=A, kind="E (Turnbull) vs BL(t)", frames=name, fibers="+".join(E.FIBER_LABEL[arm][g] for g in sorted(grp, key=lambda g: E.FIBER_LABEL[arm][g])),
                              n_frames=int(idx.size), stacked_ms=f"{v:.1f}", err_ms=f"{e:.1f}", sky_ms=f"{vs:.1f}",
                              minus_sky_ms=f"{ves:.1f}", minus_sky_err_ms=f"{vese:.1f}", model_ms=f"{expv:.1f}",
                              ratio_to_model=f"{ves / expv:.3f}", ratio_err=f"{vese / expv:.3f}"))
    with open(os.path.join(tdir, "turnbull_velocity_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    with open(os.path.join(tdir, "turnbull_velocity_per_order.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_order[0])); w.writeheader(); w.writerows(per_order)
    for r in table:
        print(f"{r['arm']:4s} {r['frames']:22s} [{r['fibers']:5s}] ({r['n_frames']}): {float(r['stacked_ms']):7.1f} +- {float(r['err_ms']):5.1f} m/s; "
              f"minus SKY {float(r['minus_sky_ms']):7.1f} +- {float(r['minus_sky_err_ms']):5.1f}; model {r['model_ms']}; "
              f"ratio {r['ratio_to_model']} +- {r['ratio_err']}")


if __name__ == "__main__":
    main(sys.argv[1])
