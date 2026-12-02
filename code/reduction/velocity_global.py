#!/usr/bin/env python3
"""Stack the template-fit chi^2 curves over frames, orders and fibers for robust global velocities.

The per-frame, per-fiber DL - SKY velocities have broad, sometimes flat chi^2
minima at S/N 2-5, so their weighted mean can move by more than its formal
error when the template changes slightly. Here the chi^2(v) curves of
measure_velocities.py (already summed over orders) are summed over all frames
of a measurement class and over fibers F1-F3 (F4 is the faintest fiber), and
the minimum of the stack gives one velocity per arm and class, with the error
from chi^2 + 1 (parabola through the 7 grid points around the minimum)
scaled by the square root of the median reduced chi^2 of the contributing
order fits. The earthshine fraction follows as

    f_E = [v(DL - SKY | BL) - v(SKY | BL)] / <v_DL - v_BL>_model,

with the model averaged over the DL frames. Each class is also stacked over
the first and second half of its frames (by time) as a stability check. For
DL - SKY each frame is also stacked on its own (fibers F1-F3), converted to
f_E with the whole-night SKY offset, and f_E is fitted as a linear function
of time (weighted least squares); scattered_light.py uses that fit.

Usage
-----
python3 velocity_global.py OUTDIR

Parameters
----------
OUTDIR : str
    Product folder with velocity_per_order.csv; writes velocity_global.csv.

Returns
-------
None
    Writes OUTDIR/velocity_global.csv (arm, class, frames used, stacked
    velocity and error, model expectation, f_E per frame and its linear fit)
    and work/fe_model_<arm>.npz (``t0`` MJD, ``coef`` = f_E at t0 and slope per
    hour, ``cov``, the per-frame ``t``, ``fe``, ``fe_err`` and the SKY offset),
    and prints them.
"""
import csv
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

KINDS = ["DL-SKY vs BL(t)", "SKY vs BL(t)", "DL vs BL(t)", "DL-SKY vs BL(t), O2 A band only"]


def vertex(v, c):
    """Return the parabola vertex of a chi^2 curve around its minimum and the chi^2 + 1 half-width.

    Parameters
    ----------
    v, c : ndarray
        Velocity grid (m/s) and chi^2.

    Returns
    -------
    tuple of float
        Velocity at the minimum and its unscaled error (NaN if the minimum is
        at the grid edge or the curvature is not positive).
    """
    k = int(np.nanargmin(c))
    if k < 3 or k > v.size - 4:
        return float(v[k]), np.nan
    sl = slice(k - 3, k + 4)
    a, b, _ = np.polyfit(v[sl] - v[k], c[sl], 2)
    if a <= 0:
        return float(v[k]), np.nan
    return float(v[k] - b / (2 * a)), float(1.0 / np.sqrt(a))


def main(outdir):
    """Stack the curves; see the module docstring.

    Parameters
    ----------
    outdir : str
        Product folder.
    """
    z = np.load(f"{E.ROOT}/work/velocity_fits.npz")
    vg, cur = z["vgrid"], z["curves"]
    arm_, kind_, data_, exp_ = z["curve_arm"], z["curve_kind"], z["curve_data"], z["curve_expected"]
    chi2r = {}
    for r in csv.DictReader(open(os.path.join(outdir, "velocity_per_order.csv"))):
        try:
            chi2r.setdefault((r["arm"], r["kind"]), []).append(float(r["chi2r"]))
        except ValueError:
            pass
    out = []
    res = {}
    for arm in ("r", "b"):
        A = E.ARMS[arm]
        use = [E.FIBER_INDEX[arm][k] for k in range(3)]
        for kind in KINDS:
            sel = np.flatnonzero((arm_ == A) & (kind_ == kind))
            if sel.size == 0:
                continue
            scale = np.sqrt(max(np.nanmedian(chi2r.get((A, kind), [1.0])), 1.0))
            halves = {"all": sel, "first half": sel[: (sel.size + 1) // 2], "second half": sel[(sel.size + 1) // 2:]}
            for hname, idx in halves.items():
                if idx.size == 0:
                    continue
                c = cur[idx][:, use, :].sum(axis=(0, 1))
                v, e = vertex(vg, c)
                e *= scale
                expv = float(np.nanmean(exp_[idx]))
                res[(arm, kind, hname)] = (v, e, expv)
                out.append(dict(arm=A, kind=kind, frames=hname, n_frames=int(idx.size),
                                stacked_ms=f"{v:.1f}", err_ms=f"{e:.1f}",
                                model_ms="" if not np.isfinite(expv) else f"{expv:.1f}"))
                print(f"{A:4s} {kind:34s} {hname:11s} ({idx.size} frames): {v:8.1f} +- {e:5.1f} m/s"
                      + (f"   model {expv:7.1f}" if np.isfinite(expv) else ""), flush=True)
        for hname in ("all", "first half", "second half"):
            a = res.get((arm, "DL-SKY vs BL(t)", hname)); b = res.get((arm, "SKY vs BL(t)", hname))
            if a and b:
                fe = (a[0] - b[0]) / a[2]
                fee = np.hypot(a[1], b[1]) / a[2]
                out.append(dict(arm=A, kind="f_E = [v(DL-SKY) - v(SKY)] / model", frames=hname, n_frames="",
                                stacked_ms=f"{fe:.3f}", err_ms=f"{fee:.3f}", model_ms=""))
                print(f"{A:4s} earthshine fraction f_E ({hname}): {fe:.3f} +- {fee:.3f}")
        # per-frame stacks (fibers F1-F3) of DL - SKY, the SKY offset of the whole night, and a linear f_E(t)
        rows = E.frame_log()
        mjd = {r["name"]: r["mjd"] for r in rows}
        sky = res[(arm, "SKY vs BL(t)", "all")]
        sel = np.flatnonzero((arm_ == A) & (kind_ == "DL-SKY vs BL(t)"))
        scale = np.sqrt(max(np.nanmedian(chi2r.get((A, "DL-SKY vs BL(t)"), [1.0])), 1.0))
        t, fe, fee = [], [], []
        for j in sel:
            v, e = vertex(vg, cur[j][use].sum(axis=0))
            e *= scale
            f = (v - sky[0]) / exp_[j]
            ferr = np.hypot(e, sky[1]) / exp_[j]
            t.append(mjd[str(data_[j])]); fe.append(f); fee.append(ferr)
            out.append(dict(arm=A, kind="DL-SKY vs BL(t), per frame", frames=str(data_[j]), n_frames=1,
                            stacked_ms=f"{v:.1f}", err_ms=f"{e:.1f}", model_ms=f"{exp_[j]:.1f}"))
            out.append(dict(arm=A, kind="f_E per frame", frames=str(data_[j]), n_frames=1,
                            stacked_ms=f"{f:.3f}", err_ms=f"{ferr:.3f}", model_ms=""))
            print(f"{A:4s} {data_[j]}: DL-SKY stack {v:7.1f} +- {e:5.1f} m/s -> f_E {f:.3f} +- {ferr:.3f}")
        t, fe, fee = np.array(t), np.array(fe), np.array(fee)
        t0 = float(np.mean(t))
        w = 1.0 / fee ** 2
        Am = np.stack([np.ones_like(t), (t - t0) * 24.0], axis=1)          # per hour
        cov = np.linalg.inv(Am.T @ (Am * w[:, None]))
        coef = cov @ (Am.T @ (w * fe))
        chi2 = float(np.sum(w * (fe - Am @ coef) ** 2))
        print(f"{A:4s} f_E(t) = {coef[0]:.3f} + {coef[1]:.3f} per hour x (t - {t0:.5f}); errors {np.sqrt(np.diag(cov)).round(3)}; "
              f"chi2 {chi2:.2f} for {t.size - 2} dof")
        out.append(dict(arm=A, kind="f_E(t) linear fit: f_E at mean DL time, slope per hour", frames=f"t0 MJD {t0:.5f}",
                        n_frames=int(t.size), stacked_ms=f"{coef[0]:.3f} ; {coef[1]:.3f}",
                        err_ms=f"{np.sqrt(cov[0, 0]):.3f} ; {np.sqrt(cov[1, 1]):.3f}", model_ms=f"chi2 {chi2:.2f} / {t.size - 2} dof"))
        np.savez(f"{E.ROOT}/work/fe_model_{arm}.npz", t0=t0, coef=coef, cov=cov, t=t, fe=fe, fe_err=fee,
                 sky_offset=sky[0], sky_offset_err=sky[1])
    with open(os.path.join(outdir, "velocity_global.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main(sys.argv[1])
