#!/usr/bin/env python3
"""Measure relative velocities of the solar lines between earthshine, sky, dark- and bright-limb spectra.

No solar atlas was available, so every velocity is measured against the
bright limb itself (reduction note section 6.5 asks for absolute v_BL and
v_DL against an atlas; that step is open). For each arm, echelle order and
fiber group, a data spectrum D is fitted by a template T from the same order,
group and wavelength solution:

    D(row) = P(t) * T(ln(lambda(row)) - v / c),   t = (row - 4050) / 4050,

with P a cubic polynomial (continuum and albedo ratio) found by weighted
linear least squares at each trial v, T interpolated with a cubic spline in
ln(lambda), and weights 1 / (var_D + P^2 var_T). chi^2(v) is minimized on a
100 m/s grid and then on a 10 m/s grid around the minimum; v is the vertex of
a parabola through the fine grid and its error the parabola width (chi^2 + 1),
scaled by sqrt(reduced chi^2) when that exceeds 1. Pixels more than 5 sigma
from the best model are clipped once and the fit repeated. Rows outside
ROWS[arm], NaNs and, in CD6, the telluric windows (es_common.TELLURIC) are
excluded. Per frame and group, the orders are combined by a weighted mean
after rejecting orders more than 4 sigma and 3 MAD from the median; the
quoted error is the larger of the formal error and the scatter-based one.
Groups are then combined the same way.

Measurements (template BL(t) = mean of the two frames of each BL visit,
interpolated linearly in time to the data mid-time):

- DL - SKY vs BL(t_DL): expected v_DL - v_BL (~ +985 m/s).
- DL vs BL(t_DL): DL is earthshine plus scattered moonlight, expected
  roughly f (v_DL - v_BL) with f = (DL - SKY)/DL.
- SKY vs BL(t_SKY): scattered moonlight, expected 0.
- BL visit k vs BL visit 1: expected v_BL(t_k) - v_BL(t_1).
- BL frame 2 vs frame 1 of each visit: expected ~2 m/s (noise test).
- CD6 only, telluric windows only: BL visit k vs visit 1 (telluric lines,
  expected near 0, pulled toward the solar value by solar lines in the
  windows) and DL - SKY vs BL in the O2 A band (a blend of Earth's O2 at dv
  and LBT's telluric O2 at 0; not dv itself).

Usage
-----
python3 measure_velocities.py OUTDIR

Parameters
----------
OUTDIR : str
    Product folder (velocity table and QA plots are written there).

Returns
-------
None
    Writes OUTDIR/velocity_table.csv (one row per measurement and frame, model
    and measured values side by side), OUTDIR/velocity_per_order.csv (every
    order and group fit), OUTDIR/qa/ccf_peaks_<arm>.png (each measurement
    class against velocity, model values
    marked), work/velocity_fits.npz, and prints the table.
"""
import csv
import os
import sys
import numpy as np
from scipy.interpolate import make_interp_spline
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

ROWS = {"r": (200, 7900), "b": (200, 7600)}
DEG = 3
VCOARSE = np.arange(-3000.0, 3000.1, 100.0)


def prep_template(lnw, T):
    """Return a cubic spline of the template in ln(lambda), NaNs bridged linearly.

    Parameters
    ----------
    lnw : ndarray, shape (n,)
        ln(lambda) of the rows (increasing).
    T : ndarray, shape (n,)
        Template spectrum.

    Returns
    -------
    scipy.interpolate.BSpline
        Interpolating spline.
    """
    ok = np.isfinite(T) & np.isfinite(lnw)
    Tf = np.interp(lnw, lnw[ok], T[ok])
    return make_interp_spline(lnw, Tf, k=3)


def chi2_at(v, spl, lnw, t, D, Dv, Tv, m, P=None):
    """Return chi^2, the continuum polynomial and the model for one trial velocity.

    Parameters
    ----------
    v : float
        Trial velocity, m/s (positive: D redshifted relative to T).
    spl : BSpline
        Template spline (prep_template).
    lnw, t : ndarray, shape (n,)
        ln(lambda) and normalized row coordinate of the rows.
    D, Dv : ndarray, shape (n,)
        Data and its variance.
    Tv : ndarray, shape (n,)
        Template variance (unshifted; used in the weights).
    m : ndarray of bool, shape (n,)
        Rows used.
    P : ndarray, shape (n,), or None
        Continuum polynomial of a previous fit for the weights; None for the
        data/template median ratio.

    Returns
    -------
    chi2 : float
        Weighted sum of squared residuals.
    P : ndarray, shape (n,)
        Fitted continuum polynomial.
    model : ndarray, shape (n,)
        P * T(ln(lambda) - v/c).
    w : ndarray, shape (n,)
        Weights used.
    """
    Ts = spl(lnw - v / (E.C_KMS * 1000.0))
    if P is None:
        P = np.full(D.shape, np.nanmedian(D[m]) / np.nanmedian(Ts[m]))
    w = np.where(m, 1.0 / (Dv + P ** 2 * Tv), 0.0)
    A = np.stack([Ts * t ** j for j in range(DEG + 1)], axis=1)
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(A[m] * sw[m, None], D[m] * sw[m], rcond=None)
    Pn = np.polyval(c[::-1], t)
    model = Pn * Ts
    return float(np.sum(w[m] * (D[m] - model[m]) ** 2)), Pn, model, w


def fit_velocity(lnw, D, Dv, T, Tv, m):
    """Fit the velocity of D relative to T; see the module docstring.

    Parameters
    ----------
    lnw : ndarray, shape (n,)
        ln(lambda) of the rows.
    D, Dv, T, Tv : ndarray, shape (n,)
        Data, data variance, template, template variance.
    m : ndarray of bool, shape (n,)
        Rows allowed.

    Returns
    -------
    dict
        ``v`` and ``err`` (m/s), ``chi2r`` (reduced chi^2), ``npix``,
        ``sn_res`` (median model / rms of residuals per row, robust) and
        ``curve`` (chi^2 on the VCOARSE grid with the final mask and
        weights), or v = NaN when fewer than 500 rows are usable.
    """
    m = m & np.isfinite(D) & np.isfinite(Dv) & (Dv > 0) & np.isfinite(T) & np.isfinite(Tv)
    if m.sum() < 500:
        return dict(v=np.nan, err=np.nan, chi2r=np.nan, npix=int(m.sum()), sn_res=np.nan, curve=np.full(VCOARSE.size, np.nan))
    t = (np.arange(lnw.size) - E.Y0) / E.Y0
    spl = prep_template(lnw, T)
    P = None
    v0 = None
    for it in range(2):
        if v0 is None:
            c2 = [chi2_at(v, spl, lnw, t, D, Dv, Tv, m, P)[0] for v in VCOARSE]
            v0 = VCOARSE[int(np.argmin(c2))]
        else:
            v0 = float(np.round(vbest / 10.0) * 10.0)
        vf = v0 + np.arange(-150.0, 150.1, 10.0)
        c2f = np.array([chi2_at(v, spl, lnw, t, D, Dv, Tv, m, P)[0] for v in vf])
        a, b, c = np.polyfit(vf - v0, c2f, 2)
        vbest = v0 - b / (2 * a) if a > 0 else v0
        chi2, P, model, w = chi2_at(vbest, spl, lnw, t, D, Dv, Tv, m, P)
        res = (D - model) * np.sqrt(np.where(m, w, 0))
        if it == 0:
            m = m & (np.abs(res) < 5.0)
    curve = np.array([chi2_at(v, spl, lnw, t, D, Dv, Tv, m, P)[0] for v in VCOARSE])
    npar = DEG + 2
    chi2r = chi2 / max(m.sum() - npar, 1)
    err = 1.0 / np.sqrt(a) if a > 0 else np.nan
    err *= np.sqrt(max(chi2r, 1.0))
    r = (D - model)[m]
    sn = np.nanmedian(model[m]) / (1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r))))
    return dict(v=float(vbest), err=float(err), chi2r=float(chi2r), npix=int(m.sum()), sn_res=float(sn), curve=curve)


def combine(v, e):
    """Return the robust weighted mean of velocities and its error.

    Parameters
    ----------
    v, e : ndarray
        Velocities and errors (NaN entries ignored).

    Returns
    -------
    mean, err : float
        Weighted mean after rejecting points more than 4 sigma and 3 MAD from
        the median; error = max(formal, scatter / sqrt(N)).
    n : int
        Points used.
    """
    ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
    if ok.sum() == 0:
        return np.nan, np.nan, 0
    med = np.median(v[ok])
    mad = 1.4826 * np.median(np.abs(v[ok] - med)) if ok.sum() > 2 else np.inf
    ok &= ~((np.abs(v - med) > 4 * e) & (np.abs(v - med) > 3 * mad))
    w = 1.0 / e[ok] ** 2
    mean = float(np.sum(w * v[ok]) / np.sum(w))
    ef = float(1.0 / np.sqrt(np.sum(w)))
    n = int(ok.sum())
    es = float(np.std(v[ok], ddof=1) / np.sqrt(n)) if n > 2 else ef
    return mean, max(ef, es), n


_G = {}
CCF_KINDS = ("DL-SKY vs BL(t)", "SKY vs BL(t)", "DL vs BL(t)", "BL visit vs BL visit 1")


def _task(key):
    """Fit one (job, order, group) in a worker process.

    Parameters
    ----------
    key : tuple of int
        (job index, order index, group).

    Returns
    -------
    res : dict or None
        fit_velocity output, None if the order/group has too few usable rows.
    None
        Placeholder (kept for the result layout).
    """
    j, i, g = key
    kind, name, mjd, D, Dv, T, Tv, expected, region = _G["jobs"][j]
    lnw, wave, rowmask, tell = _G["lnw"][i, g], _G["wave"][i, g], _G["rowmask"], _G["tell"][i, g]
    if region == "solar":
        m = rowmask & ~tell
    elif region == "telluric":
        m = rowmask & tell
    else:
        m = rowmask & (wave >= 7590) & (wave <= 7712)
    if m.sum() < 500 or not np.all(np.isfinite(lnw)):
        return None, None
    res = fit_velocity(lnw, D[i, g], Dv[i, g], T[i, g], Tv[i, g], m)
    return res, None


def main(outdir):
    """Run every measurement; see the module docstring.

    Parameters
    ----------
    outdir : str
        Product folder.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(outdir, "qa"), exist_ok=True)
    rows = E.frame_log()
    model = {(r["file"].replace(".fits.gz", "")): r for r in csv.DictReader(open(f"{E.ROOT}/work/velocity_model.csv"))}
    table, per_order = [], []
    ccf_store = {}
    curve_meta, curve_list = [], []
    for arm in ("r", "b"):
        wc = E.wavecal(arm)
        lnw_all = np.log(wc["wave"])
        r0, r1 = ROWS[arm]
        rowmask = np.zeros(E.NROW, bool); rowmask[r0:r1] = True
        tell = np.zeros(lnw_all.shape, bool)
        for lo, hi in E.TELLURIC[arm]:
            tell |= (wc["wave"] >= lo) & (wc["wave"] <= hi)
        bl = E.visits(rows, arm, "BL")
        prod = np.load(f"{E.ROOT}/work/products_{arm}.npz")
        dlnames = list(prod["names"])
        jobs = []      # (kind, data name, mjd, D, Dv, T, Tv, expected, region)
        blt = lambda mjd: E.interp_time(mjd, [x["mjd"] for x in bl], [x["flux"] for x in bl], [x["var"] for x in bl])[:2]
        for r in rows:
            if r["arm_key"] != arm:
                continue
            mv = model[r["name"]]
            vdl_bl = float(mv["v_dl_minus_v_bl_ms"])
            if r["target"] == "DL":
                k = dlnames.index(r["name"])
                T, Tv = blt(r["mjd"])
                jobs.append(("DL-SKY vs BL(t)", r["name"], r["mjd"], prod["dlsky"][k], prod["dlsky_var"][k], T, Tv, vdl_bl, "solar"))
                fl, va = E.load_spec(r["name"])
                jobs.append(("DL vs BL(t)", r["name"], r["mjd"], fl, va, T, Tv, np.nan, "solar"))
                if arm == "r":
                    jobs.append(("DL-SKY vs BL(t), O2 A band only", r["name"], r["mjd"], prod["dlsky"][k], prod["dlsky_var"][k], T, Tv,
                                 float(mv["dv_ms"]), "o2"))
            elif r["target"] == "SKY":
                T, Tv = blt(r["mjd"])
                fl, va = E.load_spec(r["name"])
                jobs.append(("SKY vs BL(t)", r["name"], r["mjd"], fl, va, T, Tv, 0.0, "solar"))
        vb = {x["visit"]: np.mean([float(model[n]["v_bl_ms"]) for n in x["names"]]) for x in bl}
        for x in bl[1:]:
            jobs.append((f"BL visit vs BL visit 1", "+".join(x["names"]), x["mjd"], x["flux"], x["var"], bl[0]["flux"], bl[0]["var"],
                         vb[x["visit"]] - vb[1], "solar"))
            if arm == "r":
                jobs.append((f"BL visit vs BL visit 1, telluric windows only", "+".join(x["names"]), x["mjd"], x["flux"], x["var"],
                             bl[0]["flux"], bl[0]["var"], 0.0, "telluric"))
        for x in bl:
            f1, v1 = E.load_spec(x["names"][0]); f2, v2 = E.load_spec(x["names"][1])
            exp_ = float(model[x["names"][1]]["v_bl_ms"]) - float(model[x["names"][0]]["v_bl_ms"])
            jobs.append(("BL frame 2 vs frame 1", f"{x['names'][1]} vs {x['names'][0]}", x["mjd"], f2, v2, f1, v1, exp_, "solar"))

        _G.update(jobs=jobs, lnw=lnw_all, wave=wc["wave"], rowmask=rowmask, tell=tell)
        tasks = [(j, i, g) for j in range(len(jobs)) for i in range(jobs[j][3].shape[0]) for g in range(4)]
        with Pool(2) as pool:
            results = dict(zip(tasks, pool.map(_task, tasks, chunksize=4)))
        for j, (kind, name, mjd, D, Dv, T, Tv, expected, region) in enumerate(jobs):
            vs = np.full((D.shape[0], 4), np.nan); es = np.full_like(vs, np.nan); sn = np.full_like(vs, np.nan)
            curves = np.zeros((4, VCOARSE.size))
            for i in range(D.shape[0]):
                for g in range(4):
                    res, cc = results[(j, i, g)]
                    if res is None:
                        continue
                    vs[i, g], es[i, g], sn[i, g] = res["v"], res["err"], res["sn_res"]
                    per_order.append(dict(arm=E.ARMS[arm], kind=kind, data=name, order_m=int(wc["m"][i]), group=g,
                                          fiber=E.FIBER_LABEL[arm][g], v_ms=f"{res['v']:.1f}", err_ms=f"{res['err']:.1f}",
                                          chi2r=f"{res['chi2r']:.2f}", npix=res["npix"], sn_res_per_row=f"{res['sn_res']:.2f}"))
                    if np.all(np.isfinite(res["curve"])):
                        curves[g] += res["curve"]
            fib = []
            for g in range(4):
                fib.append(combine(vs[:, g], es[:, g]))
            allv = np.array([f[0] for f in fib]); alle = np.array([f[1] for f in fib])
            tot = combine(allv, alle)
            snr = np.nanmedian(sn, axis=0) * np.sqrt(2.15)
            row = dict(arm=E.ARMS[arm], kind=kind, data=name, mid_ut=model[name.split(" vs ")[0].split("+")[0]]["mid_ut"],
                       expected_model_ms="" if not np.isfinite(expected) else f"{expected:.1f}",
                       measured_ms=f"{tot[0]:.1f}", err_ms=f"{tot[1]:.1f}",
                       measured_minus_model_ms="" if not np.isfinite(expected) else f"{tot[0] - expected:.1f}")
            for k in range(4):
                g = E.FIBER_INDEX[arm][k]
                row[f"F{k + 1}_ms"] = f"{fib[g][0]:.1f} +- {fib[g][1]:.1f} ({fib[g][2]})"
                row[f"F{k + 1}_sn_res"] = f"{snr[g]:.1f}"
            table.append(row)
            if region == "solar" and kind in CCF_KINDS:
                ccf_store.setdefault((arm, kind), []).append((name, curves, expected))
            curve_meta.append((E.ARMS[arm], kind, name, expected)); curve_list.append(curves)
            print(f"{E.ARMS[arm]:4s} {kind:44s} {name[:40]:40s} expected {row['expected_model_ms']:>7s}  measured {tot[0]:8.1f} +- {tot[1]:6.1f} m/s  "
                  f"per fiber F1-F4: {[row[f'F{k + 1}_ms'].split(' (')[0] for k in range(4)]}", flush=True)

    with open(os.path.join(outdir, "velocity_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys())); w.writeheader(); w.writerows(table)
    with open(os.path.join(outdir, "velocity_per_order.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_order[0].keys())); w.writeheader(); w.writerows(per_order)

    for arm in ("r", "b"):
        kinds = ["BL visit vs BL visit 1", "SKY vs BL(t)", "DL vs BL(t)", "DL-SKY vs BL(t)"]
        fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharex=True)
        cmap = plt.get_cmap("viridis")
        use = [E.FIBER_INDEX[arm][k] for k in range(3)]          # F1-F3; F4 is the faintest fiber
        for ax, kind in zip(axs, kinds):
            items = ccf_store.get((arm, kind), [])
            for j, (name, curves, exp_) in enumerate(items):
                c = curves[use].sum(0)
                d = c - np.nanmin(c)
                y = 1.0 - d / np.nanmax(d)
                col = cmap(j / max(len(items) - 1, 1))
                ax.plot(VCOARSE, y, color=col, lw=1.2, label=name.split("+")[0][-7:])
                vmin = VCOARSE[int(np.nanargmin(c))]
                if np.isfinite(exp_):
                    ax.axvline(exp_, color=col, ls=":", lw=0.9)
            ax.axvline(0, color="k", lw=0.5)
            ax.set_title(kind, fontsize=10)
            ax.set_xlabel("Velocity Relative to BL Template (m/s)")
            ax.legend(fontsize=7)
        axs[0].set_ylabel("1 - Delta chi^2 / max (Fibers F1-F3, All Orders)")
        fig.suptitle(f"{E.ARMS[arm]} Arm: Solar-Line Template Fits Against the Bright Limb (Dotted = Model Expectation)")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "qa", f"ccf_peaks_{arm}.png"), dpi=110)
        plt.close(fig)
    np.savez(f"{E.ROOT}/work/velocity_fits.npz", vgrid=VCOARSE, curves=np.array(curve_list),
             curve_arm=np.array([m[0] for m in curve_meta]), curve_kind=np.array([m[1] for m in curve_meta]),
             curve_data=np.array([m[2] for m in curve_meta]), curve_expected=np.array([m[3] for m in curve_meta], float))
    print("wrote velocity_table.csv, velocity_per_order.csv, qa/ccf_peaks_*.png")


if __name__ == "__main__":
    main(sys.argv[1])
