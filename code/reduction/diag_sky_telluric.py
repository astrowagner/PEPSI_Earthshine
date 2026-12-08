#!/usr/bin/env python3
"""Add telluric and solar-line terms to the smooth SKY model and test the earthshine spectrum made with it, with BL noise kept out of the line indicators.

diag_sky_model.py replaces each SKY visit j by r_s BL(t_j), with r_s the
order-smoothed ratio SKY_j / BL(t_j), and finds line-depth differences
between SKY and BL in the red arm. This script asks whether a difference
follows the telluric or the solar lines, and builds the model with it. Line
indicators made from the same BL as the model share its noise and bias both
a regression on them and any selection by them; here the two 15 s frames
of each BL visit are split: the first frames (series A, interpolated to t_j)
make the model, the second (series B) the line indicators.

1. Line indicators. For each SKY visit, order and target fiber group, the
   Kurucz (2005) flux atlas (telluric lines removed; work/atlas_kurucz.npz),
   shifted, convolved to the resolving power of work/atlas_fits.npz and
   multiplied by a cubic, is fitted to BL_B(t_j) (solar_atlas_fit.fit_one;
   telluric windows masked). T = BL_B / model, divided by its running median
   over SM_MED rows, is the telluric transmission (with the residuals of the
   solar model); x_tel = -ln T, left out where T < T_MIN. The solar line
   depth d_sol = 1 - model / its running CONT_PCT percentile over CONT_WIN
   rows is noise free; x_sol = d_sol / (1 - d_sol).
2. Fit. delta = SKY_j / (r_s BL_A(t_j)) - 1 is fitted with
   a x_tel + b x_sol + c (inverse-variance weights; band rows of all orders,
   F2 and F3, all SKY visits; d_sol < D_MAX; emission rows, where delta
   exceeds EM_SIG times its error, grown by EM_GROW rows, left out). A
   telluric path through the scattered light longer than through BL gives
   a < 0; Ring filling-in of the solar lines gives b > 0; a line-spread
   function of SKY narrower than that of BL, or an additive background
   residual subtracted from SKY, gives b < 0. a is attenuated by the noise
   of x_tel, not biased.
3. Models, each with the observed SKY kept inside the telluric windows of
   es_common.TELLURIC: the plain model r_s BL_A(t_j); the same with the
   observed SKY at the emission rows; and with the fitted terms,
   r_s BL_A(t_j) exp(a x_tel) (1 + b x_sol), r_s recomputed from
   SKY_j / (BL_A exp(a x_tel)(1 + b x_sol)), emission rows observed.
   Variance of a model: (M_j / BL_A)^2 var BL_A, counted as independent.
   ES of F2 + F3 with each model in place of SKY_j, f re-derived per fiber
   image (diag_far_sky.f_per_group), FAR as observed, errors from
   diag_far_sky.es_errors: S/N per resolution element with the true error
   (rows taken as independent, for comparison between versions), the level
   of ES relative to the observed-SKY version, the rms per-row difference in
   units of its true error against the value expected from removing the
   SKY noise alone, and the difference model - observed averaged (weights
   1 / SKY term of the observed version's variance) in bins of d_sol for
   rows with x_tel < X_TEL_SMALL and in bins of x_tel for the others,
   relative to the mean ES of each bin and in units of its error.

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 diag_sky_telluric.py OUT_CSV

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder (environment variable ES_ROOT, read by es_common.py),
    with work/atlas_kurucz.npz and work/atlas_fits.npz.
OUT_CSV : str
    Output table (columns arm, part, quantity, value).

Returns
-------
None
    Writes OUT_CSV and prints its rows.
"""
import csv
import os
import sys
import warnings
import numpy as np
from scipy.ndimage import median_filter, percentile_filter, binary_dilation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402
import diag_far_sky as DF  # noqa: E402
import diag_sky_model as SM  # noqa: E402
from solar_atlas_fit import atlas_segment, fit_one, R_ATLAS, RMARGIN, VRANGE, VSTEP  # noqa: E402

SM_MED = 301                 # rows, running median that normalizes T (my pick, as diag_sky_model.SM_MED)
CONT_PCT, CONT_WIN = 95, 301     # solar-model continuum: running percentile and its window, rows (my picks)
T_MIN = 0.05                 # rows with a telluric transmission below this are left out (my pick)
D_MAX = 0.95                 # solar line depth limit of the fit (my pick)
EM_SIG, EM_GROW = 5.0, 2     # emission rows: delta above EM_SIG sigma, grown by EM_GROW rows (my picks)
X_TEL_SMALL = 0.01           # rows below this telluric depth count as free of telluric lines (my pick)
D_EDGES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.95)          # bins of d_sol
X_EDGES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 3.0)                   # bins of x_tel


def line_terms(bl, blv, wave, arm, i, g, atlas, r_eff, vgrid):
    """Return the telluric depth x_tel and the solar line depth d_sol of a BL spectrum for one order and fiber group.

    Parameters
    ----------
    bl, blv : ndarray, shape (o, 4, n)
        BL count rates and variances, with o orders and n rows.
    wave : ndarray, shape (o, 4, n)
        Wavelengths, A (vacuum).
    arm : str
        "r" or "b".
    i, g : int
        Order index and fiber group.
    atlas : tuple of ndarray
        Kurucz atlas (vacuum wavelengths in A, flux).
    r_eff : float
        Resolving power for the atlas convolution.
    vgrid : ndarray
        Trial velocities, m/s (solar_atlas_fit).

    Returns
    -------
    x_tel : ndarray, shape (n,)
        -ln of BL / solar model, normalized by its running median (NaN where
        the model fit failed or T < T_MIN).
    d_sol : ndarray, shape (n,)
        Solar line depth of the model (NaN where the fit failed).
    ok : bool
        False if the atlas fit failed.
    """
    y, vv, w = bl[i, g], blv[i, g], wave[i, g]
    n = y.size
    good = np.isfinite(w)
    if good.sum() < 1000:
        return np.full(n, np.nan), np.full(n, np.nan), False
    mask = np.zeros(n, bool)
    mask[RMARGIN:n - RMARGIN] = True
    for a, b in E.TELLURIC[arm]:
        mask &= ~((w >= a) & (w <= b))
    lnw_a, fa = atlas_segment(atlas[0], atlas[1], np.nanmin(w), np.nanmax(w), 140.0, r_eff, R_ATLAS["kurucz"])
    res = fit_one(lnw_a, fa, np.log(np.where(good, w, np.nanmedian(w))), y, vv, mask & good, vgrid)
    if res is None:
        return np.full(n, np.nan), np.full(n, np.nan), False
    model = res["model"]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = y / model
        okt = np.isfinite(t)
        rows = np.arange(n)
        tn = t / median_filter(np.where(okt, t, np.interp(rows, rows[okt], t[okt])), size=SM_MED, mode="nearest")
        x_tel = np.where(np.isfinite(tn) & (tn >= T_MIN), -np.log(tn), np.nan)
        cont = percentile_filter(np.where(np.isfinite(model), model, np.nanmedian(model)), CONT_PCT, size=CONT_WIN, mode="nearest")
        d_sol = np.where(np.isfinite(model), 1.0 - model / cont, np.nan)
    return x_tel, d_sol, True


def binned_xy(y, w, x, sel, edges):
    """Return the inverse-variance weighted mean of y in bins of x.

    Parameters
    ----------
    y, w, x : ndarray
        Values, weights (1 / variance) and the binning variable, all the
        same shape.
    sel : ndarray of bool
        Elements used.
    edges : sequence of float
        Bin edges.

    Returns
    -------
    list of tuple
        Per bin: (lower edge, upper edge, number of elements, weighted mean,
        its error).
    """
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = sel & (x >= a) & (x < b)
        sw = w[s].sum()
        out.append((a, b, int(s.sum()), float((w[s] * y[s]).sum() / sw) if sw > 0 else np.nan,
                    float(1.0 / np.sqrt(sw)) if sw > 0 else np.nan))
    return out


def bl_series(rows, arm):
    """Return the first and the second BL frame of each visit as two time series.

    Parameters
    ----------
    rows : list of dict
        Frame log rows (es_common.frame_log()).
    arm : str
        "r" or "b".

    Returns
    -------
    dict
        "A" and "B": lists (one entry per BL visit, in time order) of dicts
        with ``mjd``, ``flux`` and ``var`` (shape (15, 4, n)) of the first
        and the second frame of the visit.
    """
    visits = {}
    for r in rows:
        if r["arm_key"] == arm and r["target"] == "BL":
            visits.setdefault(int(r["visit"]), []).append(r)
    out = {"A": [], "B": []}
    for v in sorted(visits):
        pair = sorted(visits[v], key=lambda r: r["mjd"])
        if len(pair) != 2:
            raise ValueError(f"BL visit {v} of arm {arm} has {len(pair)} frames, not 2")
        for key, r in zip(("A", "B"), pair):
            fl, va = E.load_spec(r["name"])
            out[key].append(dict(mjd=float(r["mjd"]), flux=fl, var=va))
    return out


def main(out_csv):
    """Run the three parts of the module docstring and write the table.

    Parameters
    ----------
    out_csv : str
        Output table.

    Returns
    -------
    None
        Writes out_csv and prints its rows.
    """
    rows = E.frame_log()
    za = np.load(f"{E.ROOT}/work/atlas_kurucz.npz")
    atlas = (za["wave"], za["flux"])
    zr = np.load(f"{E.ROOT}/work/atlas_fits.npz")
    vgrid = np.arange(VRANGE[0], VRANGE[1] + 1, VSTEP)
    out = []

    def add(arm, part, q, v):
        """Append one row to the output table.

        Parameters
        ----------
        arm, part, q : str
            Arm key, part of the test and quantity.
        v : float or str
            Value; a float is written with 4 significant digits.

        Returns
        -------
        None
            Appends a dict to the enclosing list ``out``.
        """
        out.append(dict(arm=E.ARMS[arm], part=part, quantity=q, value=f"{v:.4g}" if isinstance(v, float) else v))

    for arm in ("r", "b"):
        r_eff = float(zr[f"r_use_{arm}"])
        wave = E.wavecal(arm)["wave"]
        tm = T.telluric_mask(wave, arm)
        gs = T.es_groups(arm)
        frames, far = T.load_frames(rows, arm)
        ag = T.airglow_rows(far["flux"], far["var"])
        fe = T.fiber_fe(arm)
        sky_v = E.visits(rows, arm, "SKY")
        bls = bl_series(rows, arm)
        wk = DF.frame_sky_weights(frames, [x["mjd"] for x in sky_v])
        nord = wave.shape[0]
        band = np.zeros(tm.shape, bool)
        band[..., T.ROWS_C] = True
        band &= ~tm & ~ag
        tgt = np.zeros(4, bool)
        tgt[gs] = True
        # 1. line indicators from BL_B, plain model from BL_A, emission rows
        vis = []
        nfail = 0
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            for sv in sky_v:
                ia = E.interp_time(sv["mjd"], [x["mjd"] for x in bls["A"]], [x["flux"] for x in bls["A"]], [x["var"] for x in bls["A"]])
                ib = E.interp_time(sv["mjd"], [x["mjd"] for x in bls["B"]], [x["flux"] for x in bls["B"]], [x["var"] for x in bls["B"]])
                bla, blva, blb, blvb = ia[0], ia[1], ib[0], ib[1]
                xt = np.full(bla.shape, np.nan)
                ds = np.full(bla.shape, np.nan)
                for i in range(nord):
                    for g in gs:
                        xt[i, g], ds[i, g], okf = line_terms(blb, blvb, wave, arm, i, g, atlas, r_eff, vgrid)
                        nfail += 0 if okf else 1
                rs = SM.smooth_ratio(sv["flux"] / bla, tm | ag)
                m0 = rs * bla
                y = sv["flux"] / m0 - 1.0
                w = m0 ** 2 / sv["var"]
                em = np.zeros(bla.shape, bool)
                for i in range(nord):
                    for g in gs:
                        em[i, g] = binary_dilation(np.nan_to_num(y[i, g] * np.sqrt(w[i, g]), nan=0.0) > EM_SIG, iterations=EM_GROW)
                vis.append(dict(bla=bla, blva=blva, xt=xt, ds=ds, rs=rs, y=y, w=w, em=em, sky=sv["flux"], var=sv["var"]))
        add(arm, "line indicators", f"atlas fits that failed (of {len(sky_v) * nord * len(gs)})", str(nfail))
        add(arm, "line indicators", "resolving power of the atlas convolution", f"{r_eff:.0f}")
        frac_em = np.mean([v["em"][:, gs][band[:, gs]].mean() for v in vis])
        add(arm, "line indicators", f"emission rows (delta > {EM_SIG:g} sigma, grown {EM_GROW}), fraction of band rows", float(frac_em))
        # 2. fit delta = a x_tel + b x_sol + c
        Y, Wt, Xt, Xs = [], [], [], []
        with np.errstate(invalid="ignore", divide="ignore"):
            for v in vis:
                xs = v["ds"] / (1.0 - v["ds"])
                sel = band & tgt[None, :, None] & ~v["em"]
                sel &= np.isfinite(v["y"]) & np.isfinite(v["w"]) & (v["w"] > 0) & np.isfinite(v["xt"]) & np.isfinite(xs) & (v["ds"] < D_MAX)
                Y.append(v["y"][sel]); Wt.append(v["w"][sel]); Xt.append(v["xt"][sel]); Xs.append(xs[sel])
        Y, Wt, Xt, Xs = map(np.concatenate, (Y, Wt, Xt, Xs))
        A = np.stack([Xt, Xs, np.ones_like(Xt)], axis=1)
        Aw = A * Wt[:, None]
        cov = np.linalg.inv(A.T @ Aw)
        coef = cov @ (Aw.T @ Y)
        chi2r = float(np.sum(Wt * (Y - A @ coef) ** 2) / (Y.size - 3))
        err = np.sqrt(np.diag(cov) * max(chi2r, 1.0))
        a_t, b_s, c0 = (float(x) for x in coef)
        add(arm, "fit of SKY / smooth model - 1", f"rows ({len(sky_v)} SKY visits, F2 and F3)", str(Y.size))
        add(arm, "fit of SKY / smooth model - 1", "a (per unit telluric depth x_tel)", f"{a_t:+.5f} +- {err[0]:.5f}")
        add(arm, "fit of SKY / smooth model - 1", "b (per unit solar x_sol = d/(1-d))", f"{b_s:+.5f} +- {err[1]:.5f}")
        add(arm, "fit of SKY / smooth model - 1", "c (offset)", f"{c0:+.5f} +- {err[2]:.5f}")
        add(arm, "fit of SKY / smooth model - 1", "reduced chi2 (errors above scaled by its square root if > 1)", chi2r)
        # 3. ES with the models in place of SKY
        f_obs = DF.f_per_group(frames, far["flux"], ag, tm, fe)
        ro = DF.es_errors(frames, far["flux"], far["var"], ag, f_obs, wave, gs, sky_v, wk)
        with np.errstate(invalid="ignore", divide="ignore"):
            xt_s = np.array([T.onto(vis[0]["xt"], wave, i, [gs[0]]) for i in range(nord)])
            ds_s = np.array([T.onto(vis[0]["ds"], wave, i, [gs[0]]) for i in range(nord)])
            wd = 1.0 / ro["v_sky"]
        for label, (aa, bb, use_em) in (("plain model", (0.0, 0.0, False)), ("plain model, emission rows observed", (0.0, 0.0, True)),
                                        ("model with the fitted terms, emission rows observed", (a_t, b_s, True))):
            models = []
            with np.errstate(invalid="ignore", divide="ignore"):
                for v in vis:
                    shape = np.exp(aa * np.nan_to_num(v["xt"])) * (1.0 + bb * np.nan_to_num(v["ds"] / (1.0 - v["ds"])))
                    rs = SM.smooth_ratio(v["sky"] / (v["bla"] * shape), tm | ag) if (aa or bb) else v["rs"]
                    mflux = rs * v["bla"] * shape
                    mvar = (mflux / v["bla"]) ** 2 * v["blva"]
                    keep = tm | (v["em"] if use_em else False)
                    models.append(dict(flux=np.where(keep, v["sky"], mflux), var=np.where(keep, v["var"], mvar)))
            fr_m = [dict(fr, sky=sum(wt * models[j]["flux"] for j, wt in wk[k].items()),
                         sky_var=sum(wt ** 2 * models[j]["var"] for j, wt in wk[k].items())) for k, fr in enumerate(frames)]
            sky_m = [dict(sv, flux=mo["flux"], var=mo["var"]) for sv, mo in zip(sky_v, models)]
            f_mod = DF.f_per_group(fr_m, far["flux"], ag, tm, fe)
            rm = DF.es_errors(fr_m, far["flux"], far["var"], ag, f_mod, wave, gs, sky_m, wk)
            ok = DF.sum_rows(wave, tm, ro["es"], rm["es"], ro["v_true"], rm["v_true"], ro["bl"])
            add(arm, label, "f of F2, F3", ", ".join(f"{f_mod[g]:.4f}" for g in gs))
            add(arm, label, "S/N per res. element, true error (rows independent): observed SKY / model",
                f"{DF.sn_res(ro['es'], np.sqrt(ro['v_true']), ro['bl'], ok):.3f} / {DF.sn_res(rm['es'], np.sqrt(rm['v_true']), rm['bl'], ok):.3f}")
            lv = sum(rm["es"][i, ok[i]].mean() for i in range(nord) if ok[i].any())
            lr = sum(ro["es"][i, ok[i]].mean() for i in range(nord) if ok[i].any())
            add(arm, label, "level of ES, model / observed SKY", float(lv / lr))
            dd = rm["es"] - ro["es"]
            with np.errstate(invalid="ignore", divide="ignore"):
                add(arm, label, "rms per-row difference in true errors of the observed version (SKY noise alone would give the next line)",
                    float(np.sqrt(np.mean((dd / np.sqrt(ro["v_true"]))[ok] ** 2))))
                add(arm, label, "sqrt of the median SKY share of the observed version's variance",
                    float(np.sqrt(np.median((ro["v_sky"] / ro["v_true"])[ok]))))
            s0 = ok & np.isfinite(dd) & np.isfinite(wd) & (wd > 0) & np.isfinite(xt_s) & np.isfinite(ds_s)
            for sel, x, edges, nm in ((s0 & (xt_s < X_TEL_SMALL), ds_s, D_EDGES, "d_sol (rows with x_tel < 0.01)"),
                                      (s0 & (xt_s >= X_TEL_SMALL), xt_s, X_EDGES, "x_tel (rows with x_tel >= 0.01)")):
                for (lo, hi, n_, mu, er), (_, _, _, lev, _) in zip(binned_xy(dd, wd, x, sel, edges), binned_xy(ro["es"], wd, x, sel, edges)):
                    if n_ == 0:
                        continue
                    add(arm, f"{label}: ES model - observed by {nm}", f"{lo:g}-{hi:g} ({n_} rows)",
                        f"{mu / lev:+.4f} +- {er / abs(lev):.4f} of ES ({mu / er:+.1f} sigma)")
    with open(out_csv, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["arm", "part", "quantity", "value"])
        w_.writeheader()
        w_.writerows(out)
    for r in out:
        print(f"{r['arm']:4s} | {r['part']} | {r['quantity']}: {r['value']}")


if __name__ == "__main__":
    main(sys.argv[1])
