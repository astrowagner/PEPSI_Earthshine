#!/usr/bin/env python3
"""Test whether SKY can be replaced by a smooth multiple of BL in the earthshine spectrum, and what S/N that would give.

SKY (moonlight scattered in the air and the instrument) has, apart from
airglow and telluric lines, the spectrum of BL times a smooth function of
wavelength, unless rotational Raman scattering in the air fills in the solar
lines of the scattered light (the Ring effect) or the line-spread functions
of SKY and BL differ. SKY's noise is the largest term in the error of ES
(diag_far_sky.py), so a noiseless SKY model would raise the S/N. For each
SKY visit j, with BL interpolated to its time t_j (es_common.interp_time):

1. r = SKY_j / BL(t_j) per fiber group; r_s = r smoothed along the order
   (running median over SM_MED rows, then a running mean over SM_MEAN rows;
   telluric, airglow and non-finite rows interpolated over first); model
   M_j = r_s BL(t_j); residual delta = SKY_j / M_j - 1 with error
   sqrt(var SKY_j) / M_j.
2. BL line depth d = 1 - BL / BL_c, with BL_c the running CONT_PCT
   percentile of BL over CONT_WIN rows. delta is averaged in bins of d
   (inverse-variance weights, band rows of all orders, the target fiber
   groups F2 and F3 and all SKY visits), its chi^2 per row is given for
   continuum rows (d < 0.05) and deep-line rows (d > 0.5), and rho is fitted
   in delta = rho d / (1 - d): the shape a line takes when a fraction rho of
   the scattered light is redistributed in wavelength (Ring filling-in).
3. ES of F2 + F3 with each SKY visit replaced by M_j (variance
   r_s^2 var BL(t_j), counted as independent), f re-derived per fiber image
   (diag_far_sky.f_per_group), FAR as observed: S/N per resolution element
   with the true error (diag_far_sky.es_errors, sn_res) against the
   observed-SKY version, the level of ES (band means summed over orders)
   relative to it, the rms per-row difference in units of its true error,
   and the difference model - observed averaged in bins of the BL line
   depth (weights 1 / SKY term of the observed version's variance), relative
   to the mean ES of the bin and in units of its error: a bias that grows
   with line depth would show here.

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 diag_sky_model.py OUT_CSV

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder (environment variable ES_ROOT, read by es_common.py).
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
from scipy.ndimage import median_filter, uniform_filter1d, percentile_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402
import diag_far_sky as DF  # noqa: E402

SM_MED = 301                 # rows, running median of SKY/BL (my pick)
SM_MEAN = 101                # rows, running mean after it (my pick)
CONT_PCT, CONT_WIN = 95, 301     # BL continuum: running percentile and its window, rows (my picks)
D_EDGES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.95)   # bins of the BL line depth


def smooth_ratio(r, bad):
    """Return a ratio spectrum smoothed along each order: running median, then running mean, bad rows interpolated over.

    Parameters
    ----------
    r : ndarray, shape (o, 4, n)
        Ratio spectrum of o orders, 4 fiber groups and n rows.
    bad : ndarray of bool, shape (o, 4, n)
        Rows left out of the smoothing (interpolated over).

    Returns
    -------
    ndarray, shape (o, 4, n)
        Smoothed ratio; NaN where r is NaN, and for an order and group with
        fewer than 1000 usable rows.
    """
    out = np.full(r.shape, np.nan)
    rows = np.arange(r.shape[-1])
    for i in range(r.shape[0]):
        for g in range(r.shape[1]):
            x = r[i, g]
            ok = np.isfinite(x) & ~bad[i, g]
            if ok.sum() < 1000:
                continue
            filled = np.where(ok, x, np.interp(rows, rows[ok], x[ok]))
            s = uniform_filter1d(median_filter(filled, size=SM_MED, mode="nearest"), size=SM_MEAN, mode="nearest")
            out[i, g] = np.where(np.isfinite(x), s, np.nan)
    return out


def line_depth(bl):
    """Return the line depth 1 - BL / BL_c, with BL_c the running CONT_PCT percentile of BL along each order.

    Parameters
    ----------
    bl : ndarray, shape (..., n)
        BL spectrum, n rows along the last axis.

    Returns
    -------
    ndarray, shape (..., n)
        Line depth; NaN where BL is not finite.
    """
    flat = bl.reshape(-1, bl.shape[-1])
    d = np.full(flat.shape, np.nan)
    rows = np.arange(flat.shape[-1])
    for k, x in enumerate(flat):
        ok = np.isfinite(x)
        if ok.sum() < 1000:
            continue
        filled = np.where(ok, x, np.interp(rows, rows[ok], x[ok]))
        c = percentile_filter(filled, CONT_PCT, size=CONT_WIN, mode="nearest")
        d[k] = np.where(ok, 1.0 - x / c, np.nan)
    return d.reshape(bl.shape)


def binned(y, w, d, sel):
    """Return the inverse-variance weighted mean of y in bins of the line depth.

    Parameters
    ----------
    y, w, d : ndarray
        Values, weights (1 / variance) and line depths, all the same shape.
    sel : ndarray of bool
        Elements used.

    Returns
    -------
    list of tuple
        Per bin of D_EDGES: (lower edge, upper edge, number of elements,
        weighted mean, its error).
    """
    out = []
    for a, b in zip(D_EDGES[:-1], D_EDGES[1:]):
        s = sel & (d >= a) & (d < b)
        sw = w[s].sum()
        out.append((a, b, int(s.sum()), float((w[s] * y[s]).sum() / sw) if sw > 0 else np.nan, float(1.0 / np.sqrt(sw)) if sw > 0 else np.nan))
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
        wave = E.wavecal(arm)["wave"]
        tm = T.telluric_mask(wave, arm)
        gs = T.es_groups(arm)
        frames, far = T.load_frames(rows, arm)
        ag = T.airglow_rows(far["flux"], far["var"])
        fe = T.fiber_fe(arm)
        sky_v = E.visits(rows, arm, "SKY")
        bl_v = E.visits(rows, arm, "BL")
        wk = DF.frame_sky_weights(frames, [x["mjd"] for x in sky_v])
        band = np.zeros(tm.shape, bool)
        band[..., T.ROWS_C] = True
        band &= ~tm & ~ag
        # 1-2. residuals of the smooth model of each SKY visit
        models, ys, ws, ds = [], [], [], []
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            for sv in sky_v:
                bl, blv, _, _ = E.interp_time(sv["mjd"], [x["mjd"] for x in bl_v], [x["flux"] for x in bl_v], [x["var"] for x in bl_v])
                r = sv["flux"] / bl
                rs = smooth_ratio(r, tm | ag)
                m = rs * bl
                models.append(dict(flux=m, var=rs ** 2 * blv))
                ys.append(sv["flux"] / m - 1.0)
                ws.append(m ** 2 / sv["var"])
                ds.append(line_depth(bl))
        y, w, d = np.array(ys), np.array(ws), np.array(ds)                       # shape (J, o, 4, n)
        sel = np.broadcast_to(band, y.shape).copy()
        sel[:, :, [g for g in range(4) if g not in gs]] = False
        sel &= np.isfinite(y) & np.isfinite(w) & np.isfinite(d) & (w > 0)
        for a, b, n, mu, er in binned(y, w, d, sel):
            add(arm, "SKY / smooth model - 1", f"line depth {a:.2f}-{b:.2f} ({n} rows)", f"{mu:+.5f} +- {er:.5f}")
        for lab, s in (("continuum rows, d < 0.05", sel & (d < 0.05)), ("deep-line rows, d > 0.5", sel & (d > 0.5))):
            add(arm, "SKY / smooth model - 1", f"chi2 per row about 0, {lab}", float(np.mean(y[s] ** 2 * w[s])))
        sf = sel & (d >= D_EDGES[0]) & (d < D_EDGES[-1])
        x = d[sf] / (1.0 - d[sf])
        rho = float(np.sum(w[sf] * x * y[sf]) / np.sum(w[sf] * x ** 2))
        add(arm, "SKY / smooth model - 1", f"rho fitted in delta = rho d / (1 - d), {D_EDGES[0]} <= d < {D_EDGES[-1]}",
            f"{rho:+.5f} +- {1.0 / np.sqrt(np.sum(w[sf] * x ** 2)):.5f}")
        # 3. ES with the SKY models in place of the SKY visits
        fr_m = []
        for k, fr in enumerate(frames):
            s = sum(wt * models[j]["flux"] for j, wt in wk[k].items())
            sv_ = sum(wt ** 2 * models[j]["var"] for j, wt in wk[k].items())
            fr_m.append(dict(fr, sky=s, sky_var=sv_))
        sky_m = [dict(sv, flux=mo["flux"], var=mo["var"]) for sv, mo in zip(sky_v, models)]
        f_obs = DF.f_per_group(frames, far["flux"], ag, tm, fe)
        f_mod = DF.f_per_group(fr_m, far["flux"], ag, tm, fe)
        add(arm, "ES with SKY model", "f of F2, F3, observed SKY / SKY model", " / ".join(", ".join(f"{fv[g]:.4f}" for g in gs) for fv in (f_obs, f_mod)))
        ro = DF.es_errors(frames, far["flux"], far["var"], ag, f_obs, wave, gs, sky_v, wk)
        rm = DF.es_errors(fr_m, far["flux"], far["var"], ag, f_mod, wave, gs, sky_m, wk)
        ok = DF.sum_rows(wave, tm, ro["es"], rm["es"], ro["v_true"], rm["v_true"], ro["bl"])
        add(arm, "ES with SKY model", "S/N per res. element, true error, observed SKY", DF.sn_res(ro["es"], np.sqrt(ro["v_true"]), ro["bl"], ok))
        add(arm, "ES with SKY model", "S/N per res. element, true error, SKY model", DF.sn_res(rm["es"], np.sqrt(rm["v_true"]), rm["bl"], ok))
        add(arm, "ES with SKY model", "share of the SKY-model term in the true variance (median)", float(np.median((rm["v_sky"] / rm["v_true"])[ok])))
        lv = sum(rm["es"][i, ok[i]].mean() for i in range(ok.shape[0]) if ok[i].any())
        lr = sum(ro["es"][i, ok[i]].mean() for i in range(ok.shape[0]) if ok[i].any())
        add(arm, "ES with SKY model", "level of ES, SKY model / observed SKY", float(lv / lr))
        dd = rm["es"] - ro["es"]
        add(arm, "ES with SKY model", "rms per-row difference, model - observed, in true errors of observed",
            float(np.sqrt(np.mean((dd / np.sqrt(ro["v_true"]))[ok] ** 2))))
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            dbl = line_depth(ro["bl"])
            wd = 1.0 / ro["v_sky"]
        s2 = ok & np.isfinite(dbl) & np.isfinite(wd) & (wd > 0) & np.isfinite(dd)
        for (a, b, n, mu, er), (_, _, _, lev, _) in zip(binned(dd, wd, dbl, s2), binned(ro["es"], wd, dbl, s2)):
            add(arm, "ES model - observed, by BL line depth", f"line depth {a:.2f}-{b:.2f} ({n} rows)",
                f"{mu / lev:+.4f} +- {er / abs(lev):.4f} of ES ({mu / er:+.1f} sigma)")
    with open(out_csv, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["arm", "part", "quantity", "value"])
        w_.writeheader()
        w_.writerows(out)
    for r in out:
        print(f"{r['arm']:4s} | {r['part']} | {r['quantity']}: {r['value']}")


if __name__ == "__main__":
    main(sys.argv[1])
