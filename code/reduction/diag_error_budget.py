#!/usr/bin/env python3
"""Check the error of the five-frame mean ES by Monte Carlo, and the S/N each fiber image and a denser SKY sequence would give.

1. Monte Carlo check of the variance of the mean with shared SKY and FAR
   frames (as diag_far_sky.es_errors, here in one fiber group's own rows, so
   that no interpolation onto another group's wavelengths enters): for
   fiber group F2 of each arm and orders MC_ORDERS, N_MC noise realizations
   of every DL, SKY and FAR frame (Gaussian with the frames' variances; BL
   noiseless) are run through ES_k = E_k / BL_k, with
   E_k = (DL_k - SKY(t_k)) - (f - 1)(SKY(t_k) - FAR) and SKY(t_k) the
   time interpolation of es_common.interp_time, and through the mean over
   the K DL frames. The scatter of the mean over the realizations is compared
   with the analytic variance with each frame counted once ("true") and with
   the pipeline's form (err_prop^2). A second Monte Carlo (mc_pipeline)
   repeats this for F2 + F3 exactly as turnbull_earthshine computes it,
   with each group interpolated onto group 0's wavelengths: it gives the
   per-row scatter, that of 2- and 20-row bin means against the true error
   with rows taken as independent (interpolation correlates neighboring
   rows), and the frame-to-frame error (std over the frames / sqrt(K)) that
   the noise model predicts, against the observed one. Because the ES level
   changes from frame to frame (the pointing moved), a third run adds that
   change as a signal (each frame's band level relative to the mean, times
   the mean ES smoothed over SIG_SMOOTH rows) to predict the observed
   frame-to-frame error.
2. S/N per resolution element (true error, as diag_far_sky.sn_res) of the ES
   of each fiber image alone, of F2 + F3 (the spectrum of
   turnbull_earthshine), and of all four fiber images combined with
   inverse-variance weights after scaling each to the F2 + F3 level; and the
   ES level of each fiber image relative to F2 + F3 (band means summed over
   orders). The four fiber images see different spots on the dark limb, so
   their ES levels may differ by the albedo of the spots; the combination
   tests the S/N, not whether the spectra agree. For F2 + F3 also the S/N
   per resolution element over the 2-row-bin Monte Carlo factor, and the S/N
   per 1 A bin (sn_per_aa).
3. Projection for later runs: the S/N of F2 + F3 if each DL frame had its
   own SKY frame of 600 s (variance of the mean of the 600 s SKY visits, no
   sharing between DL frames), all else as observed.

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 diag_error_budget.py TURNBULL_DIR OUT_CSV

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder (environment variable ES_ROOT, read by es_common.py).
TURNBULL_DIR : str
    Folder with turnbull_es_<arm>.npz (turnbull_earthshine.py).
OUT_CSV : str
    Output table (columns arm, fiber, quantity, value).

Returns
-------
None
    Writes OUT_CSV and prints its rows.
"""
import csv
import os
import sys
import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402
import diag_far_sky as DF  # noqa: E402

N_MC = 2000                  # noise realizations of the Monte Carlo check
MC_CHUNK = 200               # realizations per batch (memory)
MC_ORDERS = (6, 7, 8)        # order indices of the Monte Carlo check (central orders of both arms)
SIG_SMOOTH = 101             # rows, running median of the mean ES used as the signal template (my pick)
SEED = 20261130


def mc_check(frames, far, sky_v, wk, f, g, orders, tm, ag, rng):
    """Return the Monte Carlo scatter of the mean ES of one fiber group over the analytic true and pipeline errors.

    Parameters
    ----------
    frames : list of dict
        turnbull_earthshine.load_frames() output, K DL frames.
    far : dict
        FAR frame (``var``, shape (o, 4, n)).
    sky_v : list of dict
        SKY visits (es_common.visits), J of them.
    wk : list of dict
        diag_far_sky.frame_sky_weights() output.
    f : float
        f of the fiber group.
    g : int
        Fiber group.
    orders : sequence of int
        Order indices tested.
    tm, ag : ndarray of bool, shape (o, 4, n)
        Telluric and airglow rows.
    rng : numpy.random.Generator
        Random numbers.

    Returns
    -------
    tuple of float
        Medians over the band rows of the tested orders of sigma_MC / sqrt(true
        variance) and sigma_MC / err_prop, where sigma_MC is the scatter of the
        mean ES over N_MC realizations.
    """
    K, J = len(frames), len(sky_v)
    W = np.array([[wk[k].get(j, 0.0) for j in range(J)] for k in range(K)])          # shape (K, J)
    r_true, r_prop = [], []
    for i in orders:
        B = np.array([fr["bl"][i, g] for fr in frames])                                 # shape (K, n)
        dv = np.array([fr["dl_var"][i, g] for fr in frames])
        sv = np.array([x["var"][i, g] for x in sky_v])                                  # shape (J, n)
        fv = far["var"][i, g]
        v_true = (np.sum(dv / B ** 2, 0) / K ** 2 + f ** 2 * np.sum(sv * (W.T @ (1.0 / B) / K) ** 2, 0)
                  + (f - 1.0) ** 2 * fv * (np.sum(1.0 / B, 0) / K) ** 2)
        v_prop = np.sum((dv + f ** 2 * (W ** 2 @ sv) + (f - 1.0) ** 2 * fv) / B ** 2, 0) / K ** 2
        s1 = s2 = 0.0
        for _ in range(N_MC // MC_CHUNK):
            nd = rng.standard_normal((MC_CHUNK, K, dv.shape[-1])) * np.sqrt(dv)
            ns = rng.standard_normal((MC_CHUNK, J, dv.shape[-1])) * np.sqrt(sv)
            nf = rng.standard_normal((MC_CHUNK, 1, dv.shape[-1])) * np.sqrt(fv)
            S = np.einsum("kj,rjn->rkn", W, ns)
            es = np.mean(((nd - S) - (f - 1.0) * (S - nf)) / B, axis=1)
            s1 = s1 + es.sum(0); s2 = s2 + (es ** 2).sum(0)
        var_mc = s2 / N_MC - (s1 / N_MC) ** 2
        ok = DF.band_mask(tm, ag, i, g, v_true, v_prop, var_mc)
        r_true.append(np.sqrt(var_mc[ok] / v_true[ok])); r_prop.append(np.sqrt(var_mc[ok] / v_prop[ok]))
    return float(np.median(np.concatenate(r_true))), float(np.median(np.concatenate(r_prop)))


def interp_weights(wg, w0):
    """Return the linear-interpolation indices and weights that np.interp(w0, wg, x, left=nan, right=nan) uses.

    Parameters
    ----------
    wg : ndarray, shape (n,)
        Wavelengths of the input rows (any order).
    w0 : ndarray, shape (n,)
        Target wavelengths.

    Returns
    -------
    order : ndarray of int, shape (n,)
        Sorting index of wg (input values are taken as x[order]).
    idx : ndarray of int, shape (n,)
        Lower neighbor of each target in the sorted input.
    p : ndarray, shape (n,)
        Weight of the upper neighbor; NaN for targets outside the input range.
    """
    order = np.argsort(wg)
    ws = wg[order]
    idx = np.clip(np.searchsorted(ws, w0) - 1, 0, len(ws) - 2)
    p = (w0 - ws[idx]) / (ws[idx + 1] - ws[idx])
    p = np.where((w0 < ws[0]) | (w0 > ws[-1]), np.nan, np.clip(p, 0.0, 1.0))
    return order, idx, p


def mc_pipeline(frames, far, sky_v, wk, fvec, gs, wave, orders, tm, ag, rng, bins=(2, 20), signal=None, n_mc=N_MC):
    """Return Monte Carlo noise statistics of the mean ES of the summed fiber groups, computed as turnbull_earthshine does.

    Each realization draws Gaussian noise for every DL, SKY and FAR frame of
    the groups gs (with the frames' variances; BL noiseless), forms
    E_k = (DL_k - SKY(t_k)) - (f - 1)(SKY(t_k) - FAR) with airglow rows NaN,
    interpolates each group onto the wavelengths of group 0 and sums them
    (turnbull_earthshine.onto), divides by the summed BL and takes the mean
    and the frame-to-frame error (std with ddof 1 over sqrt(K)) over the K DL
    frames.

    Parameters
    ----------
    frames, far, sky_v, wk : as mc_check
        DL frames, FAR frame, SKY visits and SKY interpolation weights.
    fvec : ndarray, shape (4,)
        f per fiber group.
    gs : list of int
        Fiber groups summed.
    wave : ndarray, shape (o, 4, n)
        Wavelengths, A.
    orders : sequence of int
        Order indices tested.
    tm, ag : ndarray of bool, shape (o, 4, n)
        Telluric and airglow rows.
    rng : numpy.random.Generator
        Random numbers.
    bins : tuple of int, default (2, 20)
        Widths (rows) of the non-overlapping bins whose means are tested.
    signal : dict or None, default None
        Order index -> ES signal of each DL frame (ndarray, shape (K, n)),
        added to every realization; None for noise alone. A signal that
        changes from frame to frame enters the frame-to-frame error.
    n_mc : int, default N_MC
        Number of realizations (a multiple of MC_CHUNK).

    Returns
    -------
    dict
        Medians over the band rows (bins) of the tested orders: ``row_true``
        and ``row_prop``, sigma_MC over sqrt(v_true) and over err_prop per
        row (diag_far_sky.es_errors, which interpolates variances
        linearly); ``bin<w>_true``, the scatter of w-row bin means over the
        error predicted from v_true with rows taken as independent;
        ``rms_over_prop``, the expected frame-to-frame error over err_prop.
    """
    K, J = len(frames), len(sky_v)
    W = np.array([[wk[k].get(j, 0.0) for j in range(J)] for k in range(K)])
    full = DF.es_errors(frames, far["flux"], far["var"], ag, fvec, wave, gs, sky_v, wk)
    acc = {k: [] for k in ["row_true", "row_prop", "rms_over_prop"] + [f"bin{b}_true" for b in bins]}
    for i in orders:
        n = wave.shape[-1]
        B = np.array([T.onto(fr["bl"], wave, i, gs) for fr in frames])
        geo = {g: interp_weights(wave[i, g], wave[i, 0]) for g in gs}
        s1 = s2 = r2 = 0.0
        bs1 = {b: 0.0 for b in bins}; bs2 = {b: 0.0 for b in bins}
        for _ in range(n_mc // MC_CHUNK):
            tot = 0.0
            for g in gs:
                dv = np.array([fr["dl_var"][i, g] for fr in frames]); sv = np.array([x["var"][i, g] for x in sky_v])
                nd = rng.standard_normal((MC_CHUNK, K, n)) * np.sqrt(dv)
                ns = rng.standard_normal((MC_CHUNK, J, n)) * np.sqrt(sv)
                nf = rng.standard_normal((MC_CHUNK, 1, n)) * np.sqrt(far["var"][i, g])
                S = np.einsum("kj,rjn->rkn", W, ns)
                e = np.where(ag[i, g], np.nan, (nd - S) - (fvec[g] - 1.0) * (S - nf))
                o, idx, p = geo[g]
                es_ = e[..., o]
                tot = tot + (1.0 - p) * es_[..., idx] + p * es_[..., idx + 1]
            es = tot / B if signal is None else tot / B + signal[i]
            m = es.mean(axis=1)
            s1 = s1 + m.sum(0); s2 = s2 + (m ** 2).sum(0)
            r2 = r2 + (es.std(axis=1, ddof=1) ** 2 / K).sum(0)
            for b in bins:
                nb = n // b
                mb = m[:, :nb * b].reshape(MC_CHUNK, nb, b).mean(axis=2)
                bs1[b] = bs1[b] + mb.sum(0); bs2[b] = bs2[b] + (mb ** 2).sum(0)
        var_mc = s2 / n_mc - (s1 / n_mc) ** 2
        ok = DF.band_mask(tm, ag, i, 0, var_mc, full["v_true"][i], full["v_prop"][i])
        acc["row_true"].append(np.sqrt(var_mc[ok] / full["v_true"][i, ok]))
        acc["row_prop"].append(np.sqrt(var_mc[ok] / full["v_prop"][i, ok]))
        acc["rms_over_prop"].append(np.sqrt((r2 / n_mc)[ok] / full["v_prop"][i, ok]))
        for b in bins:
            nb = n // b
            vb = bs2[b] / n_mc - (bs1[b] / n_mc) ** 2
            pred = full["v_true"][i, :nb * b].reshape(nb, b).sum(axis=1) / b ** 2
            okb = ok[:nb * b].reshape(nb, b).all(axis=1) & np.isfinite(vb) & np.isfinite(pred)
            acc[f"bin{b}_true"].append(np.sqrt(vb[okb] / pred[okb]))
    return {k: float(np.median(np.concatenate(v))) for k, v in acc.items()}


def sn_per_aa(es, err, bl, ok, wave0):
    """Return the median over orders of the S/N per 1 A bin, with rows taken as independent.

    Parameters
    ----------
    es, err, bl : ndarray, shape (o, n)
        Mean ES, its per-row error and the mean summed BL (weights).
    ok : ndarray of bool, shape (o, n)
        Band rows (diag_far_sky.sum_rows).
    wave0 : ndarray, shape (o, n)
        Wavelengths of the rows (group 0), A.

    Returns
    -------
    float
        Median over orders of (BL-weighted mean ES) / median(err) * sqrt(m),
        with m = 1 A over the median wavelength step of the order's band rows.
    """
    disp = np.abs(np.gradient(wave0, axis=1))
    s = [np.sum(bl[i, ok[i]] * es[i, ok[i]]) / np.sum(bl[i, ok[i]]) / np.median(err[i, ok[i]]) / np.sqrt(np.median(disp[i, ok[i]]))
         for i in range(es.shape[0]) if ok[i].any()]
    return float(np.median(s))


def main(tdir, out_csv):
    """Run the three parts of the module docstring and write the table.

    Parameters
    ----------
    tdir : str
        Folder with turnbull_es_<arm>.npz.
    out_csv : str
        Output table.

    Returns
    -------
    None
        Writes out_csv and prints its rows.
    """
    rows = E.frame_log()
    rng = np.random.default_rng(SEED)
    out = []

    def add(arm, fib, q, v):
        """Append one row to the output table.

        Parameters
        ----------
        arm, fib, q : str
            Arm key, fiber image (or "F2+F3", "F1-F4", "all") and quantity.
        v : float or str
            Value; a float is written with 4 significant digits.

        Returns
        -------
        None
            Appends a dict to the enclosing list ``out``.
        """
        out.append(dict(arm=E.ARMS[arm], fiber=fib, quantity=q, value=f"{v:.4g}" if isinstance(v, float) else v))

    for arm in ("r", "b"):
        wave = E.wavecal(arm)["wave"]
        tm = T.telluric_mask(wave, arm)
        gs = T.es_groups(arm)
        frames, far = T.load_frames(rows, arm)
        ag = T.airglow_rows(far["flux"], far["var"])
        sky_v = E.visits(rows, arm, "SKY")
        exp = {r["name"]: float(r["exptime_s"]) for r in rows if r["arm_key"] == arm}
        wk = DF.frame_sky_weights(frames, [x["mjd"] for x in sky_v])
        fvec = np.asarray(np.load(os.path.join(tdir, f"turnbull_es_{arm}.npz"))["f_fiber"], float)
        # 1. Monte Carlo check
        g2 = E.FIBER_INDEX[arm][1]
        rt, rp = mc_check(frames, far, sky_v, wk, fvec[g2], g2, MC_ORDERS, tm, ag, rng)
        add(arm, "F2", f"Monte Carlo ({N_MC} realizations, orders {MC_ORDERS}): sigma_MC / true error", rt)
        add(arm, "F2", f"Monte Carlo ({N_MC} realizations, orders {MC_ORDERS}): sigma_MC / err_prop", rp)
        mp = mc_pipeline(frames, far, sky_v, wk, fvec, gs, wave, MC_ORDERS, tm, ag, rng)
        for kq, lab in (("row_true", "per row, sigma_MC / true error (variances interpolated linearly)"),
                        ("row_prop", "per row, sigma_MC / err_prop"),
                        ("bin2_true", "2-row bin means, sigma_MC / true error with rows independent"),
                        ("bin20_true", "20-row bin means, sigma_MC / true error with rows independent"),
                        ("rms_over_prop", "expected frame-to-frame error / err_prop")):
            add(arm, "F2+F3", f"Monte Carlo as the pipeline ({N_MC} realizations, orders {MC_ORDERS}): {lab}", mp[kq])
        z = np.load(os.path.join(tdir, f"turnbull_es_{arm}.npz"))
        ok0 = DF.sum_rows(wave, tm, z["err_rms_adopted"], z["err_prop_adopted"])
        with np.errstate(invalid="ignore", divide="ignore"):
            q = z["err_rms_adopted"] / z["err_prop_adopted"]
        add(arm, "F2+F3", "observed frame-to-frame error / err_prop (median over band rows, all orders)", float(np.median(q[ok0])))
        add(arm, "F2+F3", f"observed frame-to-frame error / err_prop (median over band rows, orders {MC_ORDERS})",
            float(np.median(q[list(MC_ORDERS)][ok0[list(MC_ORDERS)]])))
        # the ES level changes from frame to frame (pointing): repeat the Monte Carlo with that change as a signal,
        # each frame's band level times the mean ES smoothed over SIG_SMOOTH rows, to predict the observed frame-to-frame error
        esf = np.asarray(z["es_frames_adopted"], float)                                   # shape (K, o, n)
        okf = ok0 & np.all(np.isfinite(esf), axis=0)
        lk = np.array([sum(esf[k, i, okf[i]].mean() for i in range(okf.shape[0]) if okf[i].any()) for k in range(esf.shape[0])])
        add(arm, "F2+F3", "band level of ES per DL frame / mean of the frames", ", ".join(f"{x:.3f}" for x in lk / lk.mean()))
        sig = {}
        for i in MC_ORDERS:
            x = np.asarray(z["es_adopted"][i], float)
            good = np.isfinite(x)
            rr = np.arange(x.size)
            tpl = median_filter(np.where(good, x, np.interp(rr, rr[good], x[good])), size=SIG_SMOOTH, mode="nearest")
            sig[i] = (lk / lk.mean())[:, None] * np.where(good, tpl, np.nan)[None, :]
        ms = mc_pipeline(frames, far, sky_v, wk, fvec, gs, wave, MC_ORDERS, tm, ag, rng, signal=sig, n_mc=N_MC // 2)
        add(arm, "F2+F3", f"Monte Carlo with the frame-to-frame ES level change ({N_MC // 2} realizations, orders {MC_ORDERS}): "
                          "expected frame-to-frame error / err_prop", ms["rms_over_prop"])
        # 2. S/N of each fiber image, of F2 + F3, and of all four combined
        res = {}
        for k in range(4):
            g = E.FIBER_INDEX[arm][k]
            res[f"F{k + 1}"] = DF.es_errors(frames, far["flux"], far["var"], ag, fvec, wave, [g], sky_v, wk)
        res["F2+F3"] = DF.es_errors(frames, far["flux"], far["var"], ag, fvec, wave, gs, sky_v, wk)
        ok = DF.sum_rows(wave, tm, *(r[q] for r in res.values() for q in ("es", "v_true", "bl")))
        lev = {n: sum(r["es"][i, ok[i]].mean() for i in range(ok.shape[0]) if ok[i].any()) for n, r in res.items()}
        for n, r in res.items():
            add(arm, n, "S/N per res. element, true error", DF.sn_res(r["es"], np.sqrt(r["v_true"]), r["bl"], ok))
            add(arm, n, "S/N per res. element, pipeline err_prop", DF.sn_res(r["es"], np.sqrt(r["v_prop"]), r["bl"], ok))
            add(arm, n, "ES level / F2+F3 level (band means summed over orders)", float(lev[n] / lev["F2+F3"]))
        num = den = 0.0
        for n in ("F1", "F2", "F3", "F4"):
            s = lev["F2+F3"] / lev[n]
            num = num + res[n]["es"] * s / (res[n]["v_true"] * s ** 2)
            den = den + 1.0 / (res[n]["v_true"] * s ** 2)
        add(arm, "F1-F4", "S/N per res. element, true error, all four scaled and inverse-variance weighted",
            DF.sn_res(num / den, np.sqrt(1.0 / den), res["F2+F3"]["bl"], ok))
        r0 = res["F2+F3"]
        sn_t = DF.sn_res(r0["es"], np.sqrt(r0["v_true"]), r0["bl"], ok)
        add(arm, "F2+F3", "S/N per res. element, true error, over the 2-row-bin Monte Carlo factor (interpolated rows are correlated)",
            float(sn_t / mp["bin2_true"]))
        add(arm, "F2+F3", "S/N per 1 A bin, true error", sn_per_aa(r0["es"], np.sqrt(r0["v_true"]), r0["bl"], ok, wave[:, 0]))
        add(arm, "F2+F3", "S/N per 1 A bin, pipeline err_prop", sn_per_aa(r0["es"], np.sqrt(r0["v_prop"]), r0["bl"], ok, wave[:, 0]))
        # 3. projection: one 600 s SKY frame per DL frame
        r0 = res["F2+F3"]
        long_sky = [x for x in sky_v if all(abs(exp[nm] - 600.0) < 1.0 for nm in x["names"])]
        v600 = np.mean([x["var"] for x in long_sky], axis=0)
        K = len(frames)
        v_sky = np.zeros_like(r0["v_true"])
        for i in range(wave.shape[0]):
            B = np.array([T.onto(fr["bl"], wave, i, gs) for fr in frames])
            for g in gs:
                v_sky[i] += fvec[g] ** 2 * T.onto(v600, wave, i, [g]) * np.sum(1.0 / B ** 2, 0) / K ** 2
        v_proj = r0["v_dl"] + v_sky + r0["v_far"] + r0["v_bl"]
        add(arm, "F2+F3", f"projection, one 600 s SKY per DL frame ({len(long_sky)} 600 s SKY visits averaged for its variance): "
                          "S/N per res. element, true error", DF.sn_res(r0["es"], np.sqrt(v_proj), r0["bl"], ok))
        add(arm, "F2+F3", "projection: SKY share of the variance", float(np.median((v_sky / v_proj)[ok])))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "fiber", "quantity", "value"])
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['arm']:4s} {r['fiber']:5s} {r['quantity']}: {r['value']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
