#!/usr/bin/env python3
"""Test the far-sky frame (FAR) of the Turnbull earthshine spectrum: its signal, its noise cost, and ES without it.

ES = E/BL with E = (DL - SKY) - (f - 1)(SKY - FAR) per DL frame
(turnbull_earthshine.py). FAR enters twice: in E, as +(f - 1) FAR, and in f,
through the band ratio B(DL - SKY)/B(SKY - FAR). One FAR frame serves all
K = 5 DL frames, and three SKY frames serve them by time interpolation, so
their noise is common to the frames and does not average down in the mean
over the frames. Per arm, this script measures:

1. FAR signal, per fiber image: per-order band means of FAR and of the mean
   of the SKY frames over the band rows (rows 2000-6000 outside the telluric
   windows and the airglow rows flagged from FAR). Gives FAR/SKY (sums over
   orders), the sum of the FAR band means over its propagated error, and the
   chi^2 of the per-order FAR band means about zero.
2. Read-noise share of the variance of each frame class (BL, DL, SKY, FAR),
   per fiber image: the read noise of the extraction box (7 slices of
   2 HW pixels, as pepsi_extract's own variance model; READ_NOISE_ADU per
   pixel) as a count-rate variance, over the variance of the frame or visit
   mean; median over the band rows, then median over the frames of the class.
3. ES of the target fibers (F2 + F3) in three versions: FAR as observed
   (must reproduce es_adopted and err_prop_adopted of turnbull_es_<arm>.npz),
   FAR = 0, and FAR smoothed along each order (running median over
   SMOOTH_MED rows, then a running mean over SMOOTH_MEAN rows, airglow rows
   interpolated over). Each version re-derives f per fiber image from the
   same f_E (turnbull_earthshine.fiber_fe); the airglow rows are flagged from
   the observed FAR in all three. For each version: the variance of the mean
   in the pipeline's form (err_prop^2, which counts each DL frame's
   interpolated SKY and the FAR as independent of the other frames') and with
   each SKY and FAR frame counted once (the "true" variance: SKY frame j has
   coefficient -f sum_k w_kj / (K B_k) and FAR (f - 1) sum_k 1 / (K B_k), with
   w_kj the time-interpolation weights of es_common.interp_time and B_k the
   summed BL of DL frame k); the shares of its DL, SKY, FAR and BL terms; the
   level of ES (band means summed over orders) relative to the observed-FAR
   version; the rms per-pixel difference from that version in units of its
   true error; and the S/N per resolution element (BL-weighted mean level per
   order over the median error, times sqrt(RES_ROWS), median over orders)
   with both errors. The smoothed FAR's own noise is left out of the
   per-pixel error: it is about 1/25 of FAR's per-pixel noise and correlated
   over hundreds of rows.

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 diag_far_sky.py TURNBULL_DIR OUT_CSV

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
import warnings
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402
from pepsi_extract import HW  # noqa: E402
from pepsi_io import READ_NOISE_ADU  # noqa: E402

NPIX = 7 * 2 * HW            # pixels per row and fiber image in the extraction box: 7 slices of 2 HW = 19 pixels
SMOOTH_MED = 801             # rows, running median of the smoothed FAR (my pick)
SMOOTH_MEAN = 201            # rows, running mean after it (my pick)
MIN_ROWS = 500               # band rows an order needs to enter a band sum (as turnbull_earthshine.order_bands)


def band_mask(tm, ag, i, g, *arrays):
    """Return the band rows of one order and fiber group: rows 2000-6000 outside telluric and airglow rows, finite in every array.

    Parameters
    ----------
    tm, ag : ndarray of bool, shape (o, 4, n)
        Telluric rows (turnbull_earthshine.telluric_mask) and airglow rows
        (turnbull_earthshine.airglow_rows) of o orders and n rows.
    i, g : int
        Order index and fiber group.
    *arrays : ndarray, shape (n,)
        Arrays of this order and group that must be finite.

    Returns
    -------
    ndarray of bool, shape (n,)
        True for the rows used.
    """
    ok = np.zeros(tm.shape[-1], bool)
    ok[T.ROWS_C] = True
    ok &= ~tm[i, g] & ~ag[i, g]
    for a in arrays:
        ok &= np.isfinite(a)
    return ok


def far_level(far, far_var, sky_mean, tm, ag, g):
    """Return the FAR level of one fiber group relative to SKY and to its noise.

    Parameters
    ----------
    far, far_var : ndarray, shape (o, 4, n)
        FAR count rates and variances, ADU/s and (ADU/s)^2.
    sky_mean : ndarray, shape (o, 4, n)
        Mean of the SKY frames, ADU/s.
    tm, ag : ndarray of bool, shape (o, 4, n)
        Telluric and airglow rows.
    g : int
        Fiber group.

    Returns
    -------
    dict
        ``ratio``: sum over orders of the FAR band means over that of SKY;
        ``signif``: sum of the FAR band means over its propagated error;
        ``chi2`` and ``dof``: chi^2 of the per-order FAR band means about
        zero, and the number of orders.
    """
    m, s, v = [], [], []
    for i in range(far.shape[0]):
        ok = band_mask(tm, ag, i, g, far[i, g], far_var[i, g], sky_mean[i, g])
        n = int(ok.sum())
        if n >= MIN_ROWS:
            m.append(far[i, g, ok].mean()); s.append(sky_mean[i, g, ok].mean()); v.append(far_var[i, g, ok].sum() / n ** 2)
    m, s, v = np.array(m), np.array(s), np.array(v)
    return dict(ratio=float(m.sum() / s.sum()), signif=float(m.sum() / np.sqrt(v.sum())), chi2=float(np.sum(m ** 2 / v)), dof=len(m))


def rn_var(names, exp):
    """Return the read-noise variance of the mean of a set of frames, as a count rate.

    Parameters
    ----------
    names : list of str
        Frame names.
    exp : dict
        Exposure time (s) per frame name.

    Returns
    -------
    float
        sum_f NPIX READ_NOISE_ADU^2 / t_f^2 / N^2, (ADU/s)^2, for the N frames.
    """
    return sum(NPIX * READ_NOISE_ADU ** 2 / exp[x] ** 2 for x in names) / len(names) ** 2


def rn_share(var, rnv, tm, ag, g):
    """Return the median read-noise share of a frame's variance over the band rows of one fiber group.

    Parameters
    ----------
    var : ndarray, shape (o, 4, n)
        Variance of the frame or visit mean, (ADU/s)^2.
    rnv : float
        Its read-noise variance (rn_var), (ADU/s)^2.
    tm, ag : ndarray of bool, shape (o, 4, n)
        Telluric and airglow rows.
    g : int
        Fiber group.

    Returns
    -------
    float
        Median of rnv / var over the band rows of all orders with at least
        MIN_ROWS of them.
    """
    vals = []
    for i in range(var.shape[0]):
        ok = band_mask(tm, ag, i, g, var[i, g])
        if ok.sum() >= MIN_ROWS:
            vals.append(rnv / var[i, g, ok])
    return float(np.median(np.concatenate(vals)))


def smooth_far(far, ag):
    """Return FAR smoothed along each order: running median, then running mean, airglow rows interpolated over.

    Parameters
    ----------
    far : ndarray, shape (o, 4, n)
        FAR count rates.
    ag : ndarray of bool, shape (o, 4, n)
        Airglow rows.

    Returns
    -------
    ndarray, shape (o, 4, n)
        Smoothed FAR; NaN where FAR is NaN, and for an order and group with
        fewer than 1000 usable rows.
    """
    out = np.full(far.shape, np.nan)
    rows = np.arange(far.shape[-1])
    for i in range(far.shape[0]):
        for g in range(far.shape[1]):
            x = far[i, g]
            ok = np.isfinite(x) & ~ag[i, g]
            if ok.sum() < 1000:
                continue
            filled = np.where(ok, x, np.interp(rows, rows[ok], x[ok]))
            s = uniform_filter1d(median_filter(filled, size=SMOOTH_MED, mode="nearest"), size=SMOOTH_MEAN, mode="nearest")
            out[i, g] = np.where(np.isfinite(x), s, np.nan)
    return out


def f_per_group(frames, far_v, ag, tm, fe):
    """Return f per fiber group for one FAR version, as turnbull_earthshine.main pass 1: f - 1 = (1 - f_E) B(DL - SKY) / B(SKY - FAR).

    Parameters
    ----------
    frames : list of dict
        turnbull_earthshine.load_frames() output.
    far_v : ndarray, shape (o, 4, n)
        FAR version.
    ag, tm : ndarray of bool, shape (o, 4, n)
        Airglow and telluric rows.
    fe : dict
        turnbull_earthshine.fiber_fe() output (``fe`` per group).

    Returns
    -------
    ndarray, shape (4,)
        f per fiber group.
    """
    d1 = np.mean([np.where(ag, np.nan, fr["dl"] - fr["sky"]) for fr in frames], axis=0)
    ssc = np.mean([np.where(ag, np.nan, fr["sky"] - far_v) for fr in frames], axis=0)
    f = np.zeros(4)
    for g in range(4):
        bd, bs = T.order_bands(d1, ssc, [g], tm)
        f[g] = 1.0 + (1.0 - fe[g]["fe"]) * np.nansum(bd) / np.nansum(bs)
    return f


def frame_sky_weights(frames, sky_mjd):
    """Return each DL frame's SKY time-interpolation weights (es_common.interp_time).

    Parameters
    ----------
    frames : list of dict
        turnbull_earthshine.load_frames() output (``mjd`` per DL frame).
    sky_mjd : list of float
        Mid-times of the SKY visits (MJD), increasing.

    Returns
    -------
    list of dict
        Per DL frame, SKY visit index -> weight; the weights of a frame sum to 1.
    """
    z = [np.zeros(1)] * len(sky_mjd)
    out = []
    for fr in frames:
        _, _, (a, b, w), _ = E.interp_time(fr["mjd"], sky_mjd, z, z)
        d = {a: 1.0 - w}
        d[b] = d.get(b, 0.0) + w
        out.append(d)
    return out


def es_errors(frames, far_v, far_var, ag, fvec, wave, gs, sky_v, wk):
    """Return the mean ES of the summed fiber groups and its variance terms, for one FAR version.

    ES of DL frame k is onto(E_k)/onto(BL_k) as in turnbull_earthshine.main
    (pass 2), with E_k = (DL_k - SKY(t_k)) - (f - 1)(SKY(t_k) - FAR) and
    airglow rows NaN; the mean is over the K DL frames.

    Parameters
    ----------
    frames : list of dict
        turnbull_earthshine.load_frames() output, K DL frames.
    far_v, far_var : ndarray, shape (o, 4, n)
        FAR version and the variance counted for it (zeros where its noise
        is left out).
    ag : ndarray of bool, shape (o, 4, n)
        Airglow rows.
    fvec : ndarray, shape (4,)
        f per fiber group.
    wave : ndarray, shape (o, 4, n)
        Wavelengths, A.
    gs : list of int
        Fiber groups summed (onto the wavelengths of group 0).
    sky_v : list of dict
        SKY visits (es_common.visits).
    wk : list of dict
        frame_sky_weights() output.

    Returns
    -------
    dict
        Arrays of shape (o, n): ``es`` (mean ES), ``bl`` (mean summed BL,
        ADU/s), ``v_prop`` (variance of the mean in the pipeline's form,
        err_prop^2), and the terms of the variance with each SKY and FAR frame
        counted once: ``v_dl``, ``v_sky``, ``v_far`` and ``v_bl`` (the BL term
        as in the pipeline, frames independent), with ``v_true`` their sum.
    """
    K, nord, n = len(frames), wave.shape[0], wave.shape[-1]
    fb = fvec[None, :, None]
    nums = [np.where(ag, np.nan, (fr["dl"] - fr["sky"]) - (fb - 1.0) * (fr["sky"] - far_v)) for fr in frames]
    nvars = [fr["dl_var"] + fb ** 2 * fr["sky_var"] + (fb - 1.0) ** 2 * far_var for fr in frames]
    out = {k: np.full((nord, n), np.nan) for k in ("es", "bl", "v_prop", "v_dl", "v_sky", "v_far", "v_bl")}
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN rows at the order ends
        for i in range(nord):
            B = np.array([T.onto(fr["bl"], wave, i, gs) for fr in frames])            # shape (K, n)
            BV = np.array([T.onto(fr["bl_var"], wave, i, gs) for fr in frames])
            es_k = np.array([T.onto(nums[k], wave, i, gs) for k in range(K)]) / B
            ev = np.array([T.onto(nvars[k], wave, i, gs) for k in range(K)]) / B ** 2 + es_k ** 2 * BV / B ** 2
            v_dl = v_sky = v_far = 0.0
            cf = np.sum(1.0 / B, axis=0) / K
            for g in gs:
                v_dl = v_dl + sum(T.onto(frames[k]["dl_var"], wave, i, [g]) / B[k] ** 2 for k in range(K)) / K ** 2
                for j, sv in enumerate(sky_v):
                    cj = sum(wk[k].get(j, 0.0) / B[k] for k in range(K)) / K
                    v_sky = v_sky + fvec[g] ** 2 * T.onto(sv["var"], wave, i, [g]) * cj ** 2
                v_far = v_far + (fvec[g] - 1.0) ** 2 * T.onto(far_var, wave, i, [g]) * cf ** 2
            v_bl = np.sum(es_k ** 2 * BV / B ** 2, axis=0) / K ** 2
            out["es"][i] = np.nanmean(es_k, axis=0)
            out["bl"][i] = np.nanmean(B, axis=0)
            out["v_prop"][i] = np.nansum(ev, axis=0) / K ** 2
            out["v_dl"][i], out["v_sky"][i], out["v_far"][i], out["v_bl"][i] = v_dl, v_sky, v_far, v_bl
    out["v_true"] = out["v_dl"] + out["v_sky"] + out["v_far"] + out["v_bl"]
    return out


def sum_rows(wave, tm, *arrays):
    """Return the band rows of each order of the summed spectrum (group-0 wavelengths): rows 2000-6000 outside telluric windows, finite in every array.

    Parameters
    ----------
    wave : ndarray, shape (o, 4, n)
        Wavelengths, A.
    tm : ndarray of bool, shape (o, 4, n)
        Telluric rows.
    *arrays : ndarray, shape (o, n)
        Arrays that must be finite.

    Returns
    -------
    ndarray of bool, shape (o, n)
        True for the rows used; an order with fewer than MIN_ROWS of them is
        all False.
    """
    ok = np.zeros((wave.shape[0], wave.shape[-1]), bool)
    ok[:, T.ROWS_C] = True
    ok &= ~tm[:, 0]
    for a in arrays:
        ok &= np.isfinite(a)
    ok[ok.sum(axis=1) < MIN_ROWS] = False
    return ok


def sn_res(es, err, bl, ok):
    """Return the median over orders of the S/N per resolution element, as turnbull_level.csv.

    Parameters
    ----------
    es, err, bl : ndarray, shape (o, n)
        Mean ES, its error and the mean summed BL (weights).
    ok : ndarray of bool, shape (o, n)
        Band rows (sum_rows).

    Returns
    -------
    float
        Median over orders of (BL-weighted mean ES) / median(err) * sqrt(RES_ROWS).
    """
    s = [np.sum(bl[i, ok[i]] * es[i, ok[i]]) / np.sum(bl[i, ok[i]]) / np.median(err[i, ok[i]]) * np.sqrt(T.RES_ROWS)
         for i in range(es.shape[0]) if ok[i].any()]
    return float(np.median(s))


def main(tdir, out_csv):
    """Run the three tests of the module docstring and write the table.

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
    out = []

    def add(arm, fib, q, v):
        """Append one row to the output table.

        Parameters
        ----------
        arm, fib, q : str
            Arm key, fiber image (or "F2+F3", "all") and quantity.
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
        fe = T.fiber_fe(arm)
        sky_v = E.visits(rows, arm, "SKY")
        bl_vis = E.visits(rows, arm, "BL")
        far_vis = E.visits(rows, arm, "FAR")
        sky_mean = np.mean([x["flux"] for x in sky_v], axis=0)
        exp = {r["name"]: float(r["exptime_s"]) for r in rows if r["arm_key"] == arm}
        wk = frame_sky_weights(frames, [x["mjd"] for x in sky_v])
        cw = [sum(w.get(j, 0.0) for w in wk) / len(wk) for j in range(len(sky_v))]
        names = dict(BL=[x for v in bl_vis for x in v["names"]], DL=[fr["name"] for fr in frames],
                     SKY=[x for v in sky_v for x in v["names"]], FAR=[x for v in far_vis for x in v["names"]])
        for cls, nm in names.items():
            add(arm, "all", f"exposure times of the {cls} frames (s)", ", ".join(f"{exp[x]:.0f}" for x in nm))
        add(arm, "all", "mean SKY interpolation weight c_j of each SKY visit", ", ".join(f"{x:.3f}" for x in cw))
        z = np.load(os.path.join(tdir, f"turnbull_es_{arm}.npz"))
        for k in range(4):
            g = E.FIBER_INDEX[arm][k]
            fib = f"F{k + 1}"
            fl = far_level(far["flux"], far["var"], sky_mean, tm, ag, g)
            add(arm, fib, "FAR / SKY (band means)", fl["ratio"])
            add(arm, fib, "sum of FAR band means / its error", fl["signif"])
            add(arm, fib, "chi2 / orders of FAR band means about 0", f"{fl['chi2']:.1f} / {fl['dof']}")
            for cls, vs in (("BL", bl_vis), ("SKY", sky_v), ("FAR", far_vis)):
                sh = [rn_share(v["var"], rn_var(v["names"], exp), tm, ag, g) for v in vs]
                add(arm, fib, f"read-noise share of the {cls} variance (median over visits)", float(np.median(sh)))
            sh = [rn_share(fr["dl_var"], rn_var([fr["name"]], exp), tm, ag, g) for fr in frames]
            add(arm, fib, "read-noise share of the DL variance (median over frames)", float(np.median(sh)))
        versions = (("observed FAR", far["flux"], far["var"]), ("FAR = 0", np.zeros_like(far["flux"]), np.zeros_like(far["var"])),
                    ("smoothed FAR", smooth_far(far["flux"], ag), np.zeros_like(far["var"])))
        res = {}
        for name, fv, fvar in versions:
            fvec = f_per_group(frames, fv, ag, tm, fe)
            res[name] = es_errors(frames, fv, fvar, ag, fvec, wave, gs, sky_v, wk)
            res[name]["f"] = fvec
        ref = res["observed FAR"]
        ok = sum_rows(wave, tm, *(res[n][q] for n in res for q in ("es", "v_true", "v_prop", "bl")))
        # reproduction checks against the pipeline's output
        sl = slice(T.EDGE, -T.EDGE)
        with np.errstate(invalid="ignore"):
            d = np.abs(ref["es"] - z["es_adopted"])[:, sl] / z["err_prop_adopted"][:, sl]
        add(arm, "F2+F3", "check: observed FAR vs es_adopted, max |difference| / err_prop", float(np.nanmax(d)))
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.sqrt(ref["v_prop"]) / z["err_prop_adopted"]
        add(arm, "F2+F3", "check: observed FAR err_prop / err_prop_adopted (median)", float(np.median(q[ok])))
        add(arm, "all", "check: f re-derived vs f_fiber, max |difference|", float(np.max(np.abs(ref["f"] - z["f_fiber"]))))
        for name, r in res.items():
            add(arm, "F2+F3", f"f of F2, F3 ({name})", ", ".join(f"{r['f'][g]:.4f}" for g in gs))
            for q in ("v_dl", "v_sky", "v_far", "v_bl"):
                add(arm, "F2+F3", f"share of the true variance, {q[2:].upper()} term ({name})", float(np.median((r[q] / r["v_true"])[ok])))
            add(arm, "F2+F3", f"true error / pipeline err_prop, median ({name})", float(np.median(np.sqrt(r["v_true"] / r["v_prop"])[ok])))
            add(arm, "F2+F3", f"S/N per res. element with err_prop ({name})", sn_res(r["es"], np.sqrt(r["v_prop"]), r["bl"], ok))
            add(arm, "F2+F3", f"S/N per res. element with true error ({name})", sn_res(r["es"], np.sqrt(r["v_true"]), r["bl"], ok))
            if name != "observed FAR":
                lv = sum(r["es"][i, ok[i]].mean() for i in range(ok.shape[0]) if ok[i].any())
                lr = sum(ref["es"][i, ok[i]].mean() for i in range(ok.shape[0]) if ok[i].any())
                add(arm, "F2+F3", f"level of ES, {name} / observed FAR", float(lv / lr))
                po = [r["es"][i, ok[i]].mean() / ref["es"][i, ok[i]].mean() for i in range(ok.shape[0]) if ok[i].any()]
                add(arm, "F2+F3", f"per-order level of ES, {name} / observed FAR, min / median / max", f"{min(po):.4f} / {np.median(po):.4f} / {max(po):.4f}")
                dd = (r["es"] - ref["es"]) / np.sqrt(ref["v_true"])
                add(arm, "F2+F3", f"rms per-row difference, {name} - observed FAR, in true errors", float(np.sqrt(np.mean(dd[ok] ** 2))))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "fiber", "quantity", "value"])
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['arm']:4s} {r['fiber']:5s} {r['quantity']}: {r['value']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
