#!/usr/bin/env python3
"""Collect the numbers quoted in the v0.6 draft for the Turnbull-method earthshine spectrum.

Every number of the draft's Turnbull sections that is not read directly off
tab_velocities.tex is recomputed here from the outputs of
turnbull_earthshine.py and turnbull_velocities.py (and, for the DL - SKY
halves and the O2 bounds, from the v0.5 products), so that the text can be
checked against one table:

1. Earthshine fractions: f_E and f per fiber image (all frames), the per-frame
   range of f_E in the target fibers F2 and F3, and the count-weighted
   earthshine fraction of F2 + F3 (turnbull_f.csv).
2. Levels: median over orders of the per-order E/BL levels (adopted f and
   f = 1; BL-weighted means over the rows, no phase factor P), of their
   ratio (the frame-averaged earthshine fraction) and its inverse (the
   factor by which the Earth's features are deeper relative to the
   continuum in ES than in (DL - SKY)/BL), from turnbull_level.csv; and the
   same per DL frame from es_frames_adopted / es_frames_f100 of
   turnbull_es_<arm>.npz (BL-weighted mean over rows 2000-6000 outside the
   telluric windows, as in turnbull_level.csv, then median over orders
   with at least 500 such rows).
   Per DL frame, also the band sums B (turnbull_earthshine.order_bands,
   summed over orders) of BL(t), DL - SKY, SKY - FAR and
   E = (DL - SKY) - (f_g - 1)(SKY - FAR) over F2 + F3 (FAR airglow rows
   removed), giving the count-weighted E / (DL - SKY), E / BL and the counts
   of E, DL - SKY, SKY - FAR and BL relative to the first DL frame.
3. S/N of the mean ES per resolution element and per 1 A (median over
   orders of sn_res_true and sn_aa_true of turnbull_level.csv: photon and
   read noise with every DL, SKY, FAR and BL frame counted once, propagated
   exactly to blocks of 2 rows scaled to 2.15 rows, and to blocks of the
   rows in 1 A at the order centers); for comparison, the S/N from the
   frame-to-frame rms and from the frame-independent propagated error, and
   the former per 1 A (x sqrt of the resolution elements per A at the order
   centers, from the wavelengths of turnbull_es_<arm>.npz).
4. Brightness of SKY - FAR relative to E in the target fibers, 1 / (R f_E),
   with R = B(DL - SKY) / B(SKY - FAR) of turnbull_f.csv.
5. Velocity test: the stacked velocity of E for F2 + F3 and its ratio to the
   model; chi^2 of the single-frame velocities about the stack; the residual
   scattered moonlight r = 1 / ratio - 1 (as a fraction of E) that the
   departure implies, and the equivalent change of f - 1,
   d(f - 1) / (f - 1) = r f_Ec / (1 - f_Ec), with f_Ec the count-weighted
   earthshine fraction, in absolute terms and in units of the error of the
   combined F2 + F3 f (turnbull_velocity_table.csv, turnbull_f.csv).
6. DL - SKY halves for F2 + F3: chi^2 curves of work/velocity_fits.npz summed
   over orders and fibers F2, F3 and over the first three and the last two
   DL frames (velocity_global.vertex; error x sqrt of the median reduced
   chi^2 of the order fits, as in paper_turnbull_figs.fig_velocity).
7. Rows removed in red order m = 80 inside the plotted window
   (plot_turnbull_es.removed_rows), the phase factor P per arm (npz
   ``phase``), the phase angle, beta and the airglow fractions
   (turnbull_summary.txt), the smooth scattered-light fit
   (turnbull_scatter_fit.csv, median over the DL times) and the O2 A band
   lower bounds of F2 and F3 (reduced_local/diag_o2_floor.csv).

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 paper_numbers_turnbull.py TURNBULL_DIR OUT_CSV

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder with work/ and reduced_local/ (environment variable
    ES_ROOT, read by es_common.py).
TURNBULL_DIR : str
    Folder with the outputs of turnbull_earthshine.py and
    turnbull_velocities.py.
OUT_CSV : str
    Output table.

Returns
-------
None
    Writes OUT_CSV with columns arm, quantity, value, source, and prints it.
"""
import csv
import os
import re
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import turnbull_earthshine as T  # noqa: E402
from plot_turnbull_es import removed_rows  # noqa: E402
from velocity_global import vertex  # noqa: E402

RES_ROWS = 2.15          # rows per resolution element (qa_plots.py)
MIN_ROWS = 500           # rows an order needs in rows 2000-6000 outside the telluric windows


def read_csv(path):
    """Return the rows of a CSV file as dicts.

    Parameters
    ----------
    path : str
        File name.

    Returns
    -------
    list of dict
    """
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def order_level(x, wave, arm, w):
    """Return the median over orders of the per-order weighted mean of a spectrum in the order centers.

    Parameters
    ----------
    x : ndarray, shape (o, n)
        Spectrum of o orders and n rows (NaN where removed).
    wave : ndarray, shape (o, n)
        Wavelengths (A).
    arm : str
        "r" or "b" (selects the telluric windows of es_common.TELLURIC).
    w : ndarray, shape (o, n)
        Weights (the summed BL, ``bl_sum`` of turnbull_es_<arm>.npz, as in
        turnbull_level.csv).

    Returns
    -------
    level : float
        Median over the orders with at least MIN_ROWS finite rows.
    per_order : ndarray, shape (o,)
        Per-order weighted means (NaN for orders below MIN_ROWS).
    """
    tm = np.zeros(wave.shape, bool)
    for a, b in E.TELLURIC[arm]:
        tm |= (wave >= a) & (wave <= b)
    per = np.full(x.shape[0], np.nan)
    for o in range(x.shape[0]):
        v, ww = x[o, T.ROWS_C], w[o, T.ROWS_C]
        ok = np.isfinite(v) & np.isfinite(ww) & ~tm[o, T.ROWS_C]
        if ok.sum() >= MIN_ROWS:
            per[o] = np.sum(ww[ok] * v[ok]) / np.sum(ww[ok])
    return float(np.nanmedian(per)), per


def dlsky_halves(arm):
    """Return the DL - SKY velocity of fibers F2 + F3 stacked over all frames and over the two halves of the night.

    Parameters
    ----------
    arm : str
        "r" or "b".

    Returns
    -------
    dict
        "all", "first half", "second half" -> (velocity, error) in m/s; the
        halves are the first three and the last two DL frames, as in
        velocity_global.py and turnbull_velocities.py.
    """
    A = E.ARMS[arm]
    z = np.load(f"{E.ROOT}/work/velocity_fits.npz")
    use = T.es_groups(arm)
    chi = [float(r["chi2r"]) for r in read_csv(f"{E.ROOT}/reduced_local/velocity_per_order.csv")
           if r["arm"] == A and r["kind"] == "DL-SKY vs BL(t)" and int(r["group"]) in use and r["chi2r"] not in ("", "nan")]
    scale = np.sqrt(max(np.median(chi), 1.0))
    idx = sorted([j for j in range(len(z["curve_kind"])) if z["curve_arm"][j] == A and z["curve_kind"][j] == "DL-SKY vs BL(t)"],
                 key=lambda j: str(z["curve_data"][j]))
    curves = [z["curves"][j][use].sum(0) for j in idx]
    out = {}
    for name, sel in (("all", slice(None)), ("first half", slice(0, 3)), ("second half", slice(3, None))):
        v, e = vertex(z["vgrid"], np.sum(curves[sel], axis=0))
        out[name] = (v, e * scale)
    return out


def frame_bands(arm, f_fiber):
    """Return per-DL-frame band sums over the target fibers of BL(t), DL - SKY, SKY - FAR and E.

    Parameters
    ----------
    arm : str
        "r" or "b".
    f_fiber : ndarray, shape (4,)
        Adopted f of each fiber group (``f_fiber`` of turnbull_es_<arm>.npz).

    Returns
    -------
    dict
        "BL", "DL-SKY", "SKY-FAR", "E" -> ndarray, shape (5,): band sums B
        (count rates, ADU/s) per DL frame in time order, each summed over
        the orders where all four spectra have valid groups.
    """
    frames, far = T.load_frames(E.frame_log(), arm)
    ag = T.airglow_rows(far["flux"], far["var"])
    gs = T.es_groups(arm)
    fb = np.asarray(f_fiber, float)[None, :, None]
    tm = T.telluric_mask(E.wavecal(arm)["wave"], arm)
    out = {k: [] for k in ("BL", "DL-SKY", "SKY-FAR", "E")}
    for fr in frames:
        dls = np.where(ag, np.nan, fr["dl"] - fr["sky"])
        skf = np.where(ag, np.nan, fr["sky"] - far["flux"])
        e = dls - (fb - 1.0) * skf
        bl = np.where(ag, np.nan, fr["bl"])
        b_e, b_bl = T.order_bands(e, bl, gs, tm)
        b_d, b_s = T.order_bands(dls, skf, gs, tm)
        ok = np.isfinite(b_e) & np.isfinite(b_bl) & np.isfinite(b_d) & np.isfinite(b_s)
        for k, b in (("BL", b_bl), ("DL-SKY", b_d), ("SKY-FAR", b_s), ("E", b_e)):
            out[k].append(float(np.sum(b[ok])))
    return {k: np.array(v) for k, v in out.items()}


def main(tdir, out_csv):
    """Compute the numbers; see the module docstring.

    Parameters
    ----------
    tdir : str
        Folder with the Turnbull outputs.
    out_csv : str
        Output table.
    """
    rows = []

    def add(arm, quantity, value, source):
        """Append one output row.

        Parameters
        ----------
        arm : str
            "Red", "Blue" or "Both".
        quantity : str
            What the value is.
        value : str
            Formatted value.
        source : str
            File or computation it comes from.
        """
        rows.append(dict(arm=arm, quantity=quantity, value=value, source=source))

    fcsv = read_csv(os.path.join(tdir, "turnbull_f.csv"))
    lev = read_csv(os.path.join(tdir, "turnbull_level.csv"))
    vel = read_csv(os.path.join(tdir, "turnbull_velocity_table.csv"))
    summary = open(os.path.join(tdir, "turnbull_summary.txt")).read()
    for arm in ("b", "r"):
        A = E.ARMS[arm]
        # 1. earthshine fractions and f
        allf = {r["fiber"]: r for r in fcsv if r["arm"] == A and r["what"] == "all frames"}
        for fib in ("F1", "F2", "F3", "F4"):
            r = allf[fib]
            add(A, f"f_E {fib}, all frames", f"{float(r['f_E']):.3f} +- {float(r['f_E_err']):.3f}", "turnbull_f.csv")
            add(A, f"f {fib}, all frames", f"{float(r['f']):.4f} +- {float(r['f_err']):.4f}", "turnbull_f.csv")
        for fib in ("F2", "F3"):
            per = [r for r in fcsv if r["arm"] == A and r["fiber"] == fib and r["what"].startswith("per DL frame")]
            fe = ", ".join(f"{float(r['f_E']):.3f}+-{float(r['f_E_err']):.3f}" for r in per)
            ff = ", ".join(f"{float(r['f']):.4f}+-{float(r['f_err']):.4f}" for r in per)
            add(A, f"f_E {fib} per DL frame (003, 005, 008, 010, 013)", fe, "turnbull_f.csv")
            add(A, f"f {fib} per DL frame (003, 005, 008, 010, 013)", ff, "turnbull_f.csv")
            wm = [r for r in fcsv if r["arm"] == A and r["fiber"] == fib and r["what"].startswith("weighted mean")][0]
            add(A, f"f {fib} weighted mean of the per-frame values", f"{float(wm['f']):.4f} +- {float(wm['f_err']):.4f} ({wm['note']})",
                "turnbull_f.csv")
        comb = [r for r in fcsv if r["arm"] == A and r["fiber"] == "F2+F3" and r["what"].startswith("F2 and F3 combined")][0]
        add(A, "f F2 and F3 combined", f"{float(comb['f']):.4f} +- {float(comb['f_err']):.4f} ({comb['note']})", "turnbull_f.csv")
        cw = [r for r in fcsv if r["arm"] == A and r["fiber"] == "F2+F3" and r["what"].startswith("count-weighted")][0]
        fec, fec_err = float(cw["f_E"]), float(cw["f_E_err"])
        add(A, "count-weighted earthshine fraction of DL - SKY, F2 + F3", f"{fec:.3f} +- {fec_err:.3f}", "turnbull_f.csv")
        add(A, "scattered-moonlight fraction of DL - SKY, F2 + F3 (1 - count-weighted f_E)", f"{1 - fec:.3f}", "turnbull_f.csv")
        # 4. SKY - FAR relative to E
        for fib in ("F2", "F3"):
            r = allf[fib]
            add(A, f"B(SKY - FAR) / B(E), {fib}", f"{1.0 / (float(r['band_ratio_dlsky_over_skyfar']) * float(r['f_E'])):.1f}",
                "1 / (R f_E), turnbull_f.csv")
        # 2. levels (all frames, turnbull_level.csv)
        L = [r for r in lev if r["arm"] == A]
        es_ad = np.median([float(r["es_bl_adopted"]) for r in L])
        es_1 = np.median([float(r["es_bl_f100"]) for r in L])
        imp = np.median([float(r["implied_f_E"]) for r in L])
        add(A, "E/BL adopted (no P), median over orders", f"{es_ad:.3e}", f"turnbull_level.csv ({len(L)} orders)")
        add(A, "(DL - SKY)/BL, i.e. f = 1 (no P), median over orders", f"{es_1:.3e}", "turnbull_level.csv")
        add(A, "frame-averaged earthshine fraction (median over orders of E/BL adopted / f = 1)", f"{imp:.3f}", "turnbull_level.csv")
        add(A, "depth factor of the Earth's features, 1 / frame-averaged fraction", f"{1.0 / imp:.2f}", "turnbull_level.csv")
        snt = np.median([float(r["sn_res_true"]) for r in L]); sna = np.median([float(r["sn_aa_true"]) for r in L])
        snm = np.median([float(r["sn_res_measured"]) for r in L]); snp = np.median([float(r["sn_res_model"]) for r in L])
        add(A, "S/N of the mean ES per resolution element, every frame counted once (adopted), median over orders", f"{snt:.2f}",
            "turnbull_level.csv sn_res_true")
        add(A, "S/N of the mean ES per 1 A, every frame counted once (adopted), median over orders", f"{sna:.1f}",
            "turnbull_level.csv sn_aa_true")
        add(A, "for comparison: S/N per resolution element from the frame-to-frame rms / frame-independent propagated error, median over orders",
            f"{snm:.2f} / {snp:.2f}", "turnbull_level.csv sn_res_measured / sn_res_model")
        # 2b. per-frame levels (npz)
        z = np.load(os.path.join(tdir, f"turnbull_es_{arm}.npz"))
        wave = z["wave"]
        wbl = z["bl_sum"]
        lv_ad, lv_1 = order_level(z["es_adopted"], wave, arm, wbl)[0], order_level(z["es_f100"], wave, arm, wbl)[0]
        add(A, "check: E/BL adopted / f = 1, median over orders, recomputed from the npz", f"{lv_ad:.3e} / {lv_1:.3e}", "turnbull_es npz")
        frac, lvf = [], []
        for i in range(z["es_frames_adopted"].shape[0]):
            a, pa = order_level(z["es_frames_adopted"][i], wave, arm, wbl)
            b, pb = order_level(z["es_frames_f100"][i], wave, arm, wbl)
            frac.append(float(np.nanmedian(pa / pb))); lvf.append(b)
        add(A, "per-frame earthshine fraction of E/BL (median over orders of adopted / f = 1), frames 003-013",
            ", ".join(f"{x:.3f}" for x in frac), "turnbull_es npz")
        add(A, "per-frame (DL - SKY)/BL (no P), frames 003-013", ", ".join(f"{x:.2e}" for x in lvf), "turnbull_es npz")
        lva = [order_level(z["es_frames_adopted"][i], wave, arm, wbl)[0] for i in range(z["es_frames_adopted"].shape[0])]
        add(A, "per-frame E/BL adopted (no P), frames 003-013", ", ".join(f"{x:.2e}" for x in lva), "turnbull_es npz")
        fbands = frame_bands(arm, z["f_fiber"])
        add(A, "per-frame count-weighted E / (DL - SKY), F2 + F3, frames 003-013",
            ", ".join(f"{x:.3f}" for x in fbands["E"] / fbands["DL-SKY"]), "band sums (frame_bands)")
        add(A, "per-frame count-weighted E / BL(t), F2 + F3, frames 003-013 (no P)",
            ", ".join(f"{x:.2e}" for x in fbands["E"] / fbands["BL"]), "band sums (frame_bands)")
        for k in ("E", "DL-SKY", "SKY-FAR", "BL"):
            add(A, f"per-frame counts of {k} relative to the first DL frame, F2 + F3", ", ".join(f"{x:.2f}" for x in fbands[k] / fbands[k][0]),
                "band sums (frame_bands)")
        add(A, "check: count-weighted E / (DL - SKY) over the five frames, F2 + F3", f"{fbands['E'].sum() / fbands['DL-SKY'].sum():.3f}",
            "band sums (frame_bands); turnbull_f.csv gives the frame-mean version")
        # 3. S/N per 1 A
        rpa = np.nanmedian([2.0 / abs(wave[o, 4051] - wave[o, 4049]) for o in range(wave.shape[0])])
        add(A, "rows per A at the order centers (median over orders)", f"{rpa:.1f}", "turnbull_es npz")
        add(A, "for comparison: S/N per 1 A from the frame-to-frame rms", f"{snm * np.sqrt(rpa / RES_ROWS):.1f}",
            "S/N per res. element x sqrt(rows per A / 2.15)")
        # P
        add(A, "phase factor P, min - max over the arm", f"{np.nanmin(z['phase']):.4f} - {np.nanmax(z['phase']):.4f}", "turnbull_es npz")
        # 5. velocity test
        V = {r["frames"]: r for r in vel if r["arm"] == A and r["fibers"] == "F2+F3"}
        allv = V["all"]
        v0, e0, ratio, rerr = float(allv["stacked_ms"]), float(allv["err_ms"]), float(allv["ratio_to_model"]), float(allv["ratio_err"])
        add(A, "E velocity, F2 + F3 stack, and ratio to the model", f"{v0:.1f} +- {e0:.1f} m/s; {ratio:.3f} +- {rerr:.3f}",
            "turnbull_velocity_table.csv")
        per = [V[k] for k in sorted(V) if k.startswith(E.PREFIX[arm])]
        vv = np.array([float(r["stacked_ms"]) for r in per]); ee = np.array([float(r["err_ms"]) for r in per])
        chi2 = float(np.sum(((vv - v0) / ee) ** 2))
        add(A, "E velocity per DL frame (003-013)", ", ".join(f"{x:.0f}+-{y:.0f}" for x, y in zip(vv, ee)), "turnbull_velocity_table.csv")
        add(A, "chi^2 of the per-frame E velocities about the stack (4 dof)", f"{chi2:.1f}", "turnbull_velocity_table.csv")
        for fib in ("F2", "F3"):
            r = [x for x in vel if x["arm"] == A and x["frames"] == f"all, {fib} only"][0]
            add(A, f"E velocity ratio to the model, {fib} alone", f"{float(r['ratio_to_model']):.3f} +- {float(r['ratio_err']):.3f}",
                "turnbull_velocity_table.csv")
        rres = 1.0 / ratio - 1.0
        dfrac = rres * fec / (1.0 - fec)
        fcomb, fcomb_err = float(comb["f"]), float(comb["f_err"])
        add(A, "residual scattered moonlight implied by the E velocity, fraction of E", f"{rres:.3f}", "1 / ratio - 1")
        add(A, "equivalent relative change of f - 1", f"{dfrac:.4f}", "r f_Ec / (1 - f_Ec)")
        add(A, "equivalent change of f (combined F2 + F3 f) and in units of its error",
            f"{dfrac * (fcomb - 1):.4f}; {dfrac * (fcomb - 1) / fcomb_err:.1f} sigma", "turnbull_f.csv")
        add(A, "count-weighted f_E that would put E at the model", f"{fec / (1 + rres):.3f}", "f_Ec / (1 + r)")
        # 6. DL - SKY halves
        h = dlsky_halves(arm)
        for k in ("all", "first half", "second half"):
            add(A, f"DL - SKY velocity, F2 + F3, {k}", f"{h[k][0]:.1f} +- {h[k][1]:.1f} m/s", "work/velocity_fits.npz")
        if arm == "r":
            i80 = [i for i in range(len(z["m"])) if int(z["m"][i]) == 80][0]
            bad = removed_rows(z, i80)
            n = bad.size
            inner = bad[T.EDGE:n - T.EDGE]
            add(A, "rows removed in order m = 80 inside the plotted window", f"{int(inner.sum())} of {inner.size}", "plot_turnbull_es.removed_rows")
    # 7. summary text, scatter fit, O2 bounds
    m = re.search(r"Phase angle at the mean DL time ([\d.]+) deg \(range ([\d.]+)-([\d.]+); illuminated fraction ([\d.]+)\); beta = ([\d.]+)/um", summary)
    add("Both", "phase angle at the mean DL time (deg), range, illuminated fraction, beta (per um)", ", ".join(m.groups()), "turnbull_summary.txt")
    m = re.search(r"airglow_rows\): red ([\d.]+)%, blue ([\d.]+)%", summary)
    add("Both", "rows removed for FAR emission (red %, blue %)", ", ".join(m.groups()), "turnbull_summary.txt")
    sc = read_csv(os.path.join(tdir, "turnbull_scatter_fit.csv"))
    med = {k: np.median([float(r[k]) for r in sc]) for k in ("a", "b", "rms_frac", "rms_frac_turnbull_ab")}
    add("Both", "smooth scattered-light fit to (SKY - FAR)/BL: a, b, rms (free), rms (Turnbull a, b)",
        f"{med['a']:.2f}, {med['b']:.2f}, {med['rms_frac']:.4f}, {med['rms_frac_turnbull_ab']:.4f}", "turnbull_scatter_fit.csv (median of 5 DL times)")
    for r in read_csv(f"{E.ROOT}/reduced_local/diag_o2_floor.csv"):
        if r["fiber"] in ("F2", "F3"):
            add("Red", f"O2 A band lower bound on f_E, {r['fiber']}, {r['window']}", r["f_E_lower_bound"], "reduced_local/diag_o2_floor.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "quantity", "value", "source"]); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['arm']:5s} | {r['quantity']} | {r['value']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
