#!/usr/bin/env python3
"""Estimate and remove the residual scattered moonlight in DL - SKY from the solar-line velocities.

SKY lies 60" farther from the bright limb than DL, so DL - SKY keeps some
scattered moonlight (reduction note section 6.4), with solar lines at v_BL,
on top of the earthshine, with solar lines at v_DL = v_BL + ~985 m/s. The
two components are 0.8 resolution elements apart while the solar lines are
~7 km/s wide, so at the S/N of these data a two-component fit only constrains
the product of the earthshine fraction and its velocity (to first order
a T(v_E) + b T(0) = (a + b) T(0) + a v_E T'); a fit with v_E free runs along
that degeneracy. This script therefore takes the velocity model for
v_DL - v_BL and converts the measured single-template shift into the
line-weighted earthshine fraction

    f_E = [v(DL - SKY | BL) - <v(SKY | BL)>] / (v_DL - v_BL)_model,

per arm, fiber and DL frame, where v(X | BL) are the template-fit shifts of
measure_velocities.py and <v(SKY | BL)> (the mean over the three SKY frames
of the same fiber) removes fiber-dependent offsets between faint, uniformly
illuminated frames and the BL template. These per-frame, per-fiber values
are tabulated for inspection; the correction uses the more robust f_E(t) of
velocity_global.py (chi^2 curves stacked over orders and fibers F1-F3, per DL
frame, fitted linearly in time), and the scattered term is removed as

    E = (DL - SKY) - (1 - f_E(t_DL)) P(t) T(0),

with P the cubic in t = (row - 4050) / 4050 that best scales the BL template
T(0) (interpolated to the DL mid-time) to DL - SKY (weighted least squares
over rows ROWS[arm]; telluric lines are kept, since the scattered moonlight
crosses the same LBT air column as BL). Corrected spectra, their co-add
and the corrected broad-band ratio follow make_products.py.

Usage
-----
python3 scattered_light.py OUTDIR

Parameters
----------
OUTDIR : str
    Product folder; reads OUTDIR/velocity_table.csv and work/fe_model_<arm>.npz
    and writes
    earthshine_fraction.csv, dl_minus_sky_corr/ and
    ratio/broadband_ratio_corr_<arm>.fits.

Returns
-------
None
    Writes the files above and work/scatter_fit_<arm>.npz, and prints f_E.
"""
import csv
import os
import re
import sys
import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import measure_velocities as MV  # noqa: E402
import make_products as MP  # noqa: E402

USE_FIBERS = ["F1", "F2", "F3"]


def parse(s):
    """Return (value, error) from a 'v +- e (n)' table cell.

    Parameters
    ----------
    s : str
        Cell text.

    Returns
    -------
    tuple of float
        Value and error, NaN if unparsable.
    """
    m = re.match(r"\s*(-?[\d.]+|nan)\s*\+-\s*(-?[\d.]+|nan)", s)
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def wmean(v, e):
    """Return the weighted mean of finite values and its formal error.

    Parameters
    ----------
    v, e : array_like
        Values and errors.

    Returns
    -------
    tuple of float
        Mean and error (NaN if no finite value).
    """
    v, e = np.asarray(v, float), np.asarray(e, float)
    ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
    if not ok.any():
        return np.nan, np.nan
    w = 1 / e[ok] ** 2
    return float(np.sum(w * v[ok]) / np.sum(w)), float(1 / np.sqrt(np.sum(w)))


def main(outdir):
    """Estimate f_E, correct the spectra and write the products; see the module docstring.

    Parameters
    ----------
    outdir : str
        Product folder.
    """
    os.makedirs(os.path.join(outdir, "dl_minus_sky_corr"), exist_ok=True)
    vt = list(csv.DictReader(open(os.path.join(outdir, "velocity_table.csv"))))
    rows = E.frame_log()
    out = []
    for arm in ("r", "b"):
        A = E.ARMS[arm]
        sky = {f: wmean(*zip(*[parse(r[f"{f}_ms"]) for r in vt if r["arm"] == A and r["kind"] == "SKY vs BL(t)"]))
               for f in ("F1", "F2", "F3", "F4")}
        fe_all = []
        for r in vt:
            if r["arm"] != A or r["kind"] != "DL-SKY vs BL(t)":
                continue
            vm = float(r["expected_model_ms"])
            row = dict(arm=A, dl_frame=r["data"], mid_ut=r["mid_ut"], model_v_dl_minus_v_bl_ms=f"{vm:.1f}")
            fes = []
            for f in ("F1", "F2", "F3", "F4"):
                v, e = parse(r[f"{f}_ms"])
                ve, ee = v - sky[f][0], np.hypot(e, sky[f][1])
                fe, fee = ve / vm, ee / vm
                row[f"{f}_v_dlsky_minus_sky_ms"] = f"{ve:.0f} +- {ee:.0f}"
                row[f"{f}_f_E"] = f"{fe:.3f} +- {fee:.3f}"
                if f in USE_FIBERS:
                    fes.append((fe, fee)); fe_all.append((fe, fee))
            m_, e_ = wmean(*zip(*fes))
            row["f_E_frame"] = f"{m_:.3f} +- {e_:.3f}"
            out.append(row)
        fe_arm, fe_err = wmean(*zip(*fe_all))
        fm = np.load(f"{E.ROOT}/work/fe_model_{arm}.npz")
        fe_lin = lambda mjd_: float(fm["coef"][0] + fm["coef"][1] * (mjd_ - float(fm["t0"])) * 24.0)
        fe_lin_err = lambda mjd_: float(np.sqrt(np.array([1.0, (mjd_ - float(fm["t0"])) * 24.0]) @ fm["cov"] @ np.array([1.0, (mjd_ - float(fm["t0"])) * 24.0])))
        out.append(dict(arm=A, dl_frame="weighted mean of the per-fiber values above (fibers " + "+".join(USE_FIBERS) + "; not used)", mid_ut="",
                        model_v_dl_minus_v_bl_ms="", f_E_frame=f"{fe_arm:.3f} +- {fe_err:.3f}",
                        **{f"{f}_v_dlsky_minus_sky_ms": f"SKY offset {sky[f][0]:.0f} +- {sky[f][1]:.0f}" for f in ("F1", "F2", "F3", "F4")}))
        print(f"{A}: SKY-vs-BL offsets per fiber {[f'{sky[f][0]:.0f}+-{sky[f][1]:.0f}' for f in ('F1', 'F2', 'F3', 'F4')]} m/s; "
              f"weighted mean of per-fiber f_E {fe_arm:.3f} +- {fe_err:.3f} (not used); adopted f_E(t) from velocity_global.py: "
              f"{fm['coef'][0]:.3f} + {fm['coef'][1]:.3f}/h")
        for r in out:
            if r["arm"] == A and r["dl_frame"].startswith("pepsi"):
                print(f"   {r['dl_frame']}: f_E = {r['f_E_frame']}  per fiber " +
                      ", ".join(f"{f} {r[f'{f}_f_E']}" for f in ("F1", "F2", "F3", "F4")))

        # correction
        wc = E.wavecal(arm)
        lnw = np.log(wc["wave"])
        r0, r1 = MV.ROWS[arm]
        bl = E.visits(rows, arm, "BL")
        prod = np.load(f"{E.ROOT}/work/products_{arm}.npz")
        names = list(prod["names"])
        mjd = {r["name"]: r["mjd"] for r in rows}
        D, V = prod["dlsky"], prod["dlsky_var"]
        corr = np.full_like(D, np.nan)
        t = (np.arange(E.NROW) - E.Y0) / E.Y0
        blts = []
        for j, n in enumerate(names):
            T, Tv, _, _ = E.interp_time(mjd[n], [x["mjd"] for x in bl], [x["flux"] for x in bl], [x["var"] for x in bl])
            blts.append(T)
            for i in range(D.shape[1]):
                for g in range(4):
                    if not np.all(np.isfinite(lnw[i, g])):
                        continue
                    m = np.zeros(E.NROW, bool); m[r0:r1] = True
                    m &= np.isfinite(D[j, i, g]) & np.isfinite(V[j, i, g]) & (V[j, i, g] > 0) & np.isfinite(T[i, g])
                    if m.sum() < 500:
                        continue
                    T0 = MV.prep_template(lnw[i, g], T[i, g])(lnw[i, g])
                    Am = np.stack([T0 * t ** k for k in range(4)], axis=1)
                    sw = 1.0 / np.sqrt(V[j, i, g] + (np.nanmedian(D[j, i, g][m]) / np.nanmedian(T0[m])) ** 2 * Tv[i, g])
                    c, *_ = np.linalg.lstsq(Am[m] * sw[m, None], D[j, i, g][m] * sw[m], rcond=None)
                    corr[j, i, g] = D[j, i, g] - (1.0 - fe_lin(mjd[n])) * (Am @ c)
        wave = wc["wave"]
        for j, n in enumerate(names):
            ph = fits.PrimaryHDU(); h = ph.header; MP.hdr_common(h, arm)
            h["DLFRAME"] = (n + ".fits.gz", "DL frame")
            h["SCATCORR"] = ("DL-SKY - (1-f_E) P T(0)", "P: cubic scaling BL(t) to DL-SKY")
            h["F_E"] = (round(fe_lin(mjd[n]), 4), "earthshine fraction of DL-SKY used (linear f_E(t))")
            h["F_E_ERR"] = (round(fe_lin_err(mjd[n]), 4), "statistical; assumes the v_DL - v_BL model")
            MP.write(os.path.join(outdir, "dl_minus_sky_corr", f"{n}_dlsky_corr.fits"),
                     [ph, fits.ImageHDU(corr[j].astype(np.float32), name="FLUX"), fits.ImageHDU(V[j].astype(np.float32), name="VAR"),
                      fits.ImageHDU(wave, name="WAVE")])
        wgt = 1.0 / np.nanmedian(np.where(np.isfinite(V), V, np.nan)[:, :, :, MP.EDGE:-MP.EDGE], axis=3)
        Wf = np.where(np.isfinite(corr) & np.isfinite(V), wgt[:, :, :, None], 0.0)
        co = np.nansum(np.where(Wf > 0, corr, 0.0) * Wf, axis=0) / np.where(Wf.sum(0) > 0, Wf.sum(0), np.nan)
        cov = np.nansum(np.where(Wf > 0, V, 0.0) * Wf ** 2, axis=0) / np.where(Wf.sum(0) > 0, Wf.sum(0), np.nan) ** 2
        ph = fits.PrimaryHDU(); h = ph.header; MP.hdr_common(h, arm)
        h["NCOMBINE"] = len(names)
        h["SCATCORR"] = ("DL-SKY - (1-f_E) P T(0)", "see README")
        h["F_E"] = ("per frame", "linear f_E(t) from velocity_global.py, see the frame files")
        MP.write(os.path.join(outdir, "dl_minus_sky_corr", f"coadd_dlsky_corr_{arm}.fits"),
                 [ph, fits.ImageHDU(co.astype(np.float32), name="FLUX"), fits.ImageHDU(cov.astype(np.float32), name="VAR"),
                  fits.ImageHDU(wave, name="WAVE")])
        R, RE = [], []
        for j, n in enumerate(names):
            den = MP.smooth(blts[j])
            R.append(MP.smooth(corr[j]) / den); RE.append(np.abs(np.sqrt(MP.smooth(V[j]) / MP.SMOOTH) / den))
        tmean = float(np.mean([mjd[n] for n in names]))
        blm = E.interp_time(tmean, [x["mjd"] for x in bl], [x["flux"] for x in bl], [x["var"] for x in bl])[0]
        R.append(MP.smooth(co) / MP.smooth(blm)); RE.append(np.abs(np.sqrt(MP.smooth(cov) / MP.SMOOTH) / MP.smooth(blm)))
        R, RE = np.array(R), np.array(RE)
        nb = E.NROW // MP.BIN
        sl = slice(0, nb * MP.BIN)
        Rb = np.nanmean(R[..., sl].reshape(R.shape[:-1] + (nb, MP.BIN)), axis=-1)
        REb = np.nanmean(RE[..., sl].reshape(RE.shape[:-1] + (nb, MP.BIN)), axis=-1)
        Wb = np.nanmean(wave[..., sl].reshape(wave.shape[:-1] + (nb, MP.BIN)), axis=-1)
        Rb[..., :MP.EDGE // MP.BIN + 1] = np.nan; Rb[..., -(MP.EDGE // MP.BIN + 1):] = np.nan
        Rb[MP.lowbl(blm, MP.BIN)[None].repeat(Rb.shape[0], 0)] = np.nan
        ph = fits.PrimaryHDU(); h = ph.header; MP.hdr_common(h, arm)
        h["BUNIT"] = ("ratio", "(DL - SKY - scattered) / BL(t_DL)")
        h["SMOOTH"] = MP.SMOOTH; h["BINROWS"] = MP.BIN
        h["F_E"] = ("per frame", "linear f_E(t) from velocity_global.py")
        for k, n in enumerate(names):
            h[f"PLANE{k}"] = n
        h[f"PLANE{len(names)}"] = "coadd"
        MP.write(os.path.join(outdir, "ratio", f"broadband_ratio_corr_{arm}.fits"),
                 [ph, fits.ImageHDU(Rb.astype(np.float32), name="RATIO"), fits.ImageHDU(REb.astype(np.float32), name="ERR"),
                  fits.ImageHDU(Wb, name="WAVE")])
        fe_used = np.array([fe_lin(mjd[n]) for n in names])
        np.savez(f"{E.ROOT}/work/scatter_fit_{arm}.npz", names=np.array(names), f_e=float(np.mean(fe_used)), f_e_frames=fe_used,
                 f_e_err=fe_err, corr=corr,
                 corr_coadd=co, corr_coadd_var=cov, ratio_corr_binned=Rb, ratio_corr_err_binned=REb, wave_binned=Wb)
    keys = []
    for r in out:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(outdir, "earthshine_fraction.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in out:
            w.writerow({k: r.get(k, "") for k in keys})
    print("wrote earthshine_fraction.csv, dl_minus_sky_corr/, ratio/broadband_ratio_corr_*.fits")


if __name__ == "__main__":
    main(sys.argv[1])
