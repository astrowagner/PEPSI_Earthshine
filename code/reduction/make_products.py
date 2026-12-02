#!/usr/bin/env python3
"""Write the LD-2026B-002 Nov 30 UT spectral products: 1D spectra, DL - SKY, co-adds and the broad-band ratio.

Steps (reduction note section 6):

1. 1D spectra: every science frame's extracted count rates (ADU/s, not
   blaze-corrected), variance and vacuum wavelengths in the LBT frame (F1,
   F3 and F4 registered to F2 with the BL spectra, es_common.wavecal()), one
   FITS file per frame (all four fibers of both sides). The per-arm
   calibration file holds the wavelength solution (registered and ThAr-only
   coefficients) and the blaze function.
2. DL - SKY(t_DL): for each DL frame and fiber, SKY interpolated linearly in
   time between the bracketing SKY frames (count rates, so the 480 s and 600 s
   exposures combine directly). The first DL precedes every SKY frame, so the
   first SKY is used and the product is flagged (header SKYEXTRP = T).
3. Co-add of the five DL - SKY spectra per arm, order and fiber with
   inverse-variance weights that are constant along each order (the median
   variance of the order), so the weighting does not imprint the line
   pattern. Done in the LBT frame: the earthshine solar lines drift by
   ~130 m/s over the DL frames, so the co-add is for S/N and continuum work,
   not for the O2 velocity analysis.
4. SKY - FAR for each SKY frame (scattered moonlight near the limb).
5. Broad-band ratio (DL - SKY) / BL(t_DL): BL visits are the mean of their two
   frames and are interpolated linearly in time to each DL mid-time; numerator
   and denominator are each smoothed with a 401-row boxcar (about 6 A in CD6
   and 3.7 A in CD3, several solar-line widths, so the ~1 km/s solar-line
   offset averages out), divided and binned to 50 rows; bins where the
   smoothed BL is below 25% of its order median (blaze fall-off) are masked. The ratio includes
   the BL/DL surface-albedo ratio (different terrain) and Earth's own O2/H2O
   absorption.

Usage
-----
python3 make_products.py OUTDIR

Parameters
----------
OUTDIR : str
    Output folder (created); products go in its spectra/, dl_minus_sky/,
    sky_minus_far/, ratio/ and calib/ subfolders.

Returns
-------
None
    Writes the FITS files described above and prints a summary of DL, SKY and
    DL - SKY levels per arm and fiber.
"""
import functools
import os
import sys
import numpy as np
from astropy.io import fits
from astropy.time import Time
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

SMOOTH = 401
BIN = 50
EDGE = 150


def hdr_common(h, arm):
    """Add the keywords every product shares.

    Parameters
    ----------
    h : astropy.io.fits.Header
        Header to update in place.
    arm : str
        "r" or "b".
    """
    h["PROGRAM"] = ("LD-2026B-002", "LBT DDT earthshine program")
    h["ARM"] = (E.ARMS[arm], "PEPSI arm")
    h["CROSDIS"] = ("6: 7419 - 9067" if arm == "r" else "3: 4800 - 5441", "cross disperser")
    h["BUNIT"] = ("ADU/s", "count rate per row, not blaze-corrected")
    h["GAIN"] = (E.GAIN, "e-/ADU")
    h["WAVEUNIT"] = ("Angstrom", "vacuum, LBT frame, no velocity correction")
    h["AXES"] = ("(order, group, row)", "NAXIS1=row, NAXIS2=group, NAXIS3=order")
    h["NORDER"] = (len(E.ORDERS), "complete echelle orders kept")
    for k, g in enumerate(range(4)):
        h[f"GROUP{g}"] = (E.FIBER_LABEL[arm][g], "fiber of extracted group (same in both arms)")
    h["FIBERS"] = ("SX/DX object/sky identity of F1-F4 not yet known", "see README")
    h["PIPELINE"] = ("LD-2026B-002 preliminary v0.5", "Claude reduction, 2026-12-02")
    h["BGMETHOD"] = (bg_method(arm), "extraction background (pepsi_extract.py ES_BG)")
    h["WREGIST"] = (wave_register(arm), "fibers registered to F2 (wavecal_register.py)")


def bg_method(arm):
    """Return the background method recorded in the arm's science extractions.

    Parameters
    ----------
    arm : str
        "r" or "b".

    Returns
    -------
    str
        The ``bg_method`` of the first science frame in es_common.EXTRACT
        ("amp" or "median"); "median" for extractions made before the key
        existed (v0.3); "unknown" if no frame is found.
    """
    import glob
    fs = sorted(glob.glob(f"{E.EXTRACT}/{E.PREFIX[arm]}.20261130.0*.npz"))
    if not fs:
        return "unknown"
    z = np.load(fs[0], allow_pickle=True)
    return str(z["bg_method"]) if "bg_method" in z.files else "median"


@functools.lru_cache(maxsize=None)
def wave_register(arm):
    """Return which fibers' wavelength solutions are registered to F2.

    Parameters
    ----------
    arm : str
        "r" or "b".

    Returns
    -------
    str
        Fibers with at least one registered order, e.g. "F1,F3,F4", or
        "none" (es_common.wavecal()).
    """
    reg = E.wavecal(arm)["registered"]
    fib = [E.FIBER_LABEL[arm][g] for g in range(4) if reg[:, g].any()]
    return ",".join(sorted(fib)) if fib else "none"


def write(path, hdus):
    """Write a list of HDUs to a FITS file, replacing an existing one.

    Parameters
    ----------
    path : str
        Output path.
    hdus : list of astropy.io.fits HDU
        Primary HDU first.
    """
    fits.HDUList(hdus).writeto(path, overwrite=True)


def smooth(f, n=SMOOTH):
    """Return a NaN-aware running mean along the last axis.

    Parameters
    ----------
    f : ndarray, shape (..., n_row)
        Input spectra.
    n : int, default SMOOTH
        Boxcar width in rows.

    Returns
    -------
    ndarray, shape (..., n_row)
        Boxcar mean over finite values; NaN where fewer than half are finite.
    """
    ok = np.isfinite(f)
    num = uniform_filter1d(np.where(ok, f, 0.0), n, axis=-1, mode="nearest")
    den = uniform_filter1d(ok.astype(float), n, axis=-1, mode="nearest")
    return np.where(den > 0.5, num / np.where(den > 0, den, 1), np.nan)


def lowbl(bl, nbin, frac=0.25):
    """Return the binned rows where the smoothed BL is below a fraction of its order median.

    Parameters
    ----------
    bl : ndarray, shape (o, 4, n)
        BL spectrum (count rates).
    nbin : int
        Rows per bin.
    frac : float, default 0.25
        Threshold relative to the median of each order and group.

    Returns
    -------
    ndarray of bool, shape (o, 4, n // nbin)
        True where the bin's smoothed BL is below frac times the order median
        (blaze fall-off at the order ends), masked in the ratio products.
    """
    sm = smooth(bl)
    nb = sm.shape[-1] // nbin
    b = np.nanmean(sm[..., :nb * nbin].reshape(sm.shape[:-1] + (nb, nbin)), axis=-1)
    med = np.nanmedian(b, axis=-1, keepdims=True)
    return ~(b > frac * med)


def main(outdir):
    """Build every product; see the module docstring.

    Parameters
    ----------
    outdir : str
        Output folder.
    """
    for sub in ("spectra", "dl_minus_sky", "sky_minus_far", "ratio", "calib"):
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)
    rows = E.frame_log()
    for arm in ("r", "b"):
        wc = E.wavecal(arm)
        bz = E.blaze(arm)
        wave = wc["wave"]

        # per-arm calibration file
        ph = fits.PrimaryHDU(); hdr_common(ph.header, arm)
        ph.header["THAR"] = (f"{E.PREFIX[arm]}.20261130.019", "ThAr frame of the wavelength solution")
        ph.header["FLATS"] = ("traces 20261130.021-024", "master flat (set B) giving the blaze")
        tab = fits.BinTableHDU.from_columns([
            fits.Column(name="INDEX", format="J", array=E.ORDERS),
            fits.Column(name="M", format="J", array=wc["m"]),
            fits.Column(name="LAMBDA_CEN", format="4D", array=np.array([[np.exp(c[3]) for c in wc["coef"][i]] for i in range(len(E.ORDERS))])),
            fits.Column(name="COEF", format="16D", array=wc["coef"].reshape(len(E.ORDERS), 16)),
            fits.Column(name="COEF_THAR", format="16D", array=wc["coef_thar"].reshape(len(E.ORDERS), 16)),
            fits.Column(name="REGISTERED", format="4L", array=wc["registered"]),
            fits.Column(name="RMS_MS", format="4D", array=wc["rms_ms"]),
            fits.Column(name="NLINES", format="4J", array=wc["nlines"]),
            fits.Column(name="FLAG", format="4J", array=wc["flag"])], name="WAVECAL")
        tab.header["COMMENT"] = "COEF: per group 4 np.polyval coefficients of ln(lambda/A) in t=(row-4050)/4050"
        tab.header["COMMENT"] = "COEF = COEF_THAR (ThAr fit) - v(t)/c where REGISTERED: offset from F2 in BL"
        tab.header["COMMENT"] = "RMS_MS, NLINES, FLAG: ThAr fit; FLAG 0 own lines, 1 refined after lag transfer, 2 transferred"
        write(os.path.join(outdir, "calib", f"wavecal_blaze_{arm}.fits"),
              [ph, fits.ImageHDU(wave, name="WAVE"), fits.ImageHDU(bz.astype(np.float32), name="BLAZE"), tab])

        # 1. per-frame spectra
        for r in rows:
            if r["arm_key"] != arm:
                continue
            fl, va = E.load_spec(r["name"])
            ph = fits.PrimaryHDU(); h = ph.header; hdr_common(h, arm)
            h["ORIGFILE"] = (r["file"], "raw frame")
            h["OBJECT"] = r["object"]
            h["HNOTE"] = (r["note"], "header NOTE of the raw frame")
            h["TARGET"] = (r["target"], "executed sequence (reduction note sec. 3)")
            h["VISIT"] = (int(r["visit"]), "visit / DL / SKY number within the target class")
            h["EXPTIME"] = (float(r["exptime_s"]), "s")
            h["MID-UT"] = (r["mid_ut"], "mid-exposure UTC (JD-OBS)")
            h["MJD-MID"] = (r["mjd"], "mid-exposure MJD UTC")
            h["AIRMASS"] = (float(r["airmass"]), "header")
            write(os.path.join(outdir, "spectra", f"{r['name']}_1d.fits"),
                  [ph, fits.ImageHDU(fl.astype(np.float32), name="FLUX"), fits.ImageHDU(va.astype(np.float32), name="VAR"),
                   fits.ImageHDU(wave, name="WAVE")])

        # 2. DL - SKY(t)
        sky = E.visits(rows, arm, "SKY")
        far = E.visits(rows, arm, "FAR")[0]
        bl = E.visits(rows, arm, "BL")
        dls = [r for r in rows if r["arm_key"] == arm and r["target"] == "DL"]
        dlsky, dlsky_var, ratios, ratio_err, names = [], [], [], [], []
        print(f"{E.ARMS[arm]}: SKY visits at {[Time(s['mjd'], format='mjd').isot[11:19] for s in sky]}, "
              f"BL visits at {[Time(b['mjd'], format='mjd').isot[11:19] for b in bl]}")
        for r in dls:
            fl, va = E.load_spec(r["name"])
            s, sv, (a, b, w), extr = E.interp_time(r["mjd"], [x["mjd"] for x in sky], [x["flux"] for x in sky], [x["var"] for x in sky])
            d, dv = fl - s, va + sv
            dlsky.append(d); dlsky_var.append(dv); names.append(r["name"])
            ph = fits.PrimaryHDU(); h = ph.header; hdr_common(h, arm)
            h["DLFRAME"] = (r["file"], "DL frame")
            h["VISIT"] = (int(r["visit"]), "DL number")
            h["MID-UT"] = (r["mid_ut"], "DL mid-exposure UTC")
            h["MJD-MID"] = r["mjd"]
            h["SKYA"] = (sky[a]["names"][0], "SKY frame a"); h["SKYB"] = (sky[b]["names"][0], "SKY frame b")
            h["SKYW"] = (float(w), "SKY = (1-w) SKYA + w SKYB")
            h["SKYEXTRP"] = (bool(extr), "T: DL outside SKY times, nearest SKY used")
            write(os.path.join(outdir, "dl_minus_sky", f"{r['name']}_dlsky.fits"),
                  [ph, fits.ImageHDU(d.astype(np.float32), name="FLUX"), fits.ImageHDU(dv.astype(np.float32), name="VAR"),
                   fits.ImageHDU(wave, name="WAVE")])
            # 5. broad-band ratio
            blt, blv, _, bextr = E.interp_time(r["mjd"], [x["mjd"] for x in bl], [x["flux"] for x in bl], [x["var"] for x in bl])
            num, den = smooth(d), smooth(blt)
            rat = num / den
            # error of the smoothed numerator (variance of a boxcar mean), denominator noise negligible
            nerr = np.sqrt(smooth(dv) / SMOOTH)
            ratios.append(rat); ratio_err.append(np.abs(nerr / den))
            lev = [np.nanmedian(fl[:, g, 2000:6000]) for g in range(4)]
            levs = [np.nanmedian(s[:, g, 2000:6000]) for g in range(4)]
            print(f"  {r['name']} DL {r['mid_ut'][11:19]}: SKY w={w:.2f} (a={a}, b={b}{', extrapolated' if extr else ''}); "
                  f"(DL-SKY)/DL per group = {np.round([(x - y) / x for x, y in zip(lev, levs)], 3)}")

        # 3. co-add
        D = np.array(dlsky); V = np.array(dlsky_var)
        wgt = 1.0 / np.nanmedian(np.where(np.isfinite(V), V, np.nan)[:, :, :, EDGE:-EDGE], axis=3)   # (frame, order, group)
        Wf = np.where(np.isfinite(D) & np.isfinite(V), wgt[:, :, :, None], 0.0)
        co = np.nansum(np.where(Wf > 0, D, 0.0) * Wf, axis=0) / np.where(Wf.sum(0) > 0, Wf.sum(0), np.nan)
        cov = np.nansum(np.where(Wf > 0, V, 0.0) * Wf ** 2, axis=0) / np.where(Wf.sum(0) > 0, Wf.sum(0), np.nan) ** 2
        ph = fits.PrimaryHDU(); h = ph.header; hdr_common(h, arm)
        h["NCOMBINE"] = (len(names), "DL - SKY frames co-added")
        for k, n in enumerate(names):
            h[f"FRAME{k + 1}"] = n
        h["WEIGHTS"] = ("1/median(VAR) per frame, order, group", "constant along each order")
        h["COMMENT"] = "Co-added in the LBT frame: solar lines drift ~130 m/s, Earth O2 ~130 m/s over the DL frames."
        wt = fits.ImageHDU((wgt / wgt.sum(0)).astype(np.float32), name="WEIGHT")
        wt.header["COMMENT"] = "normalized weights, shape (frame, order, group)"
        write(os.path.join(outdir, "dl_minus_sky", f"coadd_dlsky_{arm}.fits"),
              [ph, fits.ImageHDU(co.astype(np.float32), name="FLUX"), fits.ImageHDU(cov.astype(np.float32), name="VAR"),
               fits.ImageHDU(wave, name="WAVE"), wt])

        # 4. SKY - FAR
        for s in sky:
            d = s["flux"] - far["flux"]
            ph = fits.PrimaryHDU(); h = ph.header; hdr_common(h, arm)
            h["SKYFRAME"] = s["names"][0]; h["FARFRAME"] = far["names"][0]
            write(os.path.join(outdir, "sky_minus_far", f"{s['names'][0]}_skyfar.fits"),
                  [ph, fits.ImageHDU(d.astype(np.float32), name="FLUX"), fits.ImageHDU((s["var"] + far["var"]).astype(np.float32), name="VAR"),
                   fits.ImageHDU(wave, name="WAVE")])
        print(f"  FAR/SKY median per group: {np.round([np.nanmedian(far['flux'][:, g, 2000:6000]) / np.nanmedian(sky[1]['flux'][:, g, 2000:6000]) for g in range(4)], 4)}")

        # 5. ratio file (binned)
        tmean = float(np.mean([r["mjd"] for r in dls]))
        bl_mean = E.interp_time(tmean, [x["mjd"] for x in bl], [x["flux"] for x in bl], [x["var"] for x in bl])[0]
        R = np.array(ratios + [smooth(co) / smooth(bl_mean)])
        RE = np.array(ratio_err + [np.abs(np.sqrt(smooth(cov) / SMOOTH) / smooth(bl_mean))])
        nb = E.NROW // BIN
        sl = slice(0, nb * BIN)
        Rb = np.nanmean(R[..., sl].reshape(R.shape[:-1] + (nb, BIN)), axis=-1)
        REb = np.nanmean(RE[..., sl].reshape(RE.shape[:-1] + (nb, BIN)), axis=-1)
        Wb = np.nanmean(wave[..., sl].reshape(wave.shape[:-1] + (nb, BIN)), axis=-1)
        Rb[..., :EDGE // BIN + 1] = np.nan; Rb[..., -(EDGE // BIN + 1):] = np.nan
        Rb[lowbl(bl_mean, BIN)[None].repeat(Rb.shape[0], 0)] = np.nan
        ph = fits.PrimaryHDU(); h = ph.header; hdr_common(h, arm)
        h["BUNIT"] = ("ratio", "(DL - SKY) / BL(t_DL), count rates")
        h["SMOOTH"] = (SMOOTH, "boxcar rows, numerator and denominator")
        h["BINROWS"] = (BIN, "rows per bin after smoothing")
        for k, n in enumerate(names):
            h[f"PLANE{k}"] = (n, "DL frame of this plane")
        h[f"PLANE{len(names)}"] = ("coadd", "co-added DL - SKY over BL at the mean DL time")
        h["COMMENT"] = "Includes the BL/DL surface-albedo ratio and Earth's O2/H2O absorption; not E(lambda)."
        write(os.path.join(outdir, "ratio", f"broadband_ratio_{arm}.fits"),
              [ph, fits.ImageHDU(Rb.astype(np.float32), name="RATIO"), fits.ImageHDU(REb.astype(np.float32), name="ERR"),
               fits.ImageHDU(Wb, name="WAVE")])
        np.savez(f"{E.ROOT}/work/products_{arm}.npz", dlsky=D, dlsky_var=V, coadd=co, coadd_var=cov, names=np.array(names),
                 ratio_binned=Rb, ratio_err_binned=REb, wave_binned=Wb)
    print("done")


if __name__ == "__main__":
    main(sys.argv[1])
