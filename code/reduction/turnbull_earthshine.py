#!/usr/bin/env python3
"""Earthshine spectrum by the method of Turnbull et al. (2006, ApJ 644, 551) from the BL, DL, SKY and FAR frames.

Turnbull et al. (their Eqs. 1 and 5-7) take the earthshine spectrum as

    ES = [(DM - Sky_DM) / BM] (R_BM / R_DM),    Sky_DM = Sky_far + f (Sky_near - Sky_far),

with DM the dark Moon, BM the bright Moon (not sky-subtracted), Sky_near the
sky next to the dark limb, Sky_far blank sky far from the Moon (airglow and
other additive terms), f the factor by which the scattered moonlight at the
dark-limb position exceeds that at Sky_near, and R_BM / R_DM the ratio of the
lunar reflectances at the bright-Moon and dark-Moon phase angles. With DM =
DL, BM = BL, Sky_near = SKY and Sky_far = FAR this is

    ES = [(DL - SKY) - (f - 1)(SKY - FAR)] / BL x P(lambda),

evaluated per DL frame, fiber group, order and row, with SKY and BL linearly
interpolated to the DL mid-time (es_common.interp_time; nearest frame outside
their range, as for DL - SKY in make_products.py), FAR the single far-sky
frame taken before DL1, and P = R_BM / R_DM. f = 1 gives (DL - SKY)/BL, the
ratio of the preliminary releases (FAR then cancels).

Departures from Turnbull et al., forced by the data:

1. f. Turnbull et al. fit f together with a model of the Earth's spectrum
   (f = 1.10 +- 0.02). No such model is fitted here. f is set instead from
   the earthshine fraction f_E of DL - SKY measured with the solar-line
   velocities (velocity_global.py): in their model the residual scattered
   light in DL - SKY, (1 - f_E)(DL - SKY), is (f - 1)(SKY - FAR), so

       f - 1 = (1 - f_E) B(DL - SKY) / B(SKY - FAR),

   with B(x) the sum over orders and fibers F1-F3 (the fibers of f_E) of
   the median of x over rows 2000-6000 outside the telluric windows.
   Turnbull et al. fit one f to the mean of their spectra, for all
   wavelengths. Likewise f is set per arm from the all-frame f_E and B of the
   frame means of DL - SKY and SKY - FAR, and one f is used for both arms when
   the two agree (chi^2 probability above P_MIN). That a single f holds for
   all frames, as they assumed, is tested with f computed per DL frame from
   the per-frame f_E (weighted mean and chi^2 per arm). ES is also given for
   f = 1.10 (their value) and f = 1.
2. The scattered-light term. Turnbull et al. fit their Sky_near - Sky_far
   (R ~ 300) with lambda^-4 + a lambda^-1.3 + b (a = 2.99, b = 0.38). The
   same form is fitted here to B_i(SKY - FAR) / B_i(BL) per order i, both
   arms together, as their test that the term is scattered moonlight
   (Rayleigh + aerosol + constant), but the measured SKY - FAR is what is
   subtracted: at R = 250,000 the scattered moonlight differs from BL at the
   scale of single lines (rotational Raman filling-in of the solar lines,
   telluric lines at another airmass and time, the frame-to-frame response),
   and SKY - FAR is ~15-55 times brighter than the earthshine, so a smooth
   model leaves residuals of the size of the earthshine. ES with the smooth model,
   (DL - FAR)/BL - f S(lambda), is computed for comparison only.
3. Phase correction P. Turnbull et al. use constant x (1 + 0.42 lambda/um)
   for BM at a phase angle of ~120 deg and DM at ~0 deg, valid for 0.7-2.4
   um (smaller below 0.7 um). Here the BL phase angle alpha (~81 deg; computed
   with the astropy built-in ephemeris for LBT at the mean DL time) sets the
   slope by linear scaling, beta = 0.42 alpha / 120 deg per um (an
   assumption, not from the paper), and P = (1 + beta lambda) / (1 + beta
   0.5 um), equal to 1 at 0.5 um. P changes only the broad-band slope (2-4%
   across an arm, ~8% between the arms; the blue arm lies outside the stated
   validity range), so ES is given with and without it.
4. Airglow. FAR, taken before DL1 at airmass 1.28, shows airglow lines
   (red arm) stronger than those in SKY, which would leave
   (f - 1)(airglow_FAR - airglow_SKY) in ES, while in DL - SKY the airglow
   of the two adjacent pointings cancels. Rows where FAR shows emission
   lines or other positive outliers (airglow_rows) are removed from every
   variant and from the band sums B.

Frames are combined as in Turnbull et al.: straight mean of the five
per-frame spectra, error of the mean = rms over the frames / sqrt(5); the
propagated photon + read noise is given for comparison. Fibers F1-F4 are
summed on the wavelengths of group 0 (numerator and BL separately, NaN where
any fiber lacks data), as in the release figure (share_full_spectrum.py).

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 turnbull_earthshine.py OUTDIR

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder holding work/ and reduced_local/ (environment variable
    ES_ROOT, read by es_common.py); reduced_local/velocity_global.csv gives
    the per-frame f_E.
OUTDIR : str
    Output folder (created if missing).

Returns
-------
None
    Writes OUTDIR/turnbull_f.csv (f per DL frame, the weighted means and the
    adopted f), OUTDIR/turnbull_scatter_fit.csv (smooth fits of the scattered
    light), OUTDIR/turnbull_level.csv (per arm and order: ES/BL levels, f_E
    implied, phase factor, errors and S/N), OUTDIR/turnbull_es_<arm>.npz (the
    spectra; keys in main()) and OUTDIR/turnbull_summary.txt, and prints the
    summary.
"""
import csv
import os
import sys
import warnings
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

F_TURNBULL = 1.10                     # Turnbull et al. (2006), sec. 2.4
BETA_120 = 0.42                       # per um, their Eq. 9 (phase angle ~120 deg)
ALPHA_REF = 120.0                     # deg, bright-Moon phase angle of their Eq. 9
LAMBDA_NORM = 0.5                     # um, where P = 1 (their Fig. 7 normalization)
TURNBULL_AB = (2.99, 0.38)            # their a and b of lambda^-4 + a lambda^-1.3 + b
F13 = ["F1", "F2", "F3"]              # fibers of the f_E measurement (velocity_global.py)
ROWS_C = slice(2000, 6000)            # order centers for the band sums
EDGE = 150                            # rows dropped at each order end (as in the release figure)
RES_ROWS = 2.15                       # rows per resolution element (qa_plots.py)
P_MIN = 0.01                          # chi^2 probability for accepting a common f (my pick)
AIRGLOW_WIN, AIRGLOW_SIG, AIRGLOW_GROW = 101, 5.0, 3   # FAR emission-line flags: running median rows, sigma, growth rows (my picks)
LBT_LAT, LBT_LON, LBT_H = 32.7013, -109.8891, 3221.0   # deg, deg, m (earth_moon_views.py)
VARIANTS = ("adopted", "f110", "f100", "smooth")


def phase_angle(mjd):
    """Return the lunar phase angle (Sun-Moon-observer) seen from LBT.

    Parameters
    ----------
    mjd : float
        Time, MJD UTC.

    Returns
    -------
    alpha : float
        Phase angle, deg.
    frac : float
        Illuminated fraction of the lunar disk, (1 + cos alpha) / 2.
    """
    import astropy.units as u
    from astropy.time import Time
    from astropy.coordinates import EarthLocation, get_body, solar_system_ephemeris
    t = Time(mjd, format="mjd", scale="utc")
    loc = EarthLocation.from_geodetic(LBT_LON * u.deg, LBT_LAT * u.deg, LBT_H * u.m)
    with solar_system_ephemeris.set("builtin"):
        moon, sun = get_body("moon", t, loc), get_body("sun", t, loc)
    elong = moon.separation(sun).to(u.rad).value
    rs, rm = sun.distance.to(u.km).value, moon.distance.to(u.km).value
    alpha = float(np.degrees(np.arctan2(rs * np.sin(elong), rm - rs * np.cos(elong))))
    return alpha, 0.5 * (1.0 + np.cos(np.radians(alpha)))


def telluric_mask(wave, arm):
    """Return True where a row lies in a telluric window of es_common.TELLURIC.

    Parameters
    ----------
    wave : ndarray, shape (o, g, n)
        Wavelengths (A) of o orders, g fiber groups and n rows.
    arm : str
        "r" or "b".

    Returns
    -------
    ndarray of bool, shape (o, g, n)
    """
    m = np.zeros(wave.shape, bool)
    for a, b in E.TELLURIC[arm]:
        m |= (wave >= a) & (wave <= b)
    return m


def order_bands(x, y, groups, tmask):
    """Return the per-order band sums of two spectra over a set of fiber groups.

    The band value of one order and group is the median over rows 2000-6000
    outside the telluric windows; an order and group enters only where both
    spectra have at least 500 finite rows there, so that x and y are summed
    over the same orders and groups.

    Parameters
    ----------
    x, y : ndarray, shape (o, g, n)
        Spectra (count rates) of o orders, g groups and n rows.
    groups : list of int
        Fiber groups to sum.
    tmask : ndarray of bool, shape (o, g, n)
        Telluric rows (telluric_mask).

    Returns
    -------
    bx, by : ndarray, shape (o,)
        Sums over the groups of the medians; NaN for an order with no valid
        group.
    """
    bx, by = np.full(x.shape[0], np.nan), np.full(x.shape[0], np.nan)
    for i in range(x.shape[0]):
        sx = sy = 0.0
        n = 0
        for g in groups:
            xs, ys, ts = x[i, g, ROWS_C], y[i, g, ROWS_C], tmask[i, g, ROWS_C]
            ok = np.isfinite(xs) & np.isfinite(ys) & ~ts
            if ok.sum() >= 500:
                sx += np.median(xs[ok]); sy += np.median(ys[ok]); n += 1
        if n:
            bx[i], by[i] = sx, sy
    return bx, by


def airglow_rows(far, far_var):
    """Return the rows where the FAR frame shows emission lines (airglow) or other positive outliers.

    FAR enters ES as +(f - 1) FAR, so its airglow lines, which differ from
    those in SKY and DL (FAR was taken earlier and at higher airmass),
    would leave (f - 1)(airglow_FAR - airglow_SKY) in ES; in DL - SKY the
    airglow of the two adjacent pointings cancels. A row is flagged where
    FAR exceeds its running median (AIRGLOW_WIN rows) by more than
    AIRGLOW_SIG times its noise; flags are grown by AIRGLOW_GROW rows.

    Parameters
    ----------
    far, far_var : ndarray, shape (o, g, n)
        FAR count rates and variances of o orders, g fiber groups and n rows.

    Returns
    -------
    ndarray of bool, shape (o, g, n)
        True for flagged rows.
    """
    from scipy.ndimage import median_filter, binary_dilation
    flag = np.zeros(far.shape, bool)
    for i in range(far.shape[0]):
        for g in range(far.shape[1]):
            x, v = far[i, g], far_var[i, g]
            ok = np.isfinite(x) & np.isfinite(v) & (v > 0)
            if ok.sum() < 1000:
                continue
            base = median_filter(np.where(ok, x, np.nanmedian(x[ok])), size=AIRGLOW_WIN, mode="nearest")
            with np.errstate(invalid="ignore", divide="ignore"):
                hit = ok & ((x - base) / np.sqrt(v) > AIRGLOW_SIG)
            flag[i, g] = binary_dilation(hit, iterations=AIRGLOW_GROW)
    return flag


def fit_scatter(lam, y, fixed_ab=None):
    """Fit the scattered-light form of Turnbull et al., c (lambda^-4 + a lambda^-1.3 + b).

    Parameters
    ----------
    lam : ndarray, shape (k,)
        Wavelengths, um, of k points (order centers).
    y : ndarray, shape (k,)
        Scattered light relative to BL at those wavelengths.
    fixed_ab : tuple of float or None, default None
        (a, b) to hold fixed (only c fitted); None fits c, a and b (linear
        least squares in c, c a, c b).

    Returns
    -------
    dict
        ``c``, ``a``, ``b``, ``model`` (shape (k,)) and ``rms_frac`` (rms of
        y / model - 1).
    """
    ok = np.isfinite(lam) & np.isfinite(y)
    if fixed_ab is None:
        A = np.stack([lam ** -4, lam ** -1.3, np.ones_like(lam)], axis=1)
        p, *_ = np.linalg.lstsq(A[ok], y[ok], rcond=None)
        c, a, b = p[0], p[1] / p[0], p[2] / p[0]
    else:
        a, b = fixed_ab
        shape = lam ** -4 + a * lam ** -1.3 + b
        c = float(np.sum(shape[ok] * y[ok]) / np.sum(shape[ok] ** 2))
    model = c * (lam ** -4 + a * lam ** -1.3 + b)
    return dict(c=float(c), a=float(a), b=float(b), model=model, rms_frac=float(np.sqrt(np.nanmean((y[ok] / model[ok] - 1) ** 2))))


def onto(a, wave, i):
    """Return one order summed over the four fiber groups on the wavelengths of group 0.

    Parameters
    ----------
    a : ndarray, shape (o, 4, n)
        Spectrum or variance of o orders and n rows.
    wave : ndarray, shape (o, 4, n)
        Wavelengths (A).
    i : int
        Order index.

    Returns
    -------
    ndarray, shape (n,)
        Sum after linear interpolation onto group 0's wavelengths; NaN where
        any group lacks data, so that the mix of fibers is the same at every
        row (as share_full_spectrum.py).
    """
    w0 = wave[i, 0]
    out = []
    for g in range(4):
        wg = wave[i, g]
        o = np.argsort(wg)
        out.append(np.interp(w0, wg[o], a[i, g][o], left=np.nan, right=np.nan))
    return np.sum(out, axis=0)


def load_frames(rows, arm):
    """Return the DL frames of one arm with SKY and BL interpolated to their mid-times, and FAR.

    Parameters
    ----------
    rows : list of dict
        Frame log rows (es_common.frame_log()).
    arm : str
        "r" or "b".

    Returns
    -------
    frames : list of dict
        Per DL frame in time order: ``name``, ``mjd``, ``mid_ut``, ``dl``,
        ``dl_var``, ``sky``, ``sky_var``, ``bl``, ``bl_var`` (shape (15, 4,
        n), count rates and variances), ``sky_extrap`` and ``bl_extrap``
        (True where the DL time lies outside the SKY or BL times).
    far : dict
        ``flux``, ``var`` (shape (15, 4, n)) and ``name`` of the FAR frame.
    """
    sky = E.visits(rows, arm, "SKY")
    bl = E.visits(rows, arm, "BL")
    fv = E.visits(rows, arm, "FAR")
    if len(fv) != 1:
        raise ValueError(f"expected one FAR visit in arm {arm}, found {len(fv)}")
    far = dict(flux=fv[0]["flux"], var=fv[0]["var"], name=fv[0]["names"][0])
    out = []
    for r in sorted([r for r in rows if r["arm_key"] == arm and r["target"] == "DL"], key=lambda r: r["mjd"]):
        dl, dlv = E.load_spec(r["name"])
        s, sv, _, sx = E.interp_time(r["mjd"], [x["mjd"] for x in sky], [x["flux"] for x in sky], [x["var"] for x in sky])
        b, bv, _, bx = E.interp_time(r["mjd"], [x["mjd"] for x in bl], [x["flux"] for x in bl], [x["var"] for x in bl])
        out.append(dict(name=r["name"], mjd=r["mjd"], mid_ut=r["mid_ut"], dl=dl, dl_var=dlv, sky=s, sky_var=sv, bl=b, bl_var=bv,
                        sky_extrap=bool(sx), bl_extrap=bool(bx)))
    return out, far


def fe_table(path):
    """Return the earthshine fractions of velocity_global.py, per frame and over all frames.

    Parameters
    ----------
    path : str
        reduced_local/velocity_global.csv.

    Returns
    -------
    dict
        Frame name -> (f_E, error) for each DL frame, and "Red" and "Blue"
        -> (f_E, error) of all frames stacked.
    """
    out = {}
    for r in csv.DictReader(open(path)):
        if r["kind"] == "f_E per frame":
            out[r["frames"]] = (float(r["stacked_ms"]), float(r["err_ms"]))
        elif r["kind"].startswith("f_E = ") and r["frames"] == "all":
            out[r["arm"]] = (float(r["stacked_ms"]), float(r["err_ms"]))
    return out


def wmean(v, e):
    """Return the weighted mean, its error, chi^2, degrees of freedom and chi^2 probability.

    Parameters
    ----------
    v, e : array_like
        Values and 1-sigma errors.

    Returns
    -------
    tuple
        (mean, error, chi2, dof, p).
    """
    v, e = np.asarray(v, float), np.asarray(e, float)
    w = 1.0 / e ** 2
    m = float(np.sum(w * v) / np.sum(w))
    chi2 = float(np.sum(((v - m) / e) ** 2))
    dof = len(v) - 1
    return m, float(1.0 / np.sqrt(np.sum(w))), chi2, dof, float(stats.chi2.sf(chi2, dof)) if dof > 0 else 1.0


def main(outdir):
    """Compute f, the Turnbull earthshine spectra and the tables; see the module docstring.

    The npz file of each arm holds (float32 except ``wave``): ``wave``
    (shape (15, n); group-0 wavelengths, A, float64), ``m`` (echelle
    orders), ``frames`` (DL frame names),
    ``f`` (shape (5,); the adopted f, the same for every frame), for each
    variant V in adopted, f110, f100 and smooth: ``es_V`` (shape (15, n);
    mean over the frames of ES/BL, not phase-corrected), ``err_rms_V``
    (rms over the frames / sqrt(5)), ``err_prop_V`` (propagated error of the
    mean) and ``es_frames_V`` (shape (5, 15, n)); ``phase`` (shape (15, n);
    P), ``bl_sum`` (shape (15, n); mean BL over the DL times summed over
    fibers, ADU/s) and ``sky_ratio`` (shape (15, n); mean (SKY - FAR)/BL,
    the change of ES/BL per unit f). n = 8100 rows.

    Parameters
    ----------
    outdir : str
        Output folder.
    """
    os.makedirs(outdir, exist_ok=True)
    rows = E.frame_log()
    fe = fe_table(os.path.join(E.ROOT, "reduced_local", "velocity_global.csv"))
    data, ftab, summary = {}, [], []

    # pass 1: band ratios per frame and of the frame means, f, scattered light per order
    for arm in ("r", "b"):
        wc = E.wavecal(arm)
        wave = wc["wave"]
        tm = telluric_mask(wave, arm)
        gs = [E.FIBER_INDEX[arm][int(f[1]) - 1] for f in F13]
        frames, far = load_frames(rows, arm)
        ag = airglow_rows(far["flux"], far["var"])
        lam_um = np.array([np.nanmedian(wave[i, E.FIBER_INDEX[arm][1], ROWS_C]) for i in range(wave.shape[0])]) / 1e4
        per = []
        sum_d1 = np.zeros_like(frames[0]["dl"]); sum_ssc = np.zeros_like(frames[0]["dl"])
        for fr in frames:
            d1 = np.where(ag, np.nan, fr["dl"] - fr["sky"])
            ssc = np.where(ag, np.nan, fr["sky"] - far["flux"])
            sum_d1 += d1; sum_ssc += ssc
            bd, bs = order_bands(d1, ssc, gs, tm)
            bs2, bb = order_bands(ssc, fr["bl"], gs, tm)
            R = np.nansum(bd) / np.nansum(bs)
            fe_t, fe_e = fe[fr["name"]]
            per.append(dict(name=fr["name"], mid_ut=fr["mid_ut"], mjd=fr["mjd"], R=R, fe=fe_t, fe_err=fe_e,
                            f=1.0 + (1.0 - fe_t) * R, f_err=R * fe_e, scat=bs2 / bb, sky_extrap=fr["sky_extrap"]))
        bd, bs = order_bands(sum_d1 / len(frames), sum_ssc / len(frames), gs, tm)
        Rbar = np.nansum(bd) / np.nansum(bs)
        fa, fae = fe[E.ARMS[arm]]
        valid = np.isfinite(far["flux"]); valid[:, :, :EDGE] = False; valid[:, :, -EDGE:] = False
        data[arm] = dict(wave=wave, m=wc["m"], lam_um=lam_um, per=per, far_name=far["name"], Rbar=Rbar, fe_all=fa, fe_all_err=fae,
                         f_arm=1.0 + (1.0 - fa) * Rbar, f_arm_err=Rbar * fae, ag=ag, ag_frac=float(ag[valid].mean()))

    # f: adopted from the all-frame f_E (per arm, or common if the arms agree); per-frame constancy test
    fit = {}
    for arm in ("r", "b"):
        p = data[arm]["per"]
        fit[arm] = wmean([x["f"] for x in p], [x["f_err"] for x in p])
    allp = data["r"]["per"] + data["b"]["per"]
    fit["all"] = wmean([x["f"] for x in allp], [x["f_err"] for x in allp])
    fit["arms"] = wmean([data["r"]["f_arm"], data["b"]["f_arm"]], [data["r"]["f_arm_err"], data["b"]["f_arm_err"]])
    if fit["arms"][4] > P_MIN:
        mode = "common"
        f_use = {arm: fit["arms"][0] for arm in ("r", "b")}
    else:
        mode = "per arm"
        f_use = {arm: data[arm]["f_arm"] for arm in ("r", "b")}
    for arm in ("r", "b"):
        for x in data[arm]["per"]:
            ftab.append(dict(arm=E.ARMS[arm], what="per DL frame (constancy test)", dl_frame=x["name"], mid_ut=x["mid_ut"],
                             f_E=f"{x['fe']:.3f}", f_E_err=f"{x['fe_err']:.3f}", band_ratio_dlsky_over_skyfar=f"{x['R']:.5f}",
                             f=f"{x['f']:.4f}", f_err=f"{x['f_err']:.4f}", note=f"sky extrapolated: {x['sky_extrap']}"))
    for key, lab in (("r", "Red"), ("b", "Blue"), ("all", "both arms")):
        m, e, c2, dof, pp = fit[key]
        ftab.append(dict(arm=lab, what="weighted mean of the per-frame f", dl_frame="", mid_ut="", f_E="", f_E_err="",
                         band_ratio_dlsky_over_skyfar="", f=f"{m:.4f}", f_err=f"{e:.4f}", note=f"chi2 {c2:.2f} / {dof} dof, p = {pp:.3g}"))
    for arm in ("r", "b"):
        D = data[arm]
        ftab.append(dict(arm=E.ARMS[arm], what="from the all-frame f_E and the frame means", dl_frame="all", mid_ut="",
                         f_E=f"{D['fe_all']:.3f}", f_E_err=f"{D['fe_all_err']:.3f}", band_ratio_dlsky_over_skyfar=f"{D['Rbar']:.5f}",
                         f=f"{D['f_arm']:.4f}", f_err=f"{D['f_arm_err']:.4f}", note=""))
    m, e, c2, dof, pp = fit["arms"]
    ftab.append(dict(arm=f"adopted: {mode}", what="red and blue values above combined", dl_frame="", mid_ut="", f_E="", f_E_err="",
                     band_ratio_dlsky_over_skyfar="", f=f"red {f_use['r']:.4f}, blue {f_use['b']:.4f}", f_err="",
                     note=f"arms differ: chi2 {c2:.2f} / {dof} dof, p = {pp:.3g}; common f if p > {P_MIN}"))
    with open(os.path.join(outdir, "turnbull_f.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ftab[0])); w.writeheader(); w.writerows(ftab)

    # scattered-light fits, per DL frame, both arms together
    sfit, stab = [], []
    for k in range(5):
        lam = np.concatenate([data["r"]["lam_um"], data["b"]["lam_um"]])
        y = np.concatenate([data["r"]["per"][k]["scat"], data["b"]["per"][k]["scat"]])
        free, fixed = fit_scatter(lam, y), fit_scatter(lam, y, TURNBULL_AB)
        sfit.append(free)
        stab.append(dict(dl_time_of=data["r"]["per"][k]["name"].replace("pepsir.", ""), c=f"{free['c']:.5g}", a=f"{free['a']:.3f}",
                         b=f"{free['b']:.3f}", rms_frac=f"{free['rms_frac']:.4f}", c_turnbull_ab=f"{fixed['c']:.5g}",
                         rms_frac_turnbull_ab=f"{fixed['rms_frac']:.4f}",
                         scat_over_bl_red=f"{np.nanmedian(data['r']['per'][k]['scat']):.5f}",
                         scat_over_bl_blue=f"{np.nanmedian(data['b']['per'][k]['scat']):.5f}"))
    with open(os.path.join(outdir, "turnbull_scatter_fit.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stab[0])); w.writeheader(); w.writerows(stab)

    # phase angle at the mean DL time
    tmean = float(np.mean([x["mjd"] for x in data["r"]["per"]]))
    alpha, frac = phase_angle(tmean)
    a0, _ = phase_angle(min(x["mjd"] for x in data["r"]["per"]))
    a1, _ = phase_angle(max(x["mjd"] for x in data["r"]["per"]))
    beta = BETA_120 * alpha / ALPHA_REF

    # pass 2: spectra
    level = []
    for arm in ("r", "b"):
        D = data[arm]
        wave, nord = D["wave"], D["wave"].shape[0]
        frames, far = load_frames(rows, arm)
        es = {v: np.full((5, nord, E.NROW), np.nan) for v in VARIANTS}
        ev = {v: np.full((5, nord, E.NROW), np.nan) for v in VARIANTS}
        blsum = np.full((5, nord, E.NROW), np.nan)
        skr = np.full((5, nord, E.NROW), np.nan)
        w0 = wave[:, 0, :]
        lam_row = w0 / 1e4
        ag = D["ag"]
        for k, fr in enumerate(frames):
            d1 = np.where(ag, np.nan, fr["dl"] - fr["sky"])
            ssc = np.where(ag, np.nan, fr["sky"] - far["flux"])
            fa = f_use[arm]
            fvals = dict(adopted=fa, f110=F_TURNBULL, f100=1.0)
            # smooth scattered light S(lambda) relative to BL, from the joint fit of this DL time
            sf = sfit[k]
            for i in range(nord):
                B = onto(fr["bl"], wave, i)
                BV = onto(fr["bl_var"], wave, i)
                blsum[k, i] = B
                skr[k, i] = onto(ssc, wave, i) / B
                for v, fv in fvals.items():
                    num = onto(d1 - (fv - 1.0) * ssc, wave, i)
                    nv = onto(fr["dl_var"] + fv ** 2 * fr["sky_var"] + (fv - 1.0) ** 2 * far["var"], wave, i)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        es[v][k, i] = num / B
                        ev[v][k, i] = nv / B ** 2 + (num / B) ** 2 * BV / B ** 2
                S = sf["c"] * (lam_row[i] ** -4 + sf["a"] * lam_row[i] ** -1.3 + sf["b"])
                num = onto(np.where(ag, np.nan, fr["dl"] - far["flux"]), wave, i)
                nv = onto(fr["dl_var"] + far["var"], wave, i)
                with np.errstate(invalid="ignore", divide="ignore"):
                    es["smooth"][k, i] = num / B - fa * S
                    ev["smooth"][k, i] = nv / B ** 2 + (num / B) ** 2 * BV / B ** 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN rows at the order ends
            out = dict(wave=w0, m=D["m"], frames=np.array([fr["name"] for fr in frames]), f=np.full(len(frames), f_use[arm]),
                       phase=(1.0 + beta * lam_row) / (1.0 + beta * LAMBDA_NORM), bl_sum=np.nanmean(blsum, axis=0),
                       sky_ratio=np.nanmean(skr, axis=0))
            for v in VARIANTS:
                out[f"es_{v}"] = np.nanmean(es[v], axis=0)
                out[f"err_rms_{v}"] = np.nanstd(es[v], axis=0, ddof=1) / np.sqrt(es[v].shape[0])
                out[f"err_prop_{v}"] = np.sqrt(np.nansum(ev[v], axis=0)) / es[v].shape[0]
                out[f"es_frames_{v}"] = es[v]
        # float32 for everything but the wavelengths (keeps each file below ~20 MB; ES/BL needs ~5 significant digits)
        np.savez_compressed(os.path.join(outdir, f"turnbull_es_{arm}.npz"),
                            **{k: (v.astype(np.float32) if k != "wave" and getattr(v, "dtype", None) == np.float64 else v) for k, v in out.items()})

        # per-order table (order centers, outside telluric windows)
        for i in range(nord):
            sl = ROWS_C
            ok = np.isfinite(out["es_f100"][i, sl])
            for a, b in E.TELLURIC[arm]:
                ok &= ~((w0[i, sl] >= a) & (w0[i, sl] <= b))
            if ok.sum() < 500:
                continue
            med = {v: float(np.median(out[f"es_{v}"][i, sl][ok])) for v in VARIANTS}
            rms = float(np.median(out["err_rms_adopted"][i, sl][ok]))
            prop = float(np.median(out["err_prop_adopted"][i, sl][ok]))
            sk = float(np.median(out["sky_ratio"][i, sl][ok]))
            level.append(dict(arm=E.ARMS[arm], order_m=int(D["m"][i]), lambda_A=f"{np.median(w0[i, sl][ok]):.1f}",
                              es_bl_f100=f"{med['f100']:.6f}", es_bl_adopted=f"{med['adopted']:.6f}", es_bl_f110=f"{med['f110']:.6f}",
                              es_bl_smooth=f"{med['smooth']:.6f}", implied_f_E=f"{med['adopted'] / med['f100']:.3f}",
                              phase_P=f"{np.median(out['phase'][i, sl][ok]):.4f}",
                              d_es_bl_per_unit_f=f"{-sk:.5f}", rel_change_per_0p01_f=f"{-0.01 * sk / med['adopted']:.3f}",
                              err_rms_per_row=f"{rms:.6f}", err_prop_per_row=f"{prop:.6f}", rms_over_prop=f"{rms / prop:.3f}",
                              sn_res_measured=f"{med['adopted'] / rms * np.sqrt(RES_ROWS):.2f}",
                              sn_res_model=f"{med['adopted'] / prop * np.sqrt(RES_ROWS):.2f}"))
    with open(os.path.join(outdir, "turnbull_level.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(level[0])); w.writeheader(); w.writerows(level)

    # summary
    L = lambda arm, key: np.array([float(r[key]) for r in level if r["arm"] == E.ARMS[arm]])
    summary.append(f"Turnbull et al. (2006) earthshine, LD-2026B-002 v0.5 ({E.ROOT})")
    summary.append(f"FAR frames: red {data['r']['far_name']}, blue {data['b']['far_name']}; rows removed for FAR emission lines "
                   f"(airglow_rows): red {100 * data['r']['ag_frac']:.2f}%, blue {100 * data['b']['ag_frac']:.2f}% of rows per fiber")
    for arm in ("r", "b"):
        m, e, c2, dof, pp = fit[arm]
        fs = ", ".join(f"{x['f']:.4f}+-{x['f_err']:.4f}" for x in data[arm]["per"])
        summary.append(f"{E.ARMS[arm]} constancy test: f per DL frame {fs}; weighted mean {m:.4f} +- {e:.4f} "
                       f"(chi2 {c2:.2f}/{dof}, p = {pp:.3g})")
    m, e, c2, dof, pp = fit["all"]
    summary.append(f"All ten frames: weighted mean f = {m:.4f} +- {e:.4f} (chi2 {c2:.2f}/{dof}, p = {pp:.3g})")
    for arm in ("r", "b"):
        D = data[arm]
        summary.append(f"{E.ARMS[arm]} adopted input: all-frame f_E {D['fe_all']:.3f} +- {D['fe_all_err']:.3f}, "
                       f"B(DL - SKY)/B(SKY - FAR) of the frame means {D['Rbar']:.5f} -> f = {D['f_arm']:.4f} +- {D['f_arm_err']:.4f}")
    m, e, c2, dof, pp = fit["arms"]
    summary.append(f"Arms combined: {m:.4f} +- {e:.4f} (chi2 {c2:.2f}/{dof}, p = {pp:.3g}); adopted: {mode} "
                   f"(red {f_use['r']:.4f}, blue {f_use['b']:.4f}); Turnbull et al.: 1.10 +- 0.02")
    for arm in ("r", "b"):
        e1, ea, e11 = L(arm, "es_bl_f100"), L(arm, "es_bl_adopted"), L(arm, "es_bl_f110")
        summary.append(f"{E.ARMS[arm]}: median ES/BL f=1 {np.median(e1):.5f}, adopted {np.median(ea):.5f}, f=1.10 {np.median(e11):.5f}; "
                       f"implied f_E {np.median(ea / e1):.3f}; ES/BL change per 0.01 in f {np.median(L(arm, 'rel_change_per_0p01_f')):.2f} "
                       f"(relative); rms/prop {np.median(L(arm, 'rms_over_prop')):.2f}; S/N per res. element (5 frames, F1-F4) "
                       f"measured {np.median(L(arm, 'sn_res_measured')):.2f}, model {np.median(L(arm, 'sn_res_model')):.2f}")
    a_, b_ = np.median([s["a"] for s in sfit]), np.median([s["b"] for s in sfit])
    summary.append(f"Scattered light (SKY - FAR)/BL, both arms: a = {a_:.2f}, b = {b_:.2f} (median of 5 DL times; Turnbull 2.99, 0.38); "
                   f"rms about the fit {np.median([s['rms_frac'] for s in sfit]):.3f} (free) vs "
                   f"{np.median([float(s['rms_frac_turnbull_ab']) for s in stab]):.3f} (a, b fixed to Turnbull)")
    summary.append(f"Phase angle at the mean DL time {alpha:.2f} deg (range {a0:.2f}-{a1:.2f}; illuminated fraction {frac:.3f}); "
                   f"beta = {beta:.3f}/um; P(blue ends) {(1 + beta * 0.4746) / (1 + beta * LAMBDA_NORM):.4f}-"
                   f"{(1 + beta * 0.5411) / (1 + beta * LAMBDA_NORM):.4f}, P(red ends) {(1 + beta * 0.7402) / (1 + beta * LAMBDA_NORM):.4f}-"
                   f"{(1 + beta * 0.9069) / (1 + beta * LAMBDA_NORM):.4f}")
    with open(os.path.join(outdir, "turnbull_summary.txt"), "w") as fh:
        fh.write("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main(sys.argv[1])
