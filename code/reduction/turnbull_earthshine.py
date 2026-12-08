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

evaluated per DL frame, fiber image, order and row, with SKY and BL linearly
interpolated to the DL mid-time (es_common.interp_time; nearest frame outside
their range, as for DL - SKY in make_products.py), FAR the single far-sky
frame taken before DL1, and P = R_BM / R_DM. f = 1 gives (DL - SKY)/BL, the
ratio of the preliminary releases (FAR then cancels).

Departures from Turnbull et al., forced by the data:

1. f. Turnbull et al. fit f together with a model of the Earth's spectrum
   (f = 1.10 +- 0.02). No such model is fitted here. f is set instead from
   the earthshine fraction f_E of DL - SKY measured with the solar-line
   velocities: in their model the residual scattered light in DL - SKY,
   (1 - f_E)(DL - SKY), is (f - 1)(SKY - FAR), so

       f - 1 = (1 - f_E) B(DL - SKY) / B(SKY - FAR),

   with B(x) the sum over orders of the mean of x over rows 2000-6000
   outside the telluric windows (order_bands). The mean, not the median:
   at the low per-row S/N of the frame-mean DL - SKY, noise pulls the
   median of a spectrum with absorption lines below its noise-free value
   by a few percent (diag_band_median_bias.py measures this by adding the
   DL - SKY noise to the high-S/N SKY - FAR; diag_turnbull_sim.py
   reproduces it), which would bias f - 1 low by the same factor and leave
   scattered moonlight in E, as it did in an earlier version of this
   script. The mean is linear in the data and so unbiased. f is a property of the pointing, and the
   four fiber images sample four positions (the on-axis target fibers F2,
   F3 of the two telescopes and the sky fibers F1, F4 6 arcsec off axis), so
   f is set per fiber image: f_E per fiber image is the stacked template-fit
   velocity of DL - SKY minus that of SKY, both against BL(t), divided by
   the model v_DL - v_BL (chi^2 curves of measure_velocities.py summed over
   orders and over all frames of a class, vertex and error as in
   velocity_global.py), and B uses the frame means of DL - SKY and SKY - FAR
   in that fiber image. As Turnbull et al. fit one f to the mean of their
   spectra, each f applies to all frames; that a single f holds for all
   frames is tested with f computed per DL frame from the per-frame f_E
   (weighted mean and chi^2 per fiber image). The sky fibers F1 and F4 show
   little or no earthshine (f_E near zero), so the earthshine spectrum is
   the sum over the target fibers F2 and F3 (FIBERS_ES). ES is also given
   for f = 1.10 (their value) and f = 1.
2. The scattered-light term. Turnbull et al. fit their Sky_near - Sky_far
   (R ~ 300) with lambda^-4 + a lambda^-1.3 + b (a = 2.99, b = 0.38). The
   same form is fitted here to B_i(SKY - FAR) / B_i(BL) per order i, both
   arms together, as their test that the term is scattered moonlight
   (Rayleigh + aerosol + constant), but the measured SKY - FAR is what is
   subtracted: SKY - FAR is much brighter than the earthshine and carries
   the full solar line pattern, so a smooth function of wavelength leaves
   line residuals larger than the earthshine, and even a model of SKY built
   on BL differs from SKY line by line at R = 250,000 (telluric and solar
   line depths; diag_sky_telluric.py). ES with the smooth model,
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

Frames are combined as in Turnbull et al., as the straight mean of the five
per-frame spectra. Fibers F2 and F3 are summed on the wavelengths of fiber
group 0 (numerator and BL separately, NaN where either lacks data). The
adopted error of the mean (err_true, true_errors) counts each SKY visit and
the FAR frame once: they serve all five DL frames through the time
interpolation, so their noise does not average down (SKY is about two
thirds of the variance). It propagates the photon and read noise of every
frame and the linear interpolation of the fiber images exactly, per row and
for blocks of rows, so that S/N per resolution element and per 1 A includes
the correlation that the interpolation gives neighboring rows. Two older
errors are kept for comparison: err_rms (rms over the frames / sqrt(5),
which cannot see the shared noise and contains the change of the ES level
between frames) and err_prop (each frame's interpolated SKY and the FAR
counted as independent, low by about 1.3; diag_error_budget.py).

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 turnbull_earthshine.py OUTDIR

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder holding work/ and reduced_local/ (environment variable
    ES_ROOT, read by es_common.py); work/velocity_fits.npz and
    reduced_local/velocity_per_order.csv give the template-fit curves and
    their reduced chi^2.
OUTDIR : str
    Output folder (created if missing).

Returns
-------
None
    Writes OUTDIR/turnbull_f.csv (f_E and f per fiber image, all frames and
    per DL frame, with the constancy test), OUTDIR/turnbull_scatter_fit.csv
    (smooth fits of the scattered light), OUTDIR/turnbull_level.csv (per arm
    and order: E/BL levels as BL-weighted means over rows 2000-6000 outside
    the telluric windows, implied f_E, phase factor, errors and S/N; the
    adopted S/N is sn_res_true per resolution element and sn_aa_true per
    1 A),
    OUTDIR/turnbull_es_<arm>.npz (the spectra; keys in main()) and
    OUTDIR/turnbull_summary.txt, and prints the summary.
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
FIBERS_ES = ["F2", "F3"]              # fiber images summed in the earthshine spectrum (on-axis target fibers)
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

    The band value of one order and group is the mean over rows 2000-6000
    outside the telluric windows (the mean is linear in the data, so noise
    does not bias it; the median of a noisy spectrum with absorption lines
    is biased low, see the module docstring); an order and group enters
    only where both spectra have at least 500 finite rows there, and the
    same rows are used for x and y, so that x and y are summed over the
    same orders, groups and rows.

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
        Sums over the groups of the means; NaN for an order with no valid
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
                sx += np.mean(xs[ok]); sy += np.mean(ys[ok]); n += 1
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


def onto(a, wave, i, groups=(0, 1, 2, 3)):
    """Return one order summed over a set of fiber groups on the wavelengths of group 0.

    Parameters
    ----------
    a : ndarray, shape (o, 4, n)
        Spectrum or variance of o orders and n rows.
    wave : ndarray, shape (o, 4, n)
        Wavelengths (A).
    i : int
        Order index.
    groups : sequence of int, default (0, 1, 2, 3)
        Fiber groups to sum (all four as in share_full_spectrum.py, or the
        groups of FIBERS_ES, es_groups()).

    Returns
    -------
    ndarray, shape (n,)
        Sum after linear interpolation onto group 0's wavelengths; NaN where
        any of the groups lacks data, so that the mix of fibers is the same at
        every row.
    """
    w0 = wave[i, 0]
    out = []
    for g in groups:
        wg = wave[i, g]
        o = np.argsort(wg)
        out.append(np.interp(w0, wg[o], a[i, g][o], left=np.nan, right=np.nan))
    return np.sum(out, axis=0)


def es_groups(arm):
    """Return the fiber groups of FIBERS_ES in one arm.

    Parameters
    ----------
    arm : str
        "r" or "b".

    Returns
    -------
    list of int
        Group indices (es_common.FIBER_INDEX).
    """
    return [E.FIBER_INDEX[arm][int(f[1]) - 1] for f in FIBERS_ES]


def sky_weights(frames, sky_mjd):
    """Return each DL frame's SKY time-interpolation weights (es_common.interp_time).

    Parameters
    ----------
    frames : list of dict
        load_frames() output (``mjd`` per DL frame).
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


def interp_geometry(wave, i, g):
    """Return how onto() interpolates fiber group g of order i onto the wavelengths of group 0.

    Parameters
    ----------
    wave : ndarray, shape (o, 4, n)
        Wavelengths (A) of o orders and n rows.
    i, g : int
        Order index and fiber group.

    Returns
    -------
    order : ndarray of int, shape (n,)
        Sorting index of group g's rows by wavelength (onto() interpolates
        a[i, g][order]).
    idx : ndarray of int, shape (n,)
        For each row of group 0, its lower neighbor among the sorted rows of
        group g.
    p : ndarray, shape (n,)
        Weight of the upper neighbor (1 - p for the lower one); NaN where the
        row of group 0 lies outside group g's wavelengths, where onto() gives
        NaN.
    """
    w0 = wave[i, 0]
    order = np.argsort(wave[i, g])
    ws = wave[i, g][order]
    idx = np.clip(np.searchsorted(ws, w0, side="right") - 1, 0, ws.size - 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.clip((w0 - ws[idx]) / (ws[idx + 1] - ws[idx]), 0.0, 1.0)
    return order, idx, np.where((w0 < ws[0]) | (w0 > ws[-1]), np.nan, p)


def true_errors(frames, sky_v, far_var, ag, fvec, wave, gs, wk, es_frames, block_sizes):
    """Return the variance of the mean ES of the summed fiber groups with each frame counted once, per row and per block of rows.

    The mean over the K DL frames of ES_k = onto(E_k) / B_k, with B_k the
    summed BL of DL frame k (onto), is a linear combination of the input
    frames: DL frame k enters with 1/(K B_k), SKY visit j with
    c_S sum_k w_kj / (K B_k) and FAR with c_F sum_k 1 / (K B_k), where w_kj
    are the SKY interpolation weights (sky_weights) and
    (c_S, c_F) = (-f, f - 1) for the variants with f, (0, -1) for the smooth
    variant. Each fiber group enters through the linear interpolation of
    onto(), whose weights are propagated exactly: per row as sum w^2 var, and
    for a block of rows through the summed weight of each input row in the
    block, which includes the correlation that interpolation gives
    neighboring rows. Within a block, B_k is taken as its block mean. The BL
    term (BL noise in the ratio) is added as in the pipeline, with frames
    and rows independent; it is below 1e-4 of the variance.

    Parameters
    ----------
    frames : list of dict
        load_frames() output, K DL frames.
    sky_v : list of dict
        SKY visits (es_common.visits), J of them, in time order.
    far_var : ndarray, shape (o, 4, n)
        FAR variance, (ADU/s)^2.
    ag : ndarray of bool, shape (o, 4, n)
        Airglow rows (NaN in E).
    fvec : ndarray, shape (4,), or None
        f per fiber group; None for the smooth variant.
    wave : ndarray, shape (o, 4, n)
        Wavelengths, A.
    gs : list of int
        Fiber groups summed.
    wk : list of dict
        sky_weights() output.
    es_frames : ndarray, shape (K, o, n)
        ES of each DL frame (for the BL term).
    block_sizes : dict
        Name -> sequence of block sizes in rows, one per order (0 skips the
        order).

    Returns
    -------
    var_row : ndarray, shape (o, n)
        Variance of the mean ES per row (exact).
    var_bin : ndarray, shape (o, n)
        The same with the interpolation weights applied linearly to the
        variances (sum w var), as onto() of a variance does: the per-row
        variance to use when many rows (20 or more) are averaged as if
        independent, because the interpolation lowers the per-row variance
        and correlates neighboring rows by amounts that cancel in such sums
        (checked by Monte Carlo, diag_error_budget.py).
    var_block : dict
        Name -> list (one entry per order) of the variances of the mean ES of
        consecutive blocks of rows starting at row 0 (an incomplete last
        block is dropped); an empty array where the block size is 0.
    """
    K, J, nord, n = len(frames), len(sky_v), wave.shape[0], wave.shape[-1]
    W = np.array([[wk[k].get(j, 0.0) for j in range(J)] for k in range(K)])     # shape (K, J)
    var_row = np.full((nord, n), np.nan)
    var_bin = np.full((nord, n), np.nan)
    var_block = {name: [] for name in block_sizes}
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(nord):
            B = np.array([onto(fr["bl"], wave, i, gs) for fr in frames])          # shape (K, n)
            BV = np.array([onto(fr["bl_var"], wave, i, gs) for fr in frames])
            v_bl = np.sum(es_frames[:, i] ** 2 * BV / B ** 2, axis=0) / K ** 2
            inv = 1.0 / (K * B)
            vr = v_bl.copy()
            vl = v_bl.copy()
            acc = {name: 0.0 for name in block_sizes}
            for g in gs:
                c_s, c_f = (-fvec[g], fvec[g] - 1.0) if fvec is not None else (0.0, -1.0)
                o, idx, p = interp_geometry(wave, i, g)
                bad = ag[i, g][o]
                dv = np.where(bad, np.nan, np.array([fr["dl_var"][i, g][o] for fr in frames], float))   # shape (K, n), sorted rows of g
                sv = np.where(bad, np.nan, np.array([s["var"][i, g][o] for s in sky_v], float))         # shape (J, n)
                fv = np.where(bad, np.nan, np.asarray(far_var[i, g][o], float))
                ws_, wf_ = c_s * (W.T @ inv), c_f * inv.sum(axis=0)                 # SKY and FAR weights per output row
                for nbr, w in ((idx, 1.0 - p), (idx + 1, p)):
                    term = np.sum(dv[:, nbr] * inv ** 2, axis=0) + np.sum(sv[:, nbr] * ws_ ** 2, axis=0) + fv[nbr] * wf_ ** 2
                    vr = vr + w ** 2 * term
                    vl = vl + w * term
                for name, sizes in block_sizes.items():
                    b = int(sizes[i])
                    if b <= 0:
                        continue
                    nb = n // b
                    rr = np.arange(nb * b)
                    invb = 1.0 / (K * B[:, :nb * b].reshape(K, nb, b).mean(axis=2))  # shape (K, nb)
                    wsb, wfb = c_s * (W.T @ invb), c_f * invb.sum(axis=0)
                    key = np.concatenate([rr // b, rr // b]).astype(np.int64) * n + np.concatenate([idx[rr], idx[rr] + 1])
                    uk, ik = np.unique(key, return_inverse=True)
                    a = np.bincount(ik, weights=np.concatenate([1.0 - p[rr], p[rr]]))   # summed weight of each input row in a block
                    kb, ki = uk // n, uk % n
                    term = (np.sum(dv[:, ki] * invb[:, kb] ** 2, axis=0) + np.sum(sv[:, ki] * wsb[:, kb] ** 2, axis=0)
                            + fv[ki] * wfb[kb] ** 2)
                    acc[name] = acc[name] + np.bincount(kb, weights=a ** 2 * term, minlength=nb) / b ** 2
            var_row[i] = vr
            var_bin[i] = vl
            for name, sizes in block_sizes.items():
                b = int(sizes[i])
                if b <= 0:
                    var_block[name].append(np.array([]))
                    continue
                nb = n // b
                var_block[name].append(acc[name] + v_bl[:nb * b].reshape(nb, b).sum(axis=1) / b ** 2)
    return var_row, var_bin, var_block


def fiber_fe(arm):
    """Return the earthshine fraction of DL - SKY per fiber image from the stacked template-fit curves.

    For fiber group g, the chi^2 curves of measure_velocities.py
    (work/velocity_fits.npz, summed over orders) are summed over the frames
    of a class; the vertex gives v(SKY | BL) and v(DL - SKY | BL), with
    errors from chi^2 + 1 scaled by the square root of the median reduced
    chi^2 of the order fits of that class and fiber
    (reduced_local/velocity_per_order.csv), and
    f_E = [v(DL - SKY | BL) - v(SKY | BL)] / <v_DL - v_BL>_model. Per DL
    frame, the frame's own DL - SKY curve and the all-frame SKY velocity are
    used.

    Parameters
    ----------
    arm : str
        "r" or "b".

    Returns
    -------
    dict
        For each group g (0-3): ``fe``, ``fe_err``, ``v_dlsky``, ``v_sky``
        (m/s) of all frames, ``model`` (mean model, m/s), and ``frames``:
        dict frame name -> (f_E, error).
    """
    from velocity_global import vertex
    A = E.ARMS[arm]
    z = np.load(f"{E.ROOT}/work/velocity_fits.npz")
    vg = z["vgrid"]
    chi = {}
    for r in csv.DictReader(open(f"{E.ROOT}/reduced_local/velocity_per_order.csv")):
        if r["arm"] == A:
            try:
                chi.setdefault((r["kind"], int(r["group"])), []).append(float(r["chi2r"]))
            except ValueError:
                pass
    sel_s = np.flatnonzero((z["curve_arm"] == A) & (z["curve_kind"] == "SKY vs BL(t)"))
    sel_d = np.flatnonzero((z["curve_arm"] == A) & (z["curve_kind"] == "DL-SKY vs BL(t)"))
    model = float(np.nanmean(z["curve_expected"][sel_d]))
    out = {}
    for g in range(4):
        sc_s = np.sqrt(max(np.median(chi[("SKY vs BL(t)", g)]), 1.0))
        sc_d = np.sqrt(max(np.median(chi[("DL-SKY vs BL(t)", g)]), 1.0))
        vs, es = vertex(vg, z["curves"][sel_s][:, g, :].sum(0)); es *= sc_s
        vd, ed = vertex(vg, z["curves"][sel_d][:, g, :].sum(0)); ed *= sc_d
        fr = {}
        for j in sel_d:
            v1, e1 = vertex(vg, z["curves"][j][g]); e1 *= sc_d
            m1 = float(z["curve_expected"][j])
            fr[str(z["curve_data"][j])] = ((v1 - vs) / m1, float(np.hypot(e1, es)) / m1)
        out[g] = dict(fe=(vd - vs) / model, fe_err=float(np.hypot(ed, es)) / model, v_dlsky=vd, v_sky=vs, model=model, frames=fr)
    return out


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
    """Compute f per fiber image, the Turnbull earthshine spectra and the tables; see the module docstring.

    The npz file of each arm holds (float32 except ``wave``): ``wave``
    (shape (15, n); group-0 wavelengths, A, float64), ``m`` (echelle
    orders), ``frames`` (DL frame names), ``f_fiber`` (shape (4,); adopted f
    per fiber group), ``groups`` (the fiber groups summed, FIBERS_ES); for
    each variant V in adopted, f110, f100 and smooth: ``es_V`` (shape
    (15, n); mean over the frames of ES/BL, not phase-corrected),
    ``err_true_V`` (adopted per-row error of the mean, true_errors: the noise
    of each pixel; rows are correlated with their neighbors by the fiber
    interpolation), ``err_bin_V`` (the same error for averages over 20 or
    more rows taken as independent; use it, not err_true_V, to weight or bin
    the spectrum), ``err_rms_V`` (rms over the frames / sqrt(5)),
    ``err_prop_V`` (propagated error with the frames independent) and
    ``es_frames_V`` (shape (5, 15, n)); ``phase`` (shape
    (15, n); P), ``bl_sum`` (shape (15, n); mean BL over the DL times summed
    over the fibers, ADU/s), ``sky_ratio`` (shape (15, n); mean
    (SKY - FAR)/BL of the summed fibers) and ``rows_per_aa`` (shape (15,);
    rows per 1 A bin). n = 8100 rows.

    Parameters
    ----------
    outdir : str
        Output folder.
    """
    os.makedirs(outdir, exist_ok=True)
    rows = E.frame_log()
    data, ftab, summary = {}, [], []

    # pass 1: per fiber image, f_E from the velocities, band ratios, f and its constancy over the frames
    for arm in ("r", "b"):
        wc = E.wavecal(arm)
        wave = wc["wave"]
        tm = telluric_mask(wave, arm)
        gs = es_groups(arm)
        frames, far = load_frames(rows, arm)
        ag = airglow_rows(far["flux"], far["var"])
        lam_um = np.array([np.nanmedian(wave[i, gs[0], ROWS_C]) for i in range(wave.shape[0])]) / 1e4
        fe = fiber_fe(arm)
        d1s = [np.where(ag, np.nan, fr["dl"] - fr["sky"]) for fr in frames]
        sscs = [np.where(ag, np.nan, fr["sky"] - far["flux"]) for fr in frames]
        mean_d1, mean_ssc = np.mean(d1s, axis=0), np.mean(sscs, axis=0)
        fib = {}
        for g in range(4):
            bd, bs = order_bands(mean_d1, mean_ssc, [g], tm)
            Rbar = np.nansum(bd) / np.nansum(bs)
            F = fe[g]
            per = []
            for fr, d1, ssc in zip(frames, d1s, sscs):
                bd1, bs1 = order_bands(d1, ssc, [g], tm)
                R = np.nansum(bd1) / np.nansum(bs1)
                fet, fete = F["frames"][fr["name"]]
                per.append(dict(name=fr["name"], mid_ut=fr["mid_ut"], R=R, fe=fet, fe_err=fete, f=1.0 + (1.0 - fet) * R, f_err=R * fete,
                                sky_extrap=fr["sky_extrap"]))
            fib[g] = dict(Rbar=Rbar, fe=F["fe"], fe_err=F["fe_err"], v_dlsky=F["v_dlsky"], v_sky=F["v_sky"], model=F["model"],
                          f=1.0 + (1.0 - F["fe"]) * Rbar, f_err=Rbar * F["fe_err"], per=per,
                          const=wmean([x["f"] for x in per], [x["f_err"] for x in per]), B_dlsky=float(np.nansum(bd)),
                          B_skyfar=float(np.nansum(bs)))
        scat = []
        for fr, ssc in zip(frames, sscs):
            bs2, bb = order_bands(ssc, fr["bl"], gs, tm)
            scat.append(bs2 / bb)
        # count-weighted earthshine fraction of the summed fibers: 1 - sum_g (f_g - 1) B_g(SKY - FAR) / sum_g B_g(DL - SKY)
        den = sum(fib[g]["B_dlsky"] for g in gs)
        fe_sum = 1.0 - sum((fib[g]["f"] - 1.0) * fib[g]["B_skyfar"] for g in gs) / den
        fe_sum_err = float(np.sqrt(sum((fib[g]["f_err"] * fib[g]["B_skyfar"]) ** 2 for g in gs))) / den
        valid = np.isfinite(far["flux"]); valid[:, :, :EDGE] = False; valid[:, :, -EDGE:] = False
        data[arm] = dict(wave=wave, m=wc["m"], lam_um=lam_um, fib=fib, scat=scat, far_name=far["name"], ag=ag,
                         ag_frac=float(ag[valid].mean()), fe_sum=fe_sum, fe_sum_err=fe_sum_err, gs=gs, mjd=[fr["mjd"] for fr in frames])

    # f table
    for arm in ("r", "b"):
        D = data[arm]
        for k in range(4):
            g = E.FIBER_INDEX[arm][k]
            x = D["fib"][g]
            used = g in D["gs"]
            ftab.append(dict(arm=E.ARMS[arm], fiber=f"F{k + 1}", what="all frames", dl_frame="",
                             v_dlsky_ms=f"{x['v_dlsky']:.1f}", v_sky_ms=f"{x['v_sky']:.1f}", f_E=f"{x['fe']:.3f}", f_E_err=f"{x['fe_err']:.3f}",
                             band_ratio_dlsky_over_skyfar=f"{x['Rbar']:.5f}", f=f"{x['f']:.4f}", f_err=f"{x['f_err']:.4f}",
                             note="in the earthshine spectrum" if used else "not in the earthshine spectrum"))
            for p in x["per"]:
                ftab.append(dict(arm=E.ARMS[arm], fiber=f"F{k + 1}", what="per DL frame (constancy test)", dl_frame=p["name"],
                                 v_dlsky_ms="", v_sky_ms="", f_E=f"{p['fe']:.3f}", f_E_err=f"{p['fe_err']:.3f}",
                                 band_ratio_dlsky_over_skyfar=f"{p['R']:.5f}", f=f"{p['f']:.4f}", f_err=f"{p['f_err']:.4f}",
                                 note=f"sky extrapolated: {p['sky_extrap']}"))
            m_, e_, c2, dof, pp = x["const"]
            ftab.append(dict(arm=E.ARMS[arm], fiber=f"F{k + 1}", what="weighted mean of the per-frame f", dl_frame="", v_dlsky_ms="",
                             v_sky_ms="", f_E="", f_E_err="", band_ratio_dlsky_over_skyfar="", f=f"{m_:.4f}", f_err=f"{e_:.4f}",
                             note=f"chi2 {c2:.2f} / {dof} dof, p = {pp:.3g}"))
        g2, g3 = D["gs"]
        m_, e_, c2, dof, pp = wmean([D["fib"][g2]["f"], D["fib"][g3]["f"]], [D["fib"][g2]["f_err"], D["fib"][g3]["f_err"]])
        ftab.append(dict(arm=E.ARMS[arm], fiber="+".join(FIBERS_ES), what="F2 and F3 combined (comparison)", dl_frame="", v_dlsky_ms="",
                         v_sky_ms="", f_E="", f_E_err="", band_ratio_dlsky_over_skyfar="", f=f"{m_:.4f}", f_err=f"{e_:.4f}",
                         note=f"chi2 {c2:.2f} / {dof} dof, p = {pp:.3g}"))
        ftab.append(dict(arm=E.ARMS[arm], fiber="+".join(FIBERS_ES), what="count-weighted earthshine fraction of the summed spectrum",
                         dl_frame="", v_dlsky_ms="", v_sky_ms="", f_E=f"{D['fe_sum']:.3f}", f_E_err=f"{D['fe_sum_err']:.3f}",
                         band_ratio_dlsky_over_skyfar="", f="", f_err="", note="1 - sum (f_g - 1) B_g(SKY - FAR) / sum B_g(DL - SKY)"))
    with open(os.path.join(outdir, "turnbull_f.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ftab[0])); w.writeheader(); w.writerows(ftab)

    # scattered-light fits, per DL frame, both arms together
    sfit, stab = [], []
    for k in range(5):
        lam = np.concatenate([data["r"]["lam_um"], data["b"]["lam_um"]])
        y = np.concatenate([data["r"]["scat"][k], data["b"]["scat"][k]])
        free, fixed = fit_scatter(lam, y), fit_scatter(lam, y, TURNBULL_AB)
        sfit.append(free)
        stab.append(dict(dl_time_index=k + 1, c=f"{free['c']:.5g}", a=f"{free['a']:.3f}", b=f"{free['b']:.3f}",
                         rms_frac=f"{free['rms_frac']:.4f}", c_turnbull_ab=f"{fixed['c']:.5g}", rms_frac_turnbull_ab=f"{fixed['rms_frac']:.4f}",
                         scat_over_bl_red=f"{np.nanmedian(data['r']['scat'][k]):.5f}",
                         scat_over_bl_blue=f"{np.nanmedian(data['b']['scat'][k]):.5f}"))
    with open(os.path.join(outdir, "turnbull_scatter_fit.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stab[0])); w.writeheader(); w.writerows(stab)

    # phase angle at the mean DL time
    mj = data["r"]["mjd"]
    alpha, frac = phase_angle(float(np.mean(mj)))
    a0, _ = phase_angle(min(mj)); a1, _ = phase_angle(max(mj))
    beta = BETA_120 * alpha / ALPHA_REF

    # pass 2: spectra of the summed fibers
    level = []
    for arm in ("r", "b"):
        D = data[arm]
        wave, nord, gs, ag = D["wave"], D["wave"].shape[0], D["gs"], D["ag"]
        frames, far = load_frames(rows, arm)
        fvec = np.array([D["fib"][g]["f"] for g in range(4)])
        fsets = dict(adopted=fvec, f110=np.full(4, F_TURNBULL), f100=np.ones(4))
        es = {v: np.full((len(frames), nord, E.NROW), np.nan) for v in VARIANTS}
        ev = {v: np.full((len(frames), nord, E.NROW), np.nan) for v in VARIANTS}
        blsum = np.full((len(frames), nord, E.NROW), np.nan)
        skr = np.full((len(frames), nord, E.NROW), np.nan)
        w0 = wave[:, 0, :]
        lam_row = w0 / 1e4
        for k, fr in enumerate(frames):
            d1 = np.where(ag, np.nan, fr["dl"] - fr["sky"])
            ssc = np.where(ag, np.nan, fr["sky"] - far["flux"])
            nums = {v: d1 - (fv[None, :, None] - 1.0) * ssc for v, fv in fsets.items()}
            nvars = {v: fr["dl_var"] + fv[None, :, None] ** 2 * fr["sky_var"] + (fv[None, :, None] - 1.0) ** 2 * far["var"]
                     for v, fv in fsets.items()}
            dlfar = np.where(ag, np.nan, fr["dl"] - far["flux"])
            fbl = fvec[None, :, None] * fr["bl"]
            sf = sfit[k]
            for i in range(nord):
                B = onto(fr["bl"], wave, i, gs)
                BV = onto(fr["bl_var"], wave, i, gs)
                blsum[k, i] = B
                with np.errstate(invalid="ignore", divide="ignore"):
                    skr[k, i] = onto(ssc, wave, i, gs) / B
                    for v in fsets:
                        num = onto(nums[v], wave, i, gs)
                        es[v][k, i] = num / B
                        ev[v][k, i] = onto(nvars[v], wave, i, gs) / B ** 2 + (num / B) ** 2 * BV / B ** 2
                    S = sf["c"] * (lam_row[i] ** -4 + sf["a"] * lam_row[i] ** -1.3 + sf["b"])
                    num = onto(dlfar, wave, i, gs) - S * onto(fbl, wave, i, gs)
                    es["smooth"][k, i] = num / B
                    ev["smooth"][k, i] = onto(fr["dl_var"] + far["var"], wave, i, gs) / B ** 2 + (num / B) ** 2 * BV / B ** 2
        # adopted error: each SKY visit and FAR counted once, interpolation propagated exactly (per row, 2-row and 1 A blocks)
        sky_v = E.visits(rows, arm, "SKY")
        wk = sky_weights(frames, [x["mjd"] for x in sky_v])
        disp = np.abs(np.gradient(w0, axis=1))
        rows_aa = np.array([int(round(1.0 / np.nanmedian(disp[i, ROWS_C]))) for i in range(nord)])
        blocks = {"res": np.full(nord, 2), "aa": rows_aa}
        vt, vl, vb = {}, {}, {}
        for v in VARIANTS:
            vt[v], vl[v], vb[v] = true_errors(frames, sky_v, far["var"], ag, None if v == "smooth" else fsets[v], wave, gs, wk, es[v], blocks)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN rows at the order ends
            out = dict(wave=w0, m=D["m"], frames=np.array([fr["name"] for fr in frames]), f_fiber=fvec, groups=np.array(gs),
                       phase=(1.0 + beta * lam_row) / (1.0 + beta * LAMBDA_NORM), bl_sum=np.nanmean(blsum, axis=0),
                       sky_ratio=np.nanmean(skr, axis=0), rows_per_aa=rows_aa)
            for v in VARIANTS:
                out[f"es_{v}"] = np.nanmean(es[v], axis=0)
                out[f"err_true_{v}"] = np.sqrt(vt[v])
                out[f"err_bin_{v}"] = np.sqrt(vl[v])
                out[f"err_rms_{v}"] = np.nanstd(es[v], axis=0, ddof=1) / np.sqrt(es[v].shape[0])
                out[f"err_prop_{v}"] = np.sqrt(np.nansum(ev[v], axis=0)) / es[v].shape[0]
                out[f"es_frames_{v}"] = es[v]
        # float32 for everything but the wavelengths (keeps each file below ~20 MB; ES/BL needs ~5 significant digits)
        np.savez_compressed(os.path.join(outdir, f"turnbull_es_{arm}.npz"),
                            **{k: (v.astype(np.float32) if k != "wave" and getattr(v, "dtype", None) == np.float64 else v) for k, v in out.items()})

        # per-order table (order centers, outside telluric windows): levels as BL-weighted means over the rows
        # (linear in the noisy ES, so unbiased; the weights keep the rows of deep solar lines, where BL is low and
        # ES noisy, from dominating); errors and the sky ratio as medians
        for i in range(nord):
            sl = ROWS_C
            ok = np.isfinite(out["es_f100"][i, sl]) & np.isfinite(out["bl_sum"][i, sl])
            for v in VARIANTS:
                ok &= np.isfinite(out[f"es_{v}"][i, sl])
            for a, b in E.TELLURIC[arm]:
                ok &= ~((w0[i, sl] >= a) & (w0[i, sl] <= b))
            if ok.sum() < 500:
                continue
            wbl = out["bl_sum"][i, sl][ok]
            med = {v: float(np.sum(wbl * out[f"es_{v}"][i, sl][ok]) / np.sum(wbl)) for v in VARIANTS}
            rms = float(np.median(out["err_rms_adopted"][i, sl][ok]))
            prop = float(np.median(out["err_prop_adopted"][i, sl][ok]))
            true = float(np.median(out["err_true_adopted"][i, sl][ok]))
            # block errors (adopted variant) over blocks whose rows all pass the band selection
            okf = np.zeros(E.NROW, bool)
            okf[sl] = ok
            sig = {}
            for name, sizes in blocks.items():
                b = int(sizes[i])
                nb = E.NROW // b
                vbk = vb["adopted"][name][i]
                good = okf[:nb * b].reshape(nb, b).all(axis=1) & np.isfinite(vbk)
                sig[name] = float(np.sqrt(np.median(vbk[good])))
            sk = float(np.median(out["sky_ratio"][i, sl][ok]))
            fbar = float(np.mean([D["fib"][g]["f"] for g in gs]))
            level.append(dict(arm=E.ARMS[arm], order_m=int(D["m"][i]), lambda_A=f"{np.median(w0[i, sl][ok]):.1f}",
                              es_bl_f100=f"{med['f100']:.4e}", es_bl_adopted=f"{med['adopted']:.4e}", es_bl_f110=f"{med['f110']:.4e}",
                              es_bl_smooth=f"{med['smooth']:.4e}", implied_f_E=f"{med['adopted'] / med['f100']:.3f}",
                              phase_P=f"{np.median(out['phase'][i, sl][ok]):.4f}", d_es_bl_per_unit_f=f"{-sk:.5f}",
                              rel_change_per_0p01_f=f"{-0.01 * sk / med['adopted']:.3f}", mean_f_used=f"{fbar:.4f}",
                              err_true_per_row=f"{true:.4e}", err_rms_per_row=f"{rms:.4e}", err_prop_per_row=f"{prop:.4e}",
                              rms_over_prop=f"{rms / prop:.3f}", true_over_prop_per_row=f"{true / prop:.3f}",
                              sn_res_true=f"{med['adopted'] / sig['res'] * np.sqrt(RES_ROWS / 2.0):.2f}",
                              sn_aa_true=f"{med['adopted'] / sig['aa']:.2f}", rows_per_aa=int(rows_aa[i]),
                              sn_res_measured=f"{med['adopted'] / rms * np.sqrt(RES_ROWS):.2f}",
                              sn_res_model=f"{med['adopted'] / prop * np.sqrt(RES_ROWS):.2f}"))
    with open(os.path.join(outdir, "turnbull_level.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(level[0])); w.writeheader(); w.writerows(level)

    # summary
    L = lambda arm, key: np.array([float(r[key]) for r in level if r["arm"] == E.ARMS[arm]])   # noqa: E731
    summary.append(f"Turnbull et al. (2006) earthshine, LD-2026B-002 v0.5 ({E.ROOT}); f per fiber image; band sums B by mean; spectrum = "
                   f"{' + '.join(FIBERS_ES)}")
    summary.append(f"FAR frames: red {data['r']['far_name']}, blue {data['b']['far_name']}; rows removed for FAR emission lines "
                   f"(airglow_rows): red {100 * data['r']['ag_frac']:.2f}%, blue {100 * data['b']['ag_frac']:.2f}% of rows per fiber")
    for arm in ("r", "b"):
        D = data[arm]
        for k in range(4):
            g = E.FIBER_INDEX[arm][k]
            x = D["fib"][g]
            m_, e_, c2, dof, pp = x["const"]
            summary.append(f"{E.ARMS[arm]} F{k + 1}{' (used)' if g in D['gs'] else ''}: v(DL-SKY) {x['v_dlsky']:+.1f}, v(SKY) {x['v_sky']:+.1f} m/s "
                           f"-> f_E {x['fe']:.3f} +- {x['fe_err']:.3f}; B ratio {x['Rbar']:.5f} -> f = {x['f']:.4f} +- {x['f_err']:.4f}; "
                           f"per-frame f chi2 {c2:.2f}/{dof} (p = {pp:.3g})")
        g2, g3 = D["gs"]
        m_, e_, c2, dof, pp = wmean([D["fib"][g2]["f"], D["fib"][g3]["f"]], [D["fib"][g2]["f_err"], D["fib"][g3]["f_err"]])
        summary.append(f"{E.ARMS[arm]}: F2 vs F3 f differ by chi2 {c2:.2f}/{dof} (p = {pp:.3g}); count-weighted earthshine fraction of "
                       f"F2+F3 {D['fe_sum']:.3f} +- {D['fe_sum_err']:.3f}")
    for arm in ("r", "b"):
        e1, ea, e11 = L(arm, "es_bl_f100"), L(arm, "es_bl_adopted"), L(arm, "es_bl_f110")
        summary.append(f"{E.ARMS[arm]}: E/BL (BL-weighted mean per order, median over orders) f=1 {np.median(e1):.3e}, adopted {np.median(ea):.3e}, "
                       f"f=1.10 {np.median(e11):.3e}; "
                       f"implied f_E {np.median(ea / e1):.3f}; ES/BL change per 0.01 in f {np.median(L(arm, 'rel_change_per_0p01_f')):.2f} "
                       f"(relative); S/N of the mean ({'+'.join(FIBERS_ES)}, 5 frames; SKY and FAR counted once): "
                       f"{np.median(L(arm, 'sn_res_true')):.2f} per res. element, {np.median(L(arm, 'sn_aa_true')):.1f} per 1 A; "
                       f"older estimates per res. element: rms over the frames {np.median(L(arm, 'sn_res_measured')):.2f}, "
                       f"frames independent {np.median(L(arm, 'sn_res_model')):.2f}; rms/prop {np.median(L(arm, 'rms_over_prop')):.2f}")
    a_, b_ = np.median([s["a"] for s in sfit]), np.median([s["b"] for s in sfit])
    summary.append(f"Scattered light (SKY - FAR)/BL, both arms ({'+'.join(FIBERS_ES)}): a = {a_:.2f}, b = {b_:.2f} (median of 5 DL times; "
                   f"Turnbull 2.99, 0.38); rms about the fit {np.median([s['rms_frac'] for s in sfit]):.3f} (free) vs "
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
