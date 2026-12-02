#!/usr/bin/env python3
"""Shared helpers for the LD-2026B-002 earthshine products (Nov 30 2026 UT, PEPSI D100, CD3 + CD6).

Loads the frame log, the extracted spectra, the ThAr wavelength solutions and
the blaze functions, and provides the time interpolation of the SKY and BL
spectra used for DL - SKY and for the BL templates.

Conventions used by every product:

- Spectra are pepsi_extract.py output: count rates in ADU/s per detector row,
  summed over the 7 slices of one fiber, not blaze-corrected, with variance in
  (ADU/s)^2. GAIN = 2.28 e-/ADU.
- Arrays are indexed (order, group, row) with the 15 complete orders only
  (extraction indices 1-15), ordered as extracted: red echelle orders m = 82
  ... 68 (wavelength increasing), blue m = 114 ... 128 (wavelength
  decreasing). n = 8100 rows.
- Fiber groups are the four 7-slice groups along the slit, numbered as
  extracted in each arm. The blue arm is mirrored: red group k and blue group
  3 - k are the same fiber (their BL and ThAr flux ratios agree). FIBER_LABEL
  gives the arm-independent names F1-F4 (F1 = red group 0 = blue group 3).
  Which of F1-F4 are the SX/DX object and sky fibers is not known yet.
- Wavelengths are vacuum Angstrom in the LBT (observatory) frame; no
  barycentric or other velocity correction is applied. F2 keeps its ThAr
  solution; F1, F3 and F4 are registered to F2 with the BL spectra when
  work/wavecal_register_<arm>.npz exists (wavecal(), wavecal_register.py).
"""
import csv
import os
import numpy as np

# Reduction folder (holds work/ and reduced_local/); override with $ES_ROOT.
ROOT = os.environ.get("ES_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXTRACT = f"{ROOT}/work/extract"
FRAME_LOG = f"{ROOT}/reduced_local/frame_log.csv"
ORDERS = np.arange(1, 16)
NROW = 8100
Y0 = 4050.0
GAIN = 2.28
C_KMS = 299792.458
ARMS = {"r": "Red", "b": "Blue"}
PREFIX = {"r": "pepsir", "b": "pepsib"}
FIBER_LABEL = {"r": ["F1", "F2", "F3", "F4"], "b": ["F4", "F3", "F2", "F1"]}
FIBER_INDEX = {"r": [0, 1, 2, 3], "b": [3, 2, 1, 0]}   # group of each arm that holds F1..F4
# Telluric windows (vacuum Angstrom, LBT frame), chosen by eye from
# work/qa/telluric_map_<arm>.png (BL visit 1 / BL visit 4 ratio, airmass 1.26 / 1.08):
# O2 A band and the 0.82 and 0.94 micron H2O bands. CD3 shows no telluric lines above ~0.5%.
TELLURIC = {"r": [(7590.0, 7712.0), (8125.0, 8350.0), (8930.0, 9070.0)], "b": []}


def frame_log():
    """Return the frame log rows.

    Returns
    -------
    list of dict
        One dict per frame with the frame_log.csv columns, plus ``name`` (file
        name without .fits.gz), ``arm_key`` ("r" or "b") and ``mjd`` (mid
        exposure, MJD UTC).
    """
    from astropy.time import Time
    rows = list(csv.DictReader(open(FRAME_LOG)))
    for r in rows:
        r["name"] = r["file"].replace(".fits.gz", "")
        r["arm_key"] = "r" if r["arm"] == "Red" else "b"
        r["mjd"] = Time(r["mid_ut"], scale="utc").mjd
    return rows


def load_spec(name):
    """Return the 15 complete orders of one extracted frame.

    Parameters
    ----------
    name : str
        Frame name, e.g. "pepsir.20261130.003".

    Returns
    -------
    flux, var : ndarray, shape (15, 4, n), float64
        Count rate (ADU/s) and variance ((ADU/s)^2); n = 8100 rows.
    """
    z = np.load(f"{EXTRACT}/{name}.npz")
    return z["spec"][ORDERS].astype(np.float64), z["spec_var"][ORDERS].astype(np.float64)


def wavecal(arm, register=None):
    """Return the wavelength solution of one arm on the 15 complete orders.

    The ThAr solutions (work/wavecal_<arm>.npz, wavecal_echelle.py) are put on
    the F2 scale with the fiber registration (work/wavecal_register_<arm>.npz,
    wavecal_register.py) when that file exists: ln(lambda) = ln(lambda_ThAr) -
    v(t)/c for every registered order and group, with v(t) the cubic offset of
    the group from F2 measured on the BL spectra.

    Parameters
    ----------
    arm : str
        "r" or "b".
    register : bool, str or None, default None
        Registration to apply. None applies work/wavecal_register_<arm>.npz
        if it exists, unless $ES_NO_REGISTER is set (to anything but "" or
        "0"); False applies none (ThAr solutions only); True applies that
        file, which must exist; a str is the path of the registration file to
        apply. A registration file measured against other ThAr coefficients
        than those in work/wavecal_<arm>.npz raises ValueError.

    Returns
    -------
    dict
        ``wave`` (shape (15, 4, n); vacuum Angstrom, LBT frame), ``m`` (echelle
        order numbers, shape (15,)), ``coef`` (shape (15, 4, 4); np.polyval
        coefficients of ln(lambda) in t = (row - 4050) / 4050, registered),
        ``coef_thar`` (the same for the ThAr solutions alone), ``rms_ms``,
        ``nlines`` and ``flag`` (shape (15, 4); ThAr fit; flag 0 = solved
        from its own ThAr lines, 1 = refined after transfer, 2 = transferred
        from the seed group with the fitted row lag), ``registered`` (bool,
        shape (15, 4); True where the registration shifted the solution) and
        ``register_file`` (path of the applied registration, "" if none).
    """
    z = np.load(f"{ROOT}/work/wavecal_{arm}.npz")
    coef_thar = z["coef"][ORDERS]
    coef = coef_thar.copy()
    reg = np.zeros(coef.shape[:2], bool)
    path = ""
    if register is None:
        default = f"{ROOT}/work/wavecal_register_{arm}.npz"
        if os.path.exists(default) and os.environ.get("ES_NO_REGISTER", "") in ("", "0"):
            path = default
    elif register is True:
        path = f"{ROOT}/work/wavecal_register_{arm}.npz"
    elif isinstance(register, str):
        path = register
    if path:
        zr = np.load(path)
        if str(zr["kind"]) != "registration" or str(zr["arm"]) != arm:
            raise ValueError(f"{path} is not a registration file of arm {arm}")
        if not np.array_equal(zr["thar_coef"], coef_thar, equal_nan=True):
            raise ValueError(f"{path} was measured against other ThAr solutions than {ROOT}/work/wavecal_{arm}.npz")
        reg = zr["registered"].astype(bool)
        coef[reg] = coef_thar[reg] - zr["v_coef"][reg] / C_KMS
    return dict(wave=wave_from_coef(coef), m=z["m"][ORDERS], coef=coef, coef_thar=coef_thar, rms_ms=z["rms_ms"][ORDERS],
                nlines=z["nlines"][ORDERS], flag=z["flag"][ORDERS], registered=reg, register_file=path)


def wave_from_coef(coef):
    """Return the wavelengths of every row from ln(lambda) polynomial coefficients.

    Parameters
    ----------
    coef : ndarray, shape (o, g, d)
        np.polyval coefficients of ln(lambda / A) in t = (row - 4050) / 4050
        for o orders and g groups, polynomial degree d - 1.

    Returns
    -------
    ndarray, shape (o, g, n)
        Wavelengths (A) of rows 0 ... n - 1 (n = 8100); NaN where a
        coefficient is not finite.
    """
    t = (np.arange(NROW) - Y0) / Y0
    wave = np.full(coef.shape[:2] + (NROW,), np.nan)
    for i in range(coef.shape[0]):
        for g in range(coef.shape[1]):
            if np.all(np.isfinite(coef[i, g])):
                wave[i, g] = np.exp(np.polyval(coef[i, g], t))
    return wave


def blaze(arm):
    """Return the normalized blaze function (extracted master flat, set B) of one arm.

    Parameters
    ----------
    arm : str
        "r" or "b".

    Returns
    -------
    ndarray, shape (15, 4, n)
        Lamp spectrum divided by its median over rows 500-7600 of each order
        and group.
    """
    return np.load(f"{ROOT}/work/blaze_{arm}.npz")["blaze"][ORDERS].astype(np.float64)


def interp_time(t, ts, specs, vars_):
    """Linearly interpolate spectra in time; outside the range use the nearest one.

    Parameters
    ----------
    t : float
        Target time (MJD).
    ts : sequence of float
        Times of the input spectra (MJD), increasing.
    specs, vars_ : sequence of ndarray
        Spectra and variances at those times, all the same shape.

    Returns
    -------
    spec, var : ndarray
        Interpolated spectrum and its variance ((1-w)^2 var_a + w^2 var_b).
    weights : tuple
        (index a, index b, w) with spec = (1 - w) spec_a + w spec_b.
    extrapolated : bool
        True if t lies outside [ts[0], ts[-1]] (nearest spectrum used).
    """
    ts = np.asarray(ts, float)
    if t <= ts[0]:
        return specs[0].copy(), vars_[0].copy(), (0, 0, 0.0), t < ts[0]
    if t >= ts[-1]:
        k = len(ts) - 1
        return specs[k].copy(), vars_[k].copy(), (k, k, 0.0), t > ts[-1]
    b = int(np.searchsorted(ts, t))
    a = b - 1
    w = (t - ts[a]) / (ts[b] - ts[a])
    return (1 - w) * specs[a] + w * specs[b], (1 - w) ** 2 * vars_[a] + w ** 2 * vars_[b], (a, b, w), False


def visits(rows, arm, target):
    """Return the frames of one target class grouped by visit, with mean spectra.

    Parameters
    ----------
    rows : list of dict
        Frame log rows (frame_log()).
    arm : str
        "r" or "b".
    target : str
        "BL", "DL", "SKY" or "FAR".

    Returns
    -------
    list of dict
        One dict per visit in time order: ``visit``, ``names``, ``mjd`` (mean
        mid-exposure), ``flux`` and ``var`` (mean of the visit's frames and its
        variance; shape (15, 4, n)).
    """
    out = {}
    for r in rows:
        if r["arm_key"] == arm and r["target"] == target:
            out.setdefault(int(r["visit"]), []).append(r)
    res = []
    for v in sorted(out):
        fl, va = zip(*[load_spec(r["name"]) for r in out[v]])
        n = len(fl)
        res.append(dict(visit=v, names=[r["name"] for r in out[v]], mjd=float(np.mean([r["mjd"] for r in out[v]])),
                        flux=np.mean(fl, axis=0), var=np.sum(va, axis=0) / n ** 2))
    return res
