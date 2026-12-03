#!/usr/bin/env python3
"""Simulate the velocity test of the Turnbull-method earthshine spectrum.

Question: with f set from the solar-line earthshine fraction f_E of
DL - SKY (turnbull_earthshine.py), is the velocity of
E = (DL - SKY) - (f - 1)(SKY - FAR) an independent measurement of the
earthshine velocity, how do the band levels B (median or mean over the
rows) affect it, and how much does a frame-to-frame scatter of f move it
when a single f is applied to all frames?

One synthetic order of n rows (0.56 km/s per row, as at R = 250,000 with
2.15 rows per resolution element) carries a solar-like template T: Gaussian
absorption lines (sigma 3 km/s, i.e. ~7 km/s FWHM; depths uniform in
0.05-0.6; one line per 30 km/s on average). For each of the five DL frames i,

    DL_i  = a T(v_m) + f_i M T(0) + C,     SKY_i = M T(0) + C,     FAR = C,

with v_m = V_M the model v_DL - v_BL, M the scattered moonlight at the SKY
position (M = 1), f_i the ratio of the scattered moonlight at the DL and
SKY positions, and C = C_FAR a line-free additive sky term (my pick). The
mixture follows the blue arm's target fibers, read from the products
(blue_parameters): the count-weighted earthshine fraction f_E of F2 + F3
and R = B(DL - SKY) / B(SKY - FAR), the mean of the F2 and F3 ratios
(turnbull_f.csv), give a = f_E R and f - 1 = (1 - f_E) R. Gaussian noise with
variance proportional to the noiseless counts is added to DL, SKY and FAR,
scaled so that the DL - SKY velocity stacked over the five frames has the
measured error of the blue F2 + F3 stack (paper_numbers_turnbull.csv).

Each realization is reduced as in turnbull_earthshine.py and
turnbull_velocities.py: template fits against T(0) on a 10 m/s grid
(amplitude solved by weighted least squares at each trial velocity, no
continuum polynomial), chi^2 curves summed over the frames and their vertex
(velocity_global.vertex); f_E = [v(DL - SKY) - v(SKY)] / v_m;
f - 1 = (1 - f_E) B(DL - SKY) / B(SKY - FAR), with B the median or the mean
over the rows of the frame mean; E_i = (DL - SKY)_i - (f - 1)(SKY - FAR)_i;
and the stacked velocity of E with its chi^2 of the single-frame velocities
about the stack.

Experiments (N_REAL realizations each):

1. "constant f, B by median": f_i = f in every frame; B the median over the
   rows (the first per-fiber version of turnbull_earthshine.py).
2. "constant f, B by mean": the same with B the mean over the rows (the
   adopted version).
3. "f scatter, B by mean": f_i = f + N(0, s) per frame, with s the excess
   scatter of the per-frame f of blue F2 (turnbull_f.csv): the rms of the
   five values about their mean minus their rms error, in quadrature.

Usage
-----
python3 diag_turnbull_sim.py TURNBULL_DIR NUMBERS_CSV OUT_CSV

Parameters
----------
TURNBULL_DIR : str
    Folder with turnbull_f.csv (turnbull_earthshine.py).
NUMBERS_CSV : str
    paper_numbers_turnbull.csv (paper_numbers_turnbull.py), for the error
    of the blue DL - SKY stack of F2 + F3.
OUT_CSV : str
    Output table.

Returns
-------
None
    Writes OUT_CSV (one row per experiment: the parameters, mean and rms of
    the stacked velocity of E in units of v_m, the median nominal error of
    that velocity in m/s, the mean and rms of f_E and the median chi^2 of the
    single-frame E velocities) and prints it.
"""
import csv
import os
import re
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from velocity_global import vertex  # noqa: E402

SEED = 20261130
N_ROW = 8000                 # rows of the synthetic order
DX = 560.0                   # m/s per row
SIG_LINE = 3000.0            # m/s, Gaussian sigma of the lines
LINE_SPACING = 30000.0       # m/s, mean spacing of the lines
V_M = 985.6                  # m/s, mean model v_DL - v_BL over the DL frames (velocity model)
C_FAR = 0.04                 # FAR level relative to M (my pick)
N_FRAME = 5
N_REAL = 300
K_CAL = 1e-3                 # trial noise scale for the calibration (high S/N)
VGRID = np.arange(-1500.0, 2510.0, 10.0)


def blue_parameters(tdir, numbers_csv):
    """Return the blue-arm mixture and noise parameters from the products.

    Parameters
    ----------
    tdir : str
        Folder with turnbull_f.csv.
    numbers_csv : str
        paper_numbers_turnbull.csv.

    Returns
    -------
    f_e : float
        Count-weighted earthshine fraction of DL - SKY, F2 + F3.
    r_band : float
        Mean of the F2 and F3 band ratios B(DL - SKY) / B(SKY - FAR).
    target_err : float
        Error of the blue DL - SKY velocity stacked over the frames, F2 + F3
        (m/s).
    f_scatter : float
        Excess frame-to-frame scatter of the per-frame f of blue F2.
    """
    rows = list(csv.DictReader(open(os.path.join(tdir, "turnbull_f.csv"))))
    f_e = float([r for r in rows if r["arm"] == "Blue" and r["what"].startswith("count-weighted")][0]["f_E"])
    r_band = float(np.mean([float(r["band_ratio_dlsky_over_skyfar"]) for r in rows
                            if r["arm"] == "Blue" and r["fiber"] in ("F2", "F3") and r["what"] == "all frames"]))
    per = [r for r in rows if r["arm"] == "Blue" and r["fiber"] == "F2" and r["what"].startswith("per DL frame")]
    f = np.array([float(r["f"]) for r in per]); fe = np.array([float(r["f_err"]) for r in per])
    f_scatter = float(np.sqrt(max(np.mean((f - f.mean()) ** 2) - np.mean(fe ** 2), 0.0)))
    num = [r for r in csv.DictReader(open(numbers_csv)) if r["arm"] == "Blue" and r["quantity"] == "DL - SKY velocity, F2 + F3, all"][0]
    target_err = float(re.search(r"\+- ([\d.]+)", num["value"]).group(1))
    return f_e, r_band, target_err, f_scatter


def make_lines(rng):
    """Return the centers and depths of the template lines.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    centers, depths : ndarray, shape (k,)
        Line centers (m/s) and depths of k lines.
    """
    span = N_ROW * DX
    k = int(span / LINE_SPACING)
    return rng.uniform(0.0, span, k), rng.uniform(0.05, 0.6, k)


def template(x, centers, depths):
    """Return the template at positions x (product of Gaussian absorption lines).

    Parameters
    ----------
    x : ndarray, shape (..., n)
        Positions (m/s) of n rows.
    centers, depths : ndarray, shape (k,)
        Line centers (m/s) and depths.

    Returns
    -------
    ndarray, shape (..., n)
        Normalized template.
    """
    t = np.ones(x.shape)
    for c, d in zip(centers, depths):
        near = np.abs(x - c) < 6 * SIG_LINE
        t[near] *= 1.0 - d * np.exp(-0.5 * ((x[near] - c) / SIG_LINE) ** 2)
    return t


def chi2_curve(D, var, M, M2):
    """Return the chi^2 of the best amplitude-scaled template at every trial velocity.

    Parameters
    ----------
    D, var : ndarray, shape (n,)
        Data and variance of n rows.
    M : ndarray, shape (nv, n)
        Template shifted to each of nv trial velocities.
    M2 : ndarray, shape (nv, n)
        M squared (precomputed).

    Returns
    -------
    ndarray, shape (nv,)
        chi^2 = sum(w D^2) - (sum w D M)^2 / sum(w M^2), w = 1 / var.
    """
    w = 1.0 / var
    return np.sum(w * D * D) - (M @ (w * D)) ** 2 / (M2 @ w)


def run(rng, M, M2, T0, Tm, fvec, k, est, a):
    """Reduce one realization of the five frames; see the module docstring.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random generator.
    M, M2 : ndarray, shape (nv, n)
        Template at the trial velocities and its square.
    T0, Tm : ndarray, shape (n,)
        Template at 0 and at v_m.
    fvec : ndarray, shape (5,)
        True f of each frame.
    k : float
        Noise scale (noise variance = k^2 x counts).
    est : callable
        Estimator of the band level over the rows (numpy.median or
        numpy.mean).
    a : float
        Earthshine amplitude, relative to the scattered moonlight M = 1 at
        the SKY position.

    Returns
    -------
    ratio : float
        Stacked velocity of E in units of v_m.
    err : float
        Its nominal error (m/s, chi^2 + 1 half-width).
    fe : float
        Measured f_E.
    chi2 : float
        chi^2 of the single-frame E velocities about the stack.
    """
    dls, skf, ccs = [], [], {"dls": [], "sky": []}
    raw = []
    for fi in fvec:
        dl0 = a * Tm + fi * T0 + C_FAR
        sk0 = T0 + C_FAR
        fa0 = np.full(T0.size, C_FAR)
        dl = dl0 + rng.normal(0, k * np.sqrt(dl0)); sk = sk0 + rng.normal(0, k * np.sqrt(sk0)); fa = fa0 + rng.normal(0, k * np.sqrt(fa0))
        vdl, vsk, vfa = k * k * dl0, k * k * sk0, k * k * fa0
        raw.append((dl, sk, fa, vdl, vsk, vfa))
        dls.append(dl - sk); skf.append(sk - fa)
        ccs["dls"].append(chi2_curve(dl - sk, vdl + vsk, M, M2)); ccs["sky"].append(chi2_curve(sk, vsk, M, M2))
    v_dls, _ = vertex(VGRID, np.sum(ccs["dls"], axis=0))
    v_sky, _ = vertex(VGRID, np.sum(ccs["sky"], axis=0))
    fe = (v_dls - v_sky) / V_M
    fm1 = (1.0 - fe) * est(np.mean(dls, axis=0)) / est(np.mean(skf, axis=0))
    ce, vv, ee = [], [], []
    for (dl, sk, fa, vdl, vsk, vfa) in raw:
        e = (dl - sk) - fm1 * (sk - fa)
        ev = vdl + (1 + fm1) ** 2 * vsk + fm1 ** 2 * vfa
        c = chi2_curve(e, ev, M, M2)
        ce.append(c)
        v1, e1 = vertex(VGRID, c); vv.append(v1); ee.append(e1)
    v_e, e_e = vertex(VGRID, np.sum(ce, axis=0))
    vv, ee = np.array(vv), np.array(ee)
    ok = np.isfinite(ee)
    chi2 = float(np.sum(((vv[ok] - v_e) / ee[ok]) ** 2))
    return v_e / V_M, e_e, fe, chi2


def main(tdir, numbers_csv, out_csv):
    """Run the three experiments; see the module docstring.

    Parameters
    ----------
    tdir : str
        Folder with turnbull_f.csv.
    numbers_csv : str
        paper_numbers_turnbull.csv.
    out_csv : str
        Output table.
    """
    f_e, r_band, target_err, f_scatter = blue_parameters(tdir, numbers_csv)
    a = f_e * r_band
    f0 = 1.0 + (1.0 - f_e) * r_band
    print(f"parameters: f_E {f_e:.3f}, R {r_band:.5f}, f {f0:.4f}, target DL - SKY stack error {target_err:.1f} m/s, f scatter {f_scatter:.4f}")
    rng = np.random.default_rng(SEED)
    cen, dep = make_lines(rng)
    x = np.arange(N_ROW) * DX
    M = template(x[None, :] - VGRID[:, None], cen, dep)
    M2 = M * M
    T0 = template(x, cen, dep)
    Tm = template(x - V_M, cen, dep)
    # noise scale: stacked DL - SKY error at the small trial scale K_CAL (high S/N, so the vertex is well defined),
    # then rescaled to the measured error (the error is proportional to the noise scale)
    cal = []
    for _ in range(20):
        dl0 = a * Tm + f0 * T0 + C_FAR; sk0 = T0 + C_FAR
        c = np.sum([chi2_curve(dl0 - sk0 + rng.normal(0, K_CAL * np.sqrt(dl0 + sk0)), K_CAL ** 2 * (dl0 + sk0), M, M2)
                    for _ in range(N_FRAME)], axis=0)
        cal.append(vertex(VGRID, c)[1])
    k = K_CAL * target_err / float(np.median(cal))
    print(f"noise scale k = {k:.3e} (calibration errors {np.median(cal):.2f} m/s at k = {K_CAL})")
    out = []
    for name, fsig, est in (("constant f, B by median", 0.0, np.median), ("constant f, B by mean", 0.0, np.mean),
                            ("f scatter, B by mean", f_scatter, np.mean)):
        res = np.array([run(rng, M, M2, T0, Tm, f0 + rng.normal(0, fsig, N_FRAME) if fsig > 0 else np.full(N_FRAME, f0), k, est, a)
                        for _ in range(N_REAL)])
        r, e, fe, c2 = res.T
        out.append(dict(experiment=name, n_real=N_REAL, f_E_true=f"{f_e:.3f}", R_band=f"{r_band:.5f}", f_true=f"{f0:.4f}",
                        f_scatter=f"{fsig:.4f}", target_dlsky_err_ms=f"{target_err:.1f}",
                        mean_ratio=f"{np.mean(r):.4f}", rms_ratio=f"{np.std(r):.4f}", rms_ratio_ms=f"{np.std(r) * V_M:.1f}",
                        median_nominal_err_ms=f"{np.nanmedian(e):.1f}", mean_f_E=f"{np.mean(fe):.4f}", rms_f_E=f"{np.std(fe):.4f}",
                        median_chi2_single_frames=f"{np.median(c2):.1f}"))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for o in out:
        print(o)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
