#!/usr/bin/env python3
"""Absolute velocities and resolving power from fits to two solar flux atlases.

Fits each spectrum, order by order and fiber group by fiber group, with a
solar flux atlas Doppler shifted by v, convolved with a Gaussian line-spread
function and multiplied by a cubic continuum in the row coordinate:

    M(row) = A(lambda(row) / (1 + v / c)) * G_R * P3(row),

where A is the atlas, G_R a Gaussian of FWHM c / R in velocity (reduced in
quadrature by the atlas's own resolution) and P3 a cubic polynomial solved by
weighted linear least squares at each trial v. The chi^2 is computed on a
100 m/s grid over VRANGE, refined with a parabola through the five points
around the minimum, and the fit is repeated twice after clipping rows more
than CLIP sigma from the model (telluric residuals, cosmic rays). The red-arm
telluric windows of es_common.TELLURIC are masked, and RMARGIN rows at each
end of an order are excluded. The velocity error is the curvature error of the
parabola scaled by sqrt(reduced chi^2). Per spectrum, the order and group
velocities are combined with weights 1/err^2 and the quoted error is the
larger of the formal error and the scatter divided by sqrt(N).

Atlases (both converted to vacuum wavelengths):

* IAG (Reiners et al. 2016, A&A 587, A65): FTS solar flux atlas, vacuum
  wavenumbers corrected for the motion between Sun and telescope; telluric
  lines are not removed; resolving power R_IAG = 1e6 assumed for the
  quadrature correction. The gravitational redshift is expected to be included.
* Kurucz 2005 (Kitt Peak flux atlas, solarfluxintwl.asc): air wavelengths in
  the solar laboratory frame with the gravitational redshift removed (file
  header), telluric lines removed; R_KUR = 5e5 assumed. Converted to vacuum
  with the IAU (Morton 2000) refractive index used by VALD.

Steps: (1) parse both atlases once into work/atlas_<name>.npz for 4700-5460 A
and 7350-9120 A; (2) fit the first BL visit of each arm on a grid of R to find
the effective resolving power per order; (3) fit every BL visit, DL and SKY
frame, the DL - SKY spectrum of every DL frame and the DL - SKY co-add with
both atlases at the median IAG best-fit R of each arm (over the orders and
fibers whose chi^2 has an interior minimum on the grid; the Kurucz median if
there is none, R_NOMINAL if neither has one); (4) compare with the program
velocity model (v_bl_ms for BL and SKY, v_dl_ms for DL - SKY;
reduced_local/velocity_model.csv), which gives the Doppler shift of the solar
lines in the LBT frame, positive = redshift.

Usage
-----
python3 solar_atlas_fit.py IAG_TXT KURUCZ_ASC OUTDIR

Parameters
----------
IAG_TXT : str
    IAG atlas, ASCII (wavenumber in cm^-1, normalized flux, instrument flux).
KURUCZ_ASC : str
    Kurucz 2005 solarfluxintwl.asc (14-line header, then wavelength in nm
    and residual flux).
OUTDIR : str
    Product folder (reduced_local); writes the tables there and the plots in
    OUTDIR/../plots_local/.

Returns
-------
None
    Writes work/atlas_{iag,kurucz}.npz, work/atlas_fits.npz,
    OUTDIR/atlas_resolution.csv, OUTDIR/atlas_velocity_per_order.csv,
    OUTDIR/atlas_velocities.csv, and plots_local/atlas_fit_example.png,
    plots_local/atlas_velocity_vs_model.png, plots_local/atlas_resolution.png.
"""
import csv
import os
import sys
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

C_MS = 299792458.0
RANGES = [(4700.0, 5460.0), (7350.0, 9120.0)]
R_ATLAS = {"iag": 1.0e6, "kurucz": 5.0e5}
R_GRID = np.array([150e3, 175e3, 200e3, 225e3, 250e3, 275e3, 300e3, 350e3])
R_NOMINAL = 250e3                                  # PEPSI D100 resolving power, used if no order constrains R
VRANGE = (-4000.0, 2500.0)
VSTEP = 100.0
CLIP = 5.0
RMARGIN = 150
NOVER = 4
_G = {}


def air_to_vac(wa):
    """Convert air wavelengths to vacuum (IAU standard, Morton 2000, as in VALD).

    Parameters
    ----------
    wa : ndarray
        Air wavelengths in Angstrom.

    Returns
    -------
    ndarray
        Vacuum wavelengths in Angstrom.
    """
    s2 = (1e4 / wa) ** 2
    n = 1 + 0.00008336624212083 + 0.02408926869968 / (130.1065924522 - s2) + 0.0001599740894897 / (38.92568793293 - s2)
    return wa * n


def load_atlas(name, path):
    """Return an atlas restricted to the PEPSI ranges, parsing and caching it on first use.

    Parameters
    ----------
    name : str
        "iag" or "kurucz".
    path : str
        Atlas file.

    Returns
    -------
    wave : ndarray, shape (m,)
        Vacuum wavelengths in Angstrom, increasing, with m the number of
        atlas points kept.
    flux : ndarray, shape (m,)
        Normalized flux.
    """
    cache = f"{E.ROOT}/work/atlas_{name}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        return z["wave"], z["flux"]
    if name == "iag":
        d = np.loadtxt(path, usecols=(0, 1))
        w = 1e8 / d[:, 0]
        f = d[:, 1]
    else:
        d = np.loadtxt(path, skiprows=14)
        w = air_to_vac(d[:, 0] * 10.0)
        f = d[:, 1]
    o = np.argsort(w)
    w, f = w[o], f[o]
    keep = np.zeros(w.size, bool)
    for a, b in RANGES:
        keep |= (w >= a) & (w <= b)
    np.savez(cache, wave=w[keep], flux=f[keep], source=os.path.basename(path))
    return w[keep], f[keep]


def atlas_segment(aw, af, wmin, wmax, step_ms, r_eff, r_atlas):
    """Return an atlas segment on a uniform ln(lambda) grid convolved to a resolving power.

    Parameters
    ----------
    aw, af : ndarray, shape (m,)
        Atlas vacuum wavelengths (Angstrom) and flux, with m the number of
        atlas points.
    wmin, wmax : float
        Wavelength range in Angstrom (padded by 0.4% on each side).
    step_ms : float
        Grid step in m/s.
    r_eff : float
        Target resolving power.
    r_atlas : float
        Resolving power of the atlas, removed in quadrature.

    Returns
    -------
    lnw : ndarray, shape (k,)
        ln(wavelength / Angstrom) grid, with k the number of grid points.
    flux : ndarray, shape (k,)
        Convolved atlas on that grid.
    """
    pad = 0.004 * wmax
    sel = (aw >= wmin - pad) & (aw <= wmax + pad)
    x = np.log(aw[sel])
    step = step_ms / C_MS
    lnw = np.arange(x[0], x[-1], step)
    f = np.interp(lnw, x, af[sel])
    sig_ms = C_MS * np.sqrt(max(1.0 / r_eff ** 2 - 1.0 / r_atlas ** 2, 0.0)) / 2.3548
    sig = sig_ms / step_ms
    if sig > 0.3:
        k = np.arange(-int(5 * sig) - 1, int(5 * sig) + 2)
        g = np.exp(-0.5 * (k / sig) ** 2)
        f = np.convolve(f, g / g.sum(), mode="same")
    return lnw, f


def fit_one(lnw_a, fa, lnw_obs, y, var, mask, vgrid):
    """Fit one spectrum segment with the shifted atlas times a cubic.

    Parameters
    ----------
    lnw_a, fa : ndarray, shape (k,)
        Convolved atlas on a uniform ln(lambda) grid, with k grid points.
    lnw_obs : ndarray, shape (n,)
        ln(vacuum wavelength) of the data rows, with n the number of rows.
    y, var : ndarray, shape (n,)
        Data and variance.
    mask : ndarray of bool, shape (n,)
        Rows to use.
    vgrid : ndarray, shape (nv,)
        Trial velocities in m/s, with nv the number of trial velocities.

    Returns
    -------
    dict or None
        ``v`` (m/s), ``err`` (m/s), ``chi2r``, ``npix``, ``chi2`` (shape (nv,)),
        ``model`` (best-fit model, shape (n,)) and ``mask`` (rows used after
        clipping); None when fewer than 500 rows are usable or the minimum is
        at the grid edge.
    """
    n = y.size
    t = np.linspace(-1, 1, n)
    X = np.vstack([np.ones(n), t, t ** 2, t ** 3]).T
    m = mask & np.isfinite(y) & np.isfinite(var) & (var > 0)
    for it in range(3):
        if m.sum() < 500:
            return None
        w = 1.0 / var[m]
        chi2 = np.full(vgrid.size, np.nan)
        for j, v in enumerate(vgrid):
            a = np.interp(lnw_obs[m] - np.log1p(v / C_MS), lnw_a, fa)
            D = a[:, None] * X[m]
            Aw = D * w[:, None]
            coef = np.linalg.lstsq(D.T @ Aw, Aw.T @ y[m], rcond=None)[0]
            r = y[m] - D @ coef
            chi2[j] = np.sum(r * r * w)
        k = int(np.nanargmin(chi2))
        if k < 2 or k > vgrid.size - 3:
            return None
        sl = slice(k - 2, k + 3)
        p = np.polyfit(vgrid[sl], chi2[sl], 2)
        if p[0] <= 0:
            return None
        v0 = -p[1] / (2 * p[0])
        a = np.interp(lnw_obs - np.log1p(v0 / C_MS), lnw_a, fa)
        D = a[:, None] * X
        Aw = D[m] / var[m][:, None]
        coef = np.linalg.lstsq(D[m].T @ Aw, Aw.T @ y[m], rcond=None)[0]
        model = D @ coef
        res = (y - model) / np.sqrt(var)
        chi2r = float(np.nansum(res[m] ** 2) / max(m.sum() - 5, 1))
        new = m & (np.abs(res) < CLIP * np.sqrt(max(chi2r, 1.0)))
        if it < 2 and new.sum() < m.sum():
            m = new
            continue
        break
    err = float(np.sqrt(1.0 / p[0]) * np.sqrt(max(chi2r, 1.0)))
    return dict(v=float(v0), err=err, chi2r=chi2r, npix=int(m.sum()), chi2=chi2, model=model, mask=m)


def _task(args):
    """Fit one (spectrum, order, group, atlas, R) combination; worker for Pool.map.

    Parameters
    ----------
    args : tuple
        (job index, order index, group, atlas name, resolving power, keep
        model flag).

    Returns
    -------
    dict or None
        fit_one() result with the model dropped unless requested.
    """
    j, i, g, aname, r_eff, keep = args
    arm, kind, name, flux, var = _G["jobs"][j]
    wave = _G["wave"][arm][i, g]
    y, vv = flux[i, g], var[i, g]
    n = y.size
    mask = np.zeros(n, bool)
    mask[RMARGIN:n - RMARGIN] = True
    for a, b in E.TELLURIC[arm]:
        mask &= ~((wave >= a) & (wave <= b))
    ok = np.isfinite(wave)
    if ok.sum() < 1000:
        return None
    lnw_a, fa = atlas_segment(*_G["atlas"][aname], np.nanmin(wave), np.nanmax(wave), 140.0, r_eff, R_ATLAS[aname])
    res = fit_one(lnw_a, fa, np.log(np.where(ok, wave, np.nanmedian(wave))), y, vv, mask & ok, _G["vgrid"])
    if res is not None and not keep:
        res.pop("model"); res.pop("mask")
    return res


def combine(v, e):
    """Return the weighted mean of velocities with an error that includes their scatter.

    Parameters
    ----------
    v, e : ndarray, shape (k,)
        Velocities and errors in m/s, NaN where missing, with k the number of
        values.

    Returns
    -------
    mean : float
        Weighted mean (weights 1/e^2), m/s.
    err : float
        Larger of the formal error and std / sqrt(N), m/s.
    n : int
        Number of finite values.
    """
    ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
    if ok.sum() == 0:
        return np.nan, np.nan, 0
    w = 1.0 / e[ok] ** 2
    m = float(np.sum(w * v[ok]) / np.sum(w))
    formal = float(np.sqrt(1.0 / np.sum(w)))
    sc = float(np.std(v[ok], ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 2 else formal
    return m, max(formal, sc), int(ok.sum())


def main(iag_path, kur_path, outdir):
    """Run the fits and write the products; see the module docstring.

    Parameters
    ----------
    iag_path : str
        IAG atlas file.
    kur_path : str
        Kurucz 2005 atlas file.
    outdir : str
        Product folder.
    """
    plotdir = os.path.join(os.path.dirname(os.path.abspath(outdir)), "plots_local")
    os.makedirs(plotdir, exist_ok=True)
    atlas = {"iag": load_atlas("iag", iag_path), "kurucz": load_atlas("kurucz", kur_path)}
    rows = E.frame_log()
    model = {r["file"].replace(".fits.gz", ""): r for r in csv.DictReader(open(os.path.join(outdir, "velocity_model.csv")))}
    jobs, meta = [], []
    wave = {}
    for arm in ("r", "b"):
        wave[arm] = E.wavecal(arm)["wave"]
        prod = np.load(f"{E.ROOT}/work/products_{arm}.npz")
        for x in E.visits(rows, arm, "BL"):
            nm = x["names"]
            jobs.append((arm, "BL", "+".join(nm), x["flux"], x["var"]))
            meta.append(np.mean([float(model[k]["v_bl_ms"]) for k in nm]))
        for tgt in ("DL", "SKY"):
            for r in rows:
                if r["arm_key"] == arm and r["target"] == tgt:
                    f, v = E.load_spec(r["name"])
                    jobs.append((arm, tgt, r["name"], f, v))
                    meta.append(float(model[r["name"]]["v_bl_ms"]))
        for k, nm in enumerate(prod["names"]):
            jobs.append((arm, "DL-SKY", str(nm), prod["dlsky"][k], prod["dlsky_var"][k]))
            meta.append(float(model[str(nm)]["v_dl_ms"]))
        jobs.append((arm, "DL-SKY co-add", "coadd", prod["coadd"], prod["coadd_var"]))
        meta.append(float(np.mean([float(model[str(nm)]["v_dl_ms"]) for nm in prod["names"]])))
    _G.update(jobs=jobs, wave=wave, atlas=atlas, vgrid=np.arange(VRANGE[0], VRANGE[1] + 1, VSTEP))

    # (2) resolving power from the first BL visit of each arm
    jbl = {arm: [j for j, jb in enumerate(jobs) if jb[0] == arm and jb[1] == "BL"][0] for arm in ("r", "b")}
    tasks = [(jbl[arm], i, g, an, R, False) for arm in ("r", "b") for i in range(15) for g in range(4)
             for an in ("iag", "kurucz") for R in R_GRID]
    with Pool(2) as pool:
        out = pool.map(_task, tasks, chunksize=8)
    chi = {}
    for (j, i, g, an, R, _), res in zip(tasks, out):
        arm = jobs[j][0]
        if res is not None:
            chi.setdefault((arm, i, g, an), {})[R] = res["chi2r"] * res["npix"]
    rrows = []
    rbest = {}
    for (arm, i, g, an), d in sorted(chi.items()):
        if len(d) < len(R_GRID):
            continue
        c = np.array([d[R] for R in R_GRID])
        k = int(np.argmin(c))
        if 0 < k < len(R_GRID) - 1:
            p = np.polyfit(R_GRID[k - 1:k + 2] / 1e3, c[k - 1:k + 2], 2)
            rb = -p[1] / (2 * p[0]) * 1e3 if p[0] > 0 else np.nan
        else:
            rb = np.nan
        rbest.setdefault((arm, an), []).append(rb)
        rrows.append(dict(arm=E.ARMS[arm], order_m=int(E.wavecal(arm)["m"][i]), group=g, fiber=E.FIBER_LABEL[arm][g],
                          atlas=an, r_best=f"{rb:.0f}"))
    with open(os.path.join(outdir, "atlas_resolution.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rrows[0].keys())); w.writeheader(); w.writerows(rrows)
    r_use = {}
    for arm in ("r", "b"):
        vals = np.array(rbest.get((arm, "iag"), []), float)
        kvals = np.array(rbest.get((arm, "kurucz"), []), float)
        if np.isfinite(vals).any():
            r_use[arm], src = float(np.nanmedian(vals)), "IAG"
        elif np.isfinite(kvals).any():          # no order with an interior IAG minimum: use the Kurucz value
            r_use[arm], src = float(np.nanmedian(kvals)), "Kurucz (no IAG order constrained R)"
        else:
            r_use[arm], src = R_NOMINAL, "nominal (no order constrained R)"
        print(f"{E.ARMS[arm]} arm: median best-fit R (IAG) = {np.nanmedian(vals) if np.isfinite(vals).any() else np.nan:.0f} "
              f"(N = {np.isfinite(vals).sum()}); Kurucz: {np.nanmedian(kvals) if np.isfinite(kvals).any() else np.nan:.0f} "
              f"(N = {np.isfinite(kvals).sum()}); R used for the velocities: {r_use[arm]:.0f} ({src})", flush=True)

    # (3) velocities of every spectrum with both atlases
    tasks = [(j, i, g, an, r_use[jobs[j][0]], False) for j in range(len(jobs)) for i in range(15) for g in range(4)
             for an in ("iag", "kurucz")]
    with Pool(2) as pool:
        out = pool.map(_task, tasks, chunksize=8)
    per, summ = [], []
    res_d = {}
    for (j, i, g, an, R, _), res in zip(tasks, out):
        res_d[(j, i, g, an)] = res
        arm, kind, name = jobs[j][:3]
        if res is not None:
            per.append(dict(arm=E.ARMS[arm], kind=kind, data=name, atlas=an, order_m=int(E.wavecal(arm)["m"][i]), group=g,
                            fiber=E.FIBER_LABEL[arm][g], v_ms=f"{res['v']:.1f}", err_ms=f"{res['err']:.1f}",
                            chi2r=f"{res['chi2r']:.2f}", npix=res["npix"]))
    with open(os.path.join(outdir, "atlas_velocity_per_order.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0].keys())); w.writeheader(); w.writerows(per)
    vtab = {}
    for j, (arm, kind, name, _, _) in enumerate(jobs):
        mid = model[name.split("+")[0]]["mid_ut"] if name != "coadd" else ""
        row = dict(arm=E.ARMS[arm], kind=kind, data=name, mid_ut=mid, model_ms=f"{meta[j]:.1f}",
                   model_quantity="v_dl_ms" if kind.startswith("DL-SKY") else "v_bl_ms")
        for an in ("iag", "kurucz"):
            v = np.array([res_d[(j, i, g, an)]["v"] if res_d[(j, i, g, an)] else np.nan for i in range(15) for g in range(4)])
            e = np.array([res_d[(j, i, g, an)]["err"] if res_d[(j, i, g, an)] else np.nan for i in range(15) for g in range(4)])
            m, er, nn = combine(v, e)
            vtab[(j, an)] = (m, er)
            row[f"v_{an}_ms"] = f"{m:.1f}"; row[f"err_{an}_ms"] = f"{er:.1f}"; row[f"n_{an}"] = nn
            row[f"v_{an}_minus_model_ms"] = f"{m - meta[j]:.1f}"
        row["v_iag_minus_v_kurucz_ms"] = f"{vtab[(j, 'iag')][0] - vtab[(j, 'kurucz')][0]:.1f}"
        summ.append(row)
        print(f"{E.ARMS[arm]:4s} {kind:14s} {name[:38]:38s} model {meta[j]:8.1f}  IAG {row['v_iag_ms']:>8s} +- {row['err_iag_ms']:>6s}"
              f"  Kurucz {row['v_kurucz_ms']:>8s} +- {row['err_kurucz_ms']:>6s}  IAG-model {row['v_iag_minus_model_ms']:>7s}", flush=True)
    with open(os.path.join(outdir, "atlas_velocities.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)

    # plots
    # (a) example fit: BL visit 1, one order per arm, F1, IAG
    fig, axs = plt.subplots(4, 1, figsize=(13, 9), gridspec_kw=dict(height_ratios=[2.2, 1, 2.2, 1]))
    for row_, (arm, mm) in enumerate((("b", 120), ("r", 75))):
        wc = E.wavecal(arm)
        i = int(np.flatnonzero(wc["m"] == mm)[0]); g = E.FIBER_INDEX[arm][0]
        res = _task((jbl[arm], i, g, "iag", r_use[arm], True))
        wv = wc["wave"][i, g]; y = jobs[jbl[arm]][3][i, g]
        sel = np.zeros(wv.size, bool); n0 = wv.size // 2; sel[n0 - 700:n0 + 700] = True
        ax = axs[2 * row_]; ax2 = axs[2 * row_ + 1]
        ax.plot(wv[sel], y[sel], color=plt.get_cmap("viridis")(0.15), lw=0.8, label="BL Visit 1, F1")
        ax.plot(wv[sel], res["model"][sel], color=plt.get_cmap("viridis")(0.75), lw=0.8, ls="--",
                label=f"IAG Atlas, v = {res['v']:.0f} m/s, R = {r_use[arm]/1e3:.0f}k")
        ax.set_ylabel("ADU/s"); ax.legend(fontsize=8, loc="lower left")
        ax.set_title(f"{E.ARMS[arm]} Arm, Order m = {mm}: Bright Limb and Shifted, Convolved Solar Atlas", fontsize=10)
        rr = (y - res["model"]) / res["model"]
        ax2.plot(wv[sel], np.where(res["mask"][sel], rr[sel], np.nan) * 100, color="k", lw=0.6)
        ax2.set_ylabel("Residual (%)"); ax2.set_ylim(-4, 4)
        ax2.set_xlabel("Vacuum Wavelength, LBT Frame (Angstrom)")
    fig.tight_layout(); fig.savefig(os.path.join(plotdir, "atlas_fit_example.png"), dpi=150); plt.close(fig)
    # (b) velocities against model
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    cm = plt.get_cmap("viridis")
    for ax, arm in zip(axs, ("b", "r")):
        for kk, (kind, mk) in enumerate((("BL", "o"), ("SKY", "s"), ("DL", "^"), ("DL-SKY", "D"))):
            js = [j for j, jb in enumerate(jobs) if jb[0] == arm and jb[1] == kind]
            for an, fill in (("iag", True), ("kurucz", False)):
                d = np.array([vtab[(j, an)][0] - meta[j] for j in js]); e = np.array([vtab[(j, an)][1] for j in js])
                t = np.array([np.mean([float(model[nm]["mid_ut"][11:13]) + float(model[nm]["mid_ut"][14:16]) / 60
                                       for nm in jobs[j][2].split("+")]) for j in js])
                ax.errorbar(t + (0.02 if an == "kurucz" else 0), d, yerr=e, fmt=mk, color=cm(kk / 3.5),
                            mfc=cm(kk / 3.5) if fill else "none", ms=6, capsize=2,
                            label=f"{kind} - Model ({'IAG' if an == 'iag' else 'Kurucz 2005'})")
        ax.axhline(0, color="k", lw=0.6)
        ax.axhline(636, color="0.5", lw=0.6, ls=":")
        ax.set_xlabel("UT on 2026 Nov 30 (Hours)"); ax.set_ylabel("Measured - Model Velocity (m/s)")
        ax.set_title(f"{E.ARMS[arm]} Arm: Absolute Velocities from the Solar Atlases Minus the Program Model", fontsize=10)
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(plotdir, "atlas_velocity_vs_model.png"), dpi=150); plt.close(fig)
    # (c) resolving power per order
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for rr_ in rrows:
        pass
    for kk, (arm, an) in enumerate((("b", "iag"), ("r", "iag"), ("b", "kurucz"), ("r", "kurucz"))):
        sel = [r for r in rrows if r["arm"] == E.ARMS[arm] and r["atlas"] == an and r["r_best"] != "nan"]
        wl = [np.nanmedian(E.wavecal(arm)["wave"][int(np.flatnonzero(E.wavecal(arm)["m"] == r["order_m"])[0]), r["group"]])
              for r in sel]
        ax.plot(wl, [float(r["r_best"]) / 1e3 for r in sel], "o" if an == "iag" else "s", ms=4,
                color=plt.get_cmap("viridis")(0.2 if an == "iag" else 0.7), mfc="none" if an == "kurucz" else None,
                label=f"{E.ARMS[arm]} Arm, {'IAG' if an == 'iag' else 'Kurucz 2005'}")
    ax.set_xlabel("Wavelength (Angstrom)"); ax.set_ylabel("Best-Fit Resolving Power (Thousands)")
    ax.set_title("Effective Resolving Power from Fits of the First BL Visit to the Solar Atlases", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(plotdir, "atlas_resolution.png"), dpi=150); plt.close(fig)
    np.savez(f"{E.ROOT}/work/atlas_fits.npz", r_use_r=r_use["r"], r_use_b=r_use["b"])
    print("wrote atlas tables and plots")


if __name__ == "__main__":
    main(*sys.argv[1:4])
