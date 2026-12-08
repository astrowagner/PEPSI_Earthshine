#!/usr/bin/env python3
"""Test a smooth 2D scattered-light model, as in SDS4PEPSI, on the FAR and SKY frames.

SDS4PEPSI (Strassmeier, Ilyin & Steffen 2018, A&A 612, A44, Sect. 3.4)
fits the scattered-light surface of each image with a constrained 2D
smoothing spline over the inter-order gaps, masking the orders iteratively
with order statistics. pepsi_extract.background_amp instead takes clipped
means in the gaps of each block of rows and interpolates them linearly
across the orders within each amplifier. The far-sky frame FAR, nearly
empty, shows a small nonzero level in every fiber image (diag_far_sky.py),
which can only be a background residual. This script:

1. Builds a 2D background (background_2d): the same row blocks, usable gap
   columns and clipped means as background_amp, averaged in bins of COLBIN
   usable columns, fitted by weighted least squares with a tensor-product
   cubic B-spline in row and column (interior knots every KNOT_ROW rows and
   KNOT_COL columns) plus an additive offset for each amplifier and row half
   (the bias steps; one offset fixed at 0), with NCLIP iterations of
   CLIP-sigma clipping of the residuals; no positivity constraint (the
   fraction of negative surface values is reported).
2. Extracts the FAR frame and the three SKY frames of each arm with that
   background in place of background_amp (pepsi_extract.extract), and, as a
   check of the setup, the FAR frame with background_amp, which must
   reproduce work/extract.
3. Compares the two backgrounds and extractions: the median difference of
   the background maps (2D - amp) at the slice centers of each fiber
   group, in ADU per pixel; per fiber image, FAR / SKY (sums over orders of
   the band means, as diag_far_sky.far_level) and the chi^2 of the per-order
   FAR band means about zero, for both backgrounds; and SKY with the 2D
   background over SKY with background_amp (band means summed over orders).
4. With the optional argument ``es`` (es_level_change, run after steps 1 to
   3): extracts the five DL frames and the first BL frame with the 2D
   background and compares B(DL - SKY), the band means summed over orders of
   each DL frame minus SKY interpolated in time to it (es_common.interp_time),
   averaged over the DL frames, and B(BL) between the two backgrounds. The
   band integral of E is f_E B(DL - SKY) (turnbull_earthshine.py), and f_E
   comes from solar-line velocities, which an additive background barely
   moves, so at fixed f_E the ES level scales with B(DL - SKY) / B(BL): the
   ratio of that quantity, 2D over amp, is the change of the ES level the 2D
   background would bring. Per order, E = (DL - SKY) - (f - 1)(SKY - FAR)
   is a small difference, so it is recomputed for both backgrounds with f -
   1 = (1 - f_E) B(DL - SKY) / B(SKY - FAR) at the f_E that gives the
   adopted f (f_fiber of turnbull_es_<arm>.npz) with the pipeline's
   background and these band means; the per-order ratio of E, 2D over amp,
   for F2 + F3 (band means summed over the two fiber images) shows how the
   background changes the order-to-order shape of ES.

Usage
-----
ES_ROOT=REDUCTION_ROOT python3 diag_background_2d.py WORK_PARENT RAW_DIR SCRATCH OUT_CSV [es TURNBULL_DIR]

Parameters
----------
REDUCTION_ROOT : str
    Reduction folder (environment variable ES_ROOT, read by es_common.py).
WORK_PARENT : str
    Folder holding work/ with traces, slice shifts and groups, blsum and
    extract/ (pepsi_extract.py reads work/ from the current folder; the
    script changes into it).
RAW_DIR : str
    Folder with the raw frames.
SCRATCH : str
    Folder for the test extractions (created if missing).
OUT_CSV : str
    Output table (columns arm, fiber, quantity, value).
es : str, optional
    If given, run step 4 only; it reuses the 2D extractions of FAR and SKY
    that steps 1 to 3 wrote to SCRATCH, so give OUT_CSV a different name.
TURNBULL_DIR : str, optional
    With ``es``: folder with turnbull_es_<arm>.npz (turnbull_earthshine.py),
    for the adopted f per fiber image.

Returns
-------
None
    Writes SCRATCH/<arm>_<frame>_2d.npz and OUT_CSV, and prints the rows.
"""
import csv
import os
import sys
import numpy as np
from scipy.interpolate import BSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402
import pepsi_extract as PX  # noqa: E402
from pepsi_io import load_trimmed, READ_NOISE_ADU  # noqa: E402

COLBIN = 8                   # usable columns averaged per data point (my pick)
KNOT_ROW, KNOT_COL = 1000, 660   # interior knot spacing in rows and columns (my picks; 660 = half an amplifier)
NCLIP, CLIP = 3, 4.0         # clipping iterations and threshold in sigma (my picks)
FRAMES = {"FAR": ("000",), "SKY": ("004", "009", "014")}   # frame numbers of 2026-11-30 (both arms)
_ORIG_BG = PX.background_amp


def bspline_basis(x, lo, hi, spacing):
    """Return the cubic B-spline basis on uniform interior knots, evaluated at x.

    Parameters
    ----------
    x : ndarray, shape (m,)
        Positions.
    lo, hi : float
        Range of the basis (x must lie in [lo, hi]).
    spacing : float
        Interior knot spacing.

    Returns
    -------
    ndarray, shape (m, nb)
        Basis values, with nb = number of interior knots + 4.
    """
    inner = np.arange(lo + spacing, hi - spacing / 2, spacing)
    t = np.concatenate([[lo] * 4, inner, [hi] * 4])
    return BSpline.design_matrix(np.clip(x, lo, hi - 1e-9), t, 3).toarray()


def background_2d(img, arm, xc, order, slot):
    """Return a smooth 2D scattered-light map with per-amplifier offsets, fitted to the inter-order gaps.

    Parameters
    ----------
    img : ndarray, shape (8100, 10560)
        Bias-subtracted image in ADU; bad pixels NaN.
    arm : str
        "r" or "b".
    xc, order, slot : ndarray
        From pepsi_extract.centers().

    Returns
    -------
    bg : ndarray, shape (8100, 10560), float32
        Background in ADU. The fit summary is stored in background_2d.last
        (dict: npoints, nclipped, chi2r, negative_fraction).
    """
    nrow, ncol = img.shape
    blocks, good = PX.background_masks(arm, xc, order, slot, nrow, ncol)
    cols = np.arange(ncol)
    R, C, V, W, G = [], [], [], [], []
    for (r0, r1), g in zip(blocks, good):
        sub = img[r0:r1][:, g].astype(np.float64)
        m0 = np.nanmedian(sub, axis=0)
        s0 = np.maximum(1.4826 * np.nanmedian(np.abs(sub - m0), axis=0), READ_NOISE_ADU)
        keep = np.abs(sub - m0) < 5 * s0
        n = keep.sum(axis=0)
        mean = np.where(keep, sub, 0.0).sum(axis=0) / np.maximum(n, 1)
        w = n / s0 ** 2
        gc = cols[g]
        amp = gc // PX.AMP_COLS
        ok = n >= 10
        half = 0 if r1 <= PX.AMP_ROW else 1
        for a in np.unique(amp[ok]):
            idx = np.flatnonzero(ok & (amp == a))
            for j in range(0, idx.size - COLBIN + 1, COLBIN):
                q = idx[j:j + COLBIN]
                sw = w[q].sum()
                R.append((r0 + r1 - 1) / 2); C.append(gc[q].mean()); V.append((w[q] * mean[q]).sum() / sw); W.append(sw)
                G.append(a + 8 * half)
    R, C, V, W, G = map(np.asarray, (R, C, V, W, G))
    Br = bspline_basis(R, 0.0, float(nrow), KNOT_ROW)
    Bc = bspline_basis(C, 0.0, float(ncol), KNOT_COL)
    nr, nc = Br.shape[1], Bc.shape[1]
    D = (Br[:, :, None] * Bc[:, None, :]).reshape(R.size, nr * nc)
    off = np.zeros((R.size, 15))
    for gi in range(1, 16):
        off[G == gi, gi - 1] = 1.0
    A = np.hstack([D, off])
    use = np.ones(R.size, bool)
    for _ in range(NCLIP + 1):
        Aw = A[use] * W[use, None]
        coef = np.linalg.lstsq(Aw.T @ A[use], Aw.T @ V[use], rcond=None)[0]
        res = (V - A @ coef) * np.sqrt(W)
        s = 1.4826 * np.median(np.abs(res[use]))
        new = np.abs(res) < CLIP * max(s, 1e-12)
        if np.array_equal(new, use):
            break
        use = new
    cs, co = coef[:nr * nc].reshape(nr, nc), np.concatenate([[0.0], coef[nr * nc:]])
    Bry = bspline_basis(np.arange(nrow, dtype=float), 0.0, float(nrow), KNOT_ROW)
    Bcx = bspline_basis(np.arange(ncol, dtype=float), 0.0, float(ncol), KNOT_COL)
    surf = (Bry @ cs @ Bcx.T).astype(np.float32)
    out = surf.copy()
    for gi in range(16):
        a, half = gi % 8, gi // 8
        rr = slice(0, PX.AMP_ROW) if half == 0 else slice(PX.AMP_ROW, nrow)
        out[rr, a * PX.AMP_COLS:(a + 1) * PX.AMP_COLS] += np.float32(co[gi])
    background_2d.last = dict(npoints=int(R.size), nclipped=int((~use).sum()),
                              chi2r=float(np.sum(res[use] ** 2) / max(use.sum() - A.shape[1], 1)),
                              negative_fraction=float(np.mean(surf < 0)))
    return out


def band_level(flux, var, sky_mean, tm, ag, g):
    """Return FAR / SKY and the chi^2 of the per-order FAR band means about zero, for one fiber group.

    Parameters
    ----------
    flux, var : ndarray, shape (o, 4, n)
        FAR count rates and variances.
    sky_mean : ndarray, shape (o, 4, n)
        Mean SKY count rates.
    tm, ag : ndarray of bool, shape (o, 4, n)
        Telluric and airglow rows.
    g : int
        Fiber group.

    Returns
    -------
    ratio : float
        Sum over orders of the FAR band means over that of SKY.
    chi2 : float
        Chi^2 of the per-order FAR band means about zero.
    norders : int
        Number of orders used.
    """
    m, s, v = [], [], []
    for i in range(flux.shape[0]):
        ok = np.zeros(flux.shape[-1], bool)
        ok[2000:6000] = True
        ok &= ~tm[i, g] & ~ag[i, g] & np.isfinite(flux[i, g]) & np.isfinite(var[i, g]) & np.isfinite(sky_mean[i, g])
        if ok.sum() >= 500:
            m.append(flux[i, g, ok].mean()); s.append(sky_mean[i, g, ok].mean()); v.append(var[i, g, ok].sum() / ok.sum() ** 2)
    m, s, v = np.array(m), np.array(s), np.array(v)
    return float(m.sum() / s.sum()), float(np.sum(m ** 2 / v)), len(m)


def main(work_parent, raw_dir, scratch, out_csv):
    """Run the three steps of the module docstring and write the table.

    Parameters
    ----------
    work_parent, raw_dir, scratch, out_csv : str
        See the module docstring.

    Returns
    -------
    None
        Writes the test extractions and out_csv, and prints the rows.
    """
    import turnbull_earthshine as T
    os.makedirs(scratch, exist_ok=True)
    os.chdir(work_parent)
    out = []

    def add(arm, fib, q, v):
        """Append one row to the output table.

        Parameters
        ----------
        arm, fib, q : str
            Arm key, fiber image (or "all") and quantity.
        v : float or str
            Value; a float is written with 4 significant digits.

        Returns
        -------
        None
            Appends a dict to the enclosing list ``out``.
        """
        out.append(dict(arm=E.ARMS[arm], fiber=fib, quantity=q, value=f"{v:.4g}" if isinstance(v, float) else v))

    for arm in ("b", "r"):
        xc, order, slot, shifts, group = PX.slice_setup(arm)
        wave = E.wavecal(arm)["wave"]
        tm = T.telluric_mask(wave, arm)
        pre = f"pepsi{arm}.20261130."
        spec = {}
        for kind, nums in FRAMES.items():
            for num in nums:
                name = pre + num
                path = os.path.join(raw_dir, name + ".fits.gz")
                img, _ = load_trimmed(path)
                b_amp = _ORIG_BG(img, arm, xc, order, slot)
                b_2d = background_2d(img, arm, xc, order, slot)
                fit = dict(background_2d.last)
                d_map = b_2d - b_amp
                for g in range(4):
                    k = np.flatnonzero(group == g)
                    rr = np.arange(2000, 6000, 50)
                    vals = d_map[rr[None, :], np.clip(np.rint(xc[k][:, rr]).astype(int), 0, img.shape[1] - 1)]
                    add(arm, f"F{E.FIBER_INDEX[arm].index(g) + 1}", f"{kind} {num}: background 2D - amp at the slice centers, median (ADU/pixel)",
                        float(np.nanmedian(vals)))
                add(arm, "all", f"{kind} {num}: 2D fit points / clipped / reduced chi2 / negative surface fraction",
                    f"{fit['npoints']} / {fit['nclipped']} / {fit['chi2r']:.2f} / {fit['negative_fraction']:.3f}")
                del img, b_amp, b_2d, d_map
                PX.background_amp = background_2d
                try:
                    d2 = PX.extract(path, arm, xc, order, slot, shifts, group)
                finally:
                    PX.background_amp = _ORIG_BG
                np.savez(os.path.join(scratch, f"{arm}_{num}_2d.npz"), spec=d2["spec"], spec_var=d2["spec_var"])
                z = np.load(os.path.join("work", "extract", name + ".npz"))
                spec[(kind, num, "amp")] = (z["spec"][E.ORDERS].astype(np.float64), z["spec_var"][E.ORDERS].astype(np.float64))
                spec[(kind, num, "2d")] = (d2["spec"][E.ORDERS].astype(np.float64), d2["spec_var"][E.ORDERS].astype(np.float64))
                if kind == "FAR":
                    d1 = PX.extract(path, arm, xc, order, slot, shifts, group)
                    a, b = d1["spec"][E.ORDERS], z["spec"][E.ORDERS]
                    same = np.array_equal(np.isfinite(a), np.isfinite(b)) and float(np.nanmax(np.abs(a - b))) == 0.0
                    add(arm, "all", "check: FAR re-extracted with background_amp equals work/extract", str(same))
        for bg in ("amp", "2d"):
            far, farv = spec[("FAR", "000", bg)]
            skym = np.mean([spec[("SKY", n, bg)][0] for n in FRAMES["SKY"]], axis=0)
            ag = T.airglow_rows(far, farv)
            for g in range(4):
                fib = f"F{E.FIBER_INDEX[arm].index(g) + 1}"
                ratio, chi2, no = band_level(far, farv, skym, tm, ag, g)
                add(arm, fib, f"FAR / SKY, {bg} background", ratio)
                add(arm, fib, f"chi2 / orders of the FAR band means about 0, {bg} background", f"{chi2:.1f} / {no}")
        sk_a = np.mean([spec[("SKY", n, "amp")][0] for n in FRAMES["SKY"]], axis=0)
        sk_2 = np.mean([spec[("SKY", n, "2d")][0] for n in FRAMES["SKY"]], axis=0)
        for g in range(4):
            num = den = 0.0
            for i in range(sk_a.shape[0]):
                ok = np.zeros(sk_a.shape[-1], bool)
                ok[2000:6000] = True
                ok &= ~tm[i, g] & np.isfinite(sk_a[i, g]) & np.isfinite(sk_2[i, g])
                if ok.sum() >= 500:
                    num += sk_2[i, g, ok].mean(); den += sk_a[i, g, ok].mean()
            add(arm, f"F{E.FIBER_INDEX[arm].index(g) + 1}", "SKY level, 2D / amp background (band means summed over orders)", float(num / den))
    with open(out_csv, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["arm", "fiber", "quantity", "value"])
        w_.writeheader()
        w_.writerows(out)
    for r in out:
        print(f"{r['arm']:4s} {r['fiber']:3s} {r['quantity']}: {r['value']}")


def es_level_change(work_parent, raw_dir, scratch, out_csv, tdir):
    """Compare B(DL - SKY), B(BL), the ES level at fixed f_E and the per-order E between the two backgrounds (step 4).

    Parameters
    ----------
    work_parent, raw_dir, scratch, out_csv : str
        See the module docstring. A 2D extraction already in scratch
        (<arm>_<frame>_2d.npz, from step 2 or an earlier run of this step) is
        reused; any other is made and saved there.
    tdir : str
        Folder with turnbull_es_<arm>.npz (TURNBULL_DIR of the module docstring).

    Returns
    -------
    None
        Writes the missing test extractions and out_csv, and prints the rows.
    """
    import turnbull_earthshine as T
    os.makedirs(scratch, exist_ok=True)
    os.chdir(work_parent)
    rows = E.frame_log()
    out = []

    def add(arm, fib, q, v):
        """Append one row to the output table.

        Parameters
        ----------
        arm, fib, q : str
            Arm key, fiber image and quantity.
        v : float or str
            Value; a float is written with 4 significant digits.

        Returns
        -------
        None
            Appends a dict to the enclosing list ``out``.
        """
        out.append(dict(arm=E.ARMS[arm], fiber=fib, quantity=q, value=f"{v:.4g}" if isinstance(v, float) else v))

    for arm in ("b", "r"):
        xc, order, slot, shifts, group = PX.slice_setup(arm)
        wave = E.wavecal(arm)["wave"]
        tm = T.telluric_mask(wave, arm)

        def spec_amp(name):
            """Return the order spectra of one frame as extracted by the pipeline (background_amp).

            Parameters
            ----------
            name : str
                Frame name, e.g. pepsib.20261130.003.

            Returns
            -------
            ndarray, shape (o, 4, n)
                Count rates of the orders E.ORDERS, with o the number of orders and n rows per order.
            """
            return np.load(os.path.join("work", "extract", name + ".npz"))["spec"][E.ORDERS].astype(np.float64)

        def spec_2d(name):
            """Return the order spectra of one frame extracted with background_2d, extracting it if needed.

            Parameters
            ----------
            name : str
                Frame name, e.g. pepsib.20261130.003.

            Returns
            -------
            ndarray, shape (o, 4, n)
                Count rates of the orders E.ORDERS.
            """
            p = os.path.join(scratch, f"{arm}_{name.rsplit('.', 1)[1]}_2d.npz")
            if not os.path.exists(p):
                PX.background_amp = background_2d
                try:
                    d2 = PX.extract(os.path.join(raw_dir, name + ".fits.gz"), arm, xc, order, slot, shifts, group)
                finally:
                    PX.background_amp = _ORIG_BG
                np.savez(p, spec=d2["spec"], spec_var=d2["spec_var"])
            return np.load(p)["spec"][E.ORDERS].astype(np.float64)

        def of(target):
            """Return the frame-log rows of one target class in this arm, in time order.

            Parameters
            ----------
            target : str
                "BL", "DL", "SKY" or "FAR".

            Returns
            -------
            list of dict
                Frame-log rows (es_common.frame_log).
            """
            return sorted([r for r in rows if r["arm_key"] == arm and r["target"] == target], key=lambda r: r["mjd"])

        zf = np.load(os.path.join("work", "extract", of("FAR")[0]["name"] + ".npz"))
        ag = T.airglow_rows(zf["spec"][E.ORDERS].astype(np.float64), zf["spec_var"][E.ORDERS].astype(np.float64))
        zt = np.load(os.path.join(tdir, f"turnbull_es_{arm}.npz"))
        f_fib, gs = np.asarray(zt["f_fiber"], float), [int(g) for g in zt["groups"]]
        sky_rows, dl_rows, bl_row = of("SKY"), of("DL"), of("BL")[0]
        ts = [r["mjd"] for r in sky_rows]
        load = {"amp": spec_amp, "2d": spec_2d}
        sky = {bg: [load[bg](r["name"]) for r in sky_rows] for bg in load}
        far = {bg: load[bg](of("FAR")[0]["name"]) for bg in load}
        sky_t = {bg: [E.interp_time(r["mjd"], ts, sky[bg], sky[bg])[0] for r in dl_rows] for bg in load}
        diff = {bg: [load[bg](r["name"]) - s for r, s in zip(dl_rows, sky_t[bg])] for bg in load}
        skf = {bg: [s - far[bg] for s in sky_t[bg]] for bg in load}
        bl = {bg: load[bg](bl_row["name"]) for bg in load}
        stack = np.array([*diff["amp"], *diff["2d"], *skf["amp"], *skf["2d"], bl["amp"], bl["2d"]])
        nord = stack.shape[1]
        e_ord = {bg: np.full((4, nord), np.nan) for bg in load}     # per fiber group and order: band mean of E
        for g in range(4):
            fib = f"F{E.FIBER_INDEX[arm].index(g) + 1}"
            D = {bg: np.full(nord, np.nan) for bg in load}            # band means of DL - SKY, mean of the DL frames
            S = {bg: np.full(nord, np.nan) for bg in load}            # band means of SKY - FAR, mean of the DL frames
            Bb = {bg: 0.0 for bg in load}
            for i in range(nord):
                ok = np.zeros(stack.shape[-1], bool)
                ok[2000:6000] = True
                ok &= ~tm[i, g] & ~ag[i, g] & np.all(np.isfinite(stack[:, i, g]), axis=0)
                if ok.sum() >= 500:
                    for bg in load:
                        D[bg][i] = np.mean([d[i, g, ok].mean() for d in diff[bg]])
                        S[bg][i] = np.mean([s[i, g, ok].mean() for s in skf[bg]])
                        Bb[bg] += bl[bg][i, g, ok].mean()
            use = np.isfinite(D["amp"])
            BD = {bg: D[bg][use].sum() for bg in load}
            BS = {bg: S[bg][use].sum() for bg in load}
            one_minus_fe = (f_fib[g] - 1.0) * BS["amp"] / BD["amp"]       # 1 - f_E that gives the adopted f with these band means
            f_bg = {bg: 1.0 + one_minus_fe * BD[bg] / BS[bg] for bg in load}
            for bg in load:
                e_ord[bg][g] = D[bg] - (f_bg[bg] - 1.0) * S[bg]
            r_d, r_b = BD["2d"] / BD["amp"], Bb["2d"] / Bb["amp"]
            add(arm, fib, f"B(DL - SKY), 2D / amp background (mean of {len(dl_rows)} DL frames)", float(r_d))
            add(arm, fib, f"B(BL) of {bl_row['name'].rsplit('.', 1)[1]}, 2D / amp background", float(r_b))
            add(arm, fib, "ES level at fixed f_E, 2D / amp background", float(r_d / r_b))
            add(arm, fib, "f, amp / 2D background (at fixed f_E)", f"{f_bg['amp']:.4f} / {f_bg['2d']:.4f}")
            add(arm, fib, "check: B(E) / (f_E B(DL - SKY)), amp / 2D", f"{e_ord['amp'][g][use].sum() / ((1 - one_minus_fe) * BD['amp']):.6f} / "
                f"{e_ord['2d'][g][use].sum() / ((1 - one_minus_fe) * BD['2d']):.6f}")
            q = np.percentile(D["2d"][use] / D["amp"][use], [0, 50, 100])
            add(arm, fib, f"B(DL - SKY), 2D / amp, per order: min / median / max over {use.sum()} orders",
                f"{q[0]:.4f} / {q[1]:.4f} / {q[2]:.4f}")
        lab = "+".join(f"F{E.FIBER_INDEX[arm].index(g) + 1}" for g in gs)
        e_sum = {bg: np.sum([e_ord[bg][g] for g in gs], axis=0) for bg in load}
        ok = np.isfinite(e_sum["amp"]) & np.isfinite(e_sum["2d"])
        rat = e_sum["2d"][ok] / e_sum["amp"][ok]
        q = np.percentile(rat, [0, 50, 100])
        add(arm, lab, f"E per order (band means), 2D / amp background, at fixed f_E: min / median / max over {ok.sum()} orders",
            f"{q[0]:.4f} / {q[1]:.4f} / {q[2]:.4f}")
        m_ord = np.asarray(E.wavecal(arm)["m"])
        e_rel = e_sum["amp"][ok] / np.median(e_sum["amp"][ok])
        add(arm, lab, "per order m: E with amp background / its median over orders, and E 2D / amp",
            "; ".join(f"{int(m)}: {a:.2f}, {r:.3f}" for m, a, r in zip(m_ord[ok], e_rel, rat)))
        # smoothness of ES over the orders: the earthshine's reflectance varies smoothly with wavelength
        lev = {int(r["order_m"]): (float(r["lambda_A"]), float(r["es_bl_adopted"]))
               for r in csv.DictReader(open(os.path.join(tdir, "turnbull_level.csv"))) if r["arm"] == E.ARMS[arm]}
        sel = [k for k, m in enumerate(m_ord[ok]) if int(m) in lev]
        lam = np.array([lev[int(m_ord[ok][k])][0] for k in sel])
        es_amp = np.array([lev[int(m_ord[ok][k])][1] for k in sel])
        r_bl = np.mean([float(o["value"]) for o in out if o["arm"] == E.ARMS[arm] and o["fiber"] in lab.split("+")
                        and o["quantity"].startswith("B(BL)")])
        es_2d = es_amp * rat[sel] / r_bl
        for bg, es_o in (("amp", es_amp), ("2D", es_2d)):
            good = es_o > 0
            c = np.polyfit(lam[good], np.log(es_o[good]), 1)
            rms = float(np.std(np.log(es_o[good]) - np.polyval(c, lam[good]), ddof=2))
            add(arm, lab, f"ES per order (turnbull_level.csv es_bl_adopted, scaled for 2D): rms of ln ES about a line in wavelength, "
                f"{bg} background ({good.sum()} orders with ES > 0)", rms)
        add(arm, lab, "E summed over orders, 2D / amp background, at fixed f_E", float(e_sum["2d"][ok].sum() / e_sum["amp"][ok].sum()))
    with open(out_csv, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["arm", "fiber", "quantity", "value"])
        w_.writeheader()
        w_.writerows(out)
    for r in out:
        print(f"{r['arm']:4s} {r['fiber']:3s} {r['quantity']}: {r['value']}")


if __name__ == "__main__":
    if len(sys.argv) > 5 and sys.argv[5] == "es":
        es_level_change(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[6])
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
