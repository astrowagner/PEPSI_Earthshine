#!/usr/bin/env python3
"""Register the wavelength solutions of fibers F1, F3 and F4 to F2 with the bright-limb spectra.

Some ThAr solutions (wavecal_echelle.py) are poorly constrained. Those copied
from another fiber with a constant row lag (flag 2: nine F4 orders in CD6 and
one in CD3) miss the dispersion difference between the fibers and are about
+-25 km/s off at t = +-0.9, and the F4 solutions of most other orders
drift away from F2 toward the high-row end, by up to ~30 km/s at the last
row. All
four fibers see the same solar and telluric spectrum in the BL frames, so
the mean BL spectrum of each group is cross-correlated with F2's in segments
of SEG rows every STEP rows of that group's own rows (R0 to R1). Both
spectra are normalized by a running continuum (90th percentile over 301 rows,
smoothed over 301 rows) and clipped at 1.2; they are not divided by the
blaze, whose F1 group is noisy and partly undefined (the division lowered
the peak correlations of every group). The segment of the group is sampled
on a log-wavelength grid of step 0.1 km/s, F2 is resampled on that grid
shifted by -v, and the normalized correlation is computed for v over +-VMAX
km/s in steps of 0.5 km/s, then in steps of 0.05 km/s within 2 km/s of the
best one; a parabola fitted by least squares to the correlation within
1.5 km/s of its maximum gives the offset (a three-point parabola could jump
between the two tops of a split peak from one pass to the next). v is the
logarithmic offset: a feature at wavelength lambda in F2 lies at
lambda exp(v/c) in the group.

Segments whose peak correlation exceeds CC_MIN are fitted with a cubic in
t = (row - 4050)/4050 of the group's rows (three passes of clipping at
max(3 sigma, floor)). The ThAr solutions are cubics in t as well, so the
offset between two of them is a cubic and the registered solution,
ln(lambda) = ln(lambda_ThAr) - v(t)/c, stays one: es_common.wavecal()
subtracts the fitted coefficients, divided by c, from the ThAr
coefficients. Where v(t) is steep it changes by a few km/s within a
segment, and the measured offset then belongs to the line-weighted rather
than the geometric center of the segment, so the measurement is repeated
with the fitted cubic applied and the cubic fitted to the residual offsets
is added, until it changes by less than CONVERGE km/s over the rows covered
by the used segments (at most MAX_ITER passes; clipping floor 0.5 km/s in
the first pass and 0.1 km/s in the second; from the third pass on the
segments used in the second are kept, so that segments moving in and out of
the clipping do not keep the fit from settling). F2 keeps its ThAr
solution, so the absolute scale stays tied to the ThAr lamp.

With --apply the same measurement is made once with a registration already
applied, which checks it: on the frames used to fit it the residual offsets
show the fit scatter, and on other frames (other BL visits, or the DL and
SKY frames, which see the same solar spectrum at lower S/N) they test it.

Usage
-----
python3 wavecal_register.py ARM [--target BL] [--visits 1,2] [--apply FILE] [--out FILE] [--plot FILE]

Parameters
----------
ARM : str
    "r" or "b".
--target : str, default "BL"
    Frames to measure: "BL", "DL" or "SKY".
--visits : str, optional
    Comma-separated visit numbers of the target to use (default: all), e.g.
    "1,2" to fit on half of the BL frames and check on "3,4".
--apply : str, optional
    Registration file to apply before measuring ("default" for
    work/wavecal_register_<arm>.npz). Without it the offsets are measured
    against the ThAr solutions alone and a registration file is written.
--out : str, optional
    Output file. Default work/wavecal_register_<arm>.npz without --apply;
    required with --apply.
--plot : str, optional
    QA plot. Default work/qa/wavecal_register_<arm>.png without --apply;
    none with --apply unless given.

Returns
-------
None
    Writes OUT with ``kind`` ("registration" without --apply, "check" with
    it), ``arm``, ``target``, ``visits``, ``ref_group`` (group of F2),
    ``thar_coef`` (shape (15, 4, 4); ThAr coefficients the offsets were
    measured against; es_common.wavecal() refuses a registration whose
    thar_coef differ from work/wavecal_<arm>.npz), ``applied`` (the file
    given with --apply, "" without), ``n_iter`` (passes made), ``v_coef``
    (shape (15, 4, 4); np.polyval coefficients of v in km/s versus t: the
    registration, or with --apply the cubic fitted to the residual offsets;
    zeros for F2 and unfitted groups), ``registered`` (bool, shape (15, 4);
    groups with a fitted v), ``seg_t``, ``seg_v``, ``seg_cc`` and
    ``seg_used`` (shape (15, 4, k) for k segments; segment center t in the
    group's rows, offset from F2 in km/s relative to the input solutions
    (ThAr alone, or with the --apply registration), peak correlation of the
    last pass, used in the last fit; NaN or False where not measured),
    ``rms_kms`` and ``n_used`` (shape (15, 4); scatter of the used segments
    about v(t), and their number); writes PLOT (offsets and v(t) for every
    order); prints the change of each pass, one line per order with v at
    t = -0.9, 0 and +0.9 (rows 405, 4050 and 7695), the scatter and the
    number of segments used, and a summary per fiber.
"""
import argparse
import os
import sys
import numpy as np
from scipy.ndimage import percentile_filter, uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

C_KMS = E.C_KMS
SEG, STEP, R0, R1 = 400, 200, 150, 7950      # segment length, step and row range (rows of the measured group)
EDGE = 20                                     # reference rows kept clear of the window shifted by +-VMAX
VMAX = 60.0                                   # km/s, half range of the coarse search
CC_MIN = 0.7                                  # minimum peak correlation of a usable segment
DEG = 3                                       # degree of v(t), the degree of the ThAr solutions
MAX_ITER, CONVERGE = 6, 0.01                  # passes; stop when v(t) changes by less than CONVERGE km/s
T_REPORT = (-0.9, 0.0, 0.9)                   # t of the printed offsets
T_DENSE = np.linspace(-1.0, 1.0, 81)          # t grid for the change and maximum of v(t)


def normalize(flux):
    """Return a spectrum divided by its running continuum, clipped at 1.2.

    Parameters
    ----------
    flux : ndarray, shape (n,)
        Count rate of one order and group; n = 8100 rows.

    Returns
    -------
    ndarray, shape (n,)
        flux divided by its 90th percentile over 301 rows, smoothed over 301
        rows, and clipped at 1.2 (cosmic-ray hits); NaN where flux is not
        finite.
    """
    fill = np.where(np.isfinite(flux), flux, np.nanmedian(flux))
    cont = uniform_filter1d(percentile_filter(fill, 90, size=301, mode="nearest"), 301, mode="nearest")
    return np.minimum(flux / cont, 1.2)


def xcorr(wb, fb, wa, fa, lo, hi):
    """Return the logarithmic velocity offset of spectrum b from the reference a over one window of b.

    Parameters
    ----------
    wb, fb : ndarray, shape (n,)
        Wavelengths (increasing, A) and normalized flux of the measured group.
    wa, fa : ndarray, shape (n,)
        The same for the reference (F2).
    lo, hi : float
        Window of b (A).

    Returns
    -------
    v : float
        Offset in km/s: a feature at wavelength lambda in a lies at
        lambda exp(v/c) in b.
    cc : float
        Peak normalized correlation.
    """
    grid = np.exp(np.arange(np.log(lo), np.log(hi), 0.1 / C_KMS))
    b = np.interp(grid, wb, fb)

    def corr(v):
        """Return the correlation of b with a shifted by v.

        Parameters
        ----------
        v : float
            Trial offset, km/s.

        Returns
        -------
        float
            Normalized correlation over the samples finite in both; -1 if
            fewer than half are finite.
        """
        a = np.interp(grid * np.exp(-v / C_KMS), wa, fa)
        k = np.isfinite(a) & np.isfinite(b)
        if k.sum() < grid.size // 2:
            return -1.0
        aa = a[k] - a[k].mean()
        bb = b[k] - b[k].mean()
        return float(np.sum(aa * bb) / np.sqrt(np.sum(aa ** 2) * np.sum(bb ** 2)))

    coarse = np.arange(-VMAX, VMAX + 1e-9, 0.5)
    v0 = coarse[int(np.argmax([corr(v) for v in coarse]))]
    fine = np.arange(v0 - 2.0, v0 + 2.0 + 1e-9, 0.05)
    c1 = np.array([corr(v) for v in fine])
    i = int(np.argmax(c1))
    k = np.abs(fine - fine[i]) <= 1.5 + 1e-9
    a2, a1, _ = np.polyfit(fine[k] - fine[i], c1[k], 2)
    dv = -a1 / (2 * a2) if a2 < 0 else 0.0
    return float(fine[i] + (dv if abs(dv) <= 1.5 else 0.0)), float(c1.max())


def mean_spectrum(arm, target, visits):
    """Return the normalized mean spectrum of the selected visits of one target.

    Parameters
    ----------
    arm : str
        "r" or "b".
    target : str
        "BL", "DL" or "SKY".
    visits : list of int or None
        Visits to average; None for all.

    Returns
    -------
    norm : ndarray, shape (15, 4, n)
        normalize() of the mean count rate of every order and group.
    used : list of int
        Visit numbers averaged.
    """
    vis = [v for v in E.visits(E.frame_log(), arm, target) if visits is None or v["visit"] in visits]
    if not vis:
        sys.exit(f"no {target} visits {visits} in arm {arm}")
    spec = np.mean([v["flux"] for v in vis], axis=0)
    norm = np.array([[normalize(spec[o, g]) for g in range(spec.shape[1])] for o in range(spec.shape[0])])
    return norm, [v["visit"] for v in vis]


def segments(norm, wave, ref):
    """Measure the segment offsets of every group from the reference group.

    Parameters
    ----------
    norm : ndarray, shape (o, g, n)
        Normalized spectra (mean_spectrum()).
    wave : ndarray, shape (o, g, n)
        Wavelengths (A) of every row.
    ref : int
        Reference group (F2).

    Returns
    -------
    seg_t, seg_v, seg_cc : ndarray, shape (o, g, k)
        Segment centers (t, rows of the group), offsets (km/s; xcorr()) and
        peak correlations for k segments; NaN for the reference group and
        where the reference does not cover the window shifted by +-VMAX.
    """
    starts = np.arange(R0, R1 - SEG + 1, STEP)
    no, ng = wave.shape[:2]
    seg_t, seg_v, seg_cc = (np.full((no, ng, len(starts)), np.nan) for _ in range(3))
    for o in range(no):
        wa, fa = wave[o, ref], norm[o, ref]
        for g in range(ng):
            if g == ref:
                continue
            wb, fb = wave[o, g], norm[o, g]
            for j, s in enumerate(starts):
                lo, hi = wb[s], wb[s + SEG - 1]
                seg_t[o, g, j] = (s + (SEG - 1) / 2 - E.Y0) / E.Y0
                if lo * np.exp(-VMAX / C_KMS) < wa[EDGE] or hi * np.exp(VMAX / C_KMS) > wa[-1 - EDGE]:
                    continue
                seg_v[o, g, j], seg_cc[o, g, j] = xcorr(wb, fb, wa, fa, lo, hi)
    return seg_t, seg_v, seg_cc


def fit(t, v, cc, floor, mask=None):
    """Fit the offsets of one order and group with a cubic in t, clipping outliers.

    Parameters
    ----------
    t, v, cc : ndarray, shape (k,)
        Segment centers (t), offsets (km/s) and peak correlations; NaN where
        not measured.
    floor : float
        Smallest clipping threshold, km/s.
    mask : ndarray of bool, shape (k,), optional
        Segments to use without clipping (those of an earlier pass); the
        usability cuts below still apply.

    Returns
    -------
    coef : ndarray, shape (DEG + 1,) or None
        np.polyval coefficients of v(t); None if fewer than DEG + 3 segments
        survive.
    used : ndarray of bool, shape (k,)
        Segments used in the final fit: finite, cc > CC_MIN, |v| < VMAX - 1,
        and either in mask or within max(3 sigma, floor) of the fit after
        three passes (sigma from the median absolute deviation).
    rms : float
        Standard deviation of the used segments about the fit (km/s); NaN if
        coef is None.
    """
    used = np.isfinite(v) & (np.nan_to_num(cc, nan=-1) > CC_MIN) & (np.abs(np.nan_to_num(v, nan=99)) < VMAX - 1)
    if mask is not None:
        used = used & mask
        if used.sum() < DEG + 3:
            return None, used, np.nan
        cf = np.polyfit(t[used], v[used], DEG)
        return cf, used, float(np.std(v[used] - np.polyval(cf, t[used])))
    for _ in range(3):
        if used.sum() < DEG + 3:
            return None, used, np.nan
        cf = np.polyfit(t[used], v[used], DEG)
        res = np.where(np.isfinite(v), v - np.polyval(cf, t), np.inf)
        sig = 1.4826 * np.median(np.abs(res[used]))
        used = used & (np.abs(res) < max(3 * sig, floor))
    if used.sum() < DEG + 3:
        return None, used, np.nan
    cf = np.polyfit(t[used], v[used], DEG)
    return cf, used, float(np.std(v[used] - np.polyval(cf, t[used])))


def plot(arm, m, res, path, title):
    """Plot the segment offsets and v(t) of every order.

    Parameters
    ----------
    arm : str
        "r" or "b".
    m : ndarray, shape (15,)
        Echelle order numbers.
    res : dict
        ``seg_t``, ``seg_v``, ``seg_used``, ``v_coef`` and ``registered``
        as stored by main().
    path : str
        Output PNG.
    title : str
        Figure title.

    Returns
    -------
    None
        Writes path: 15 panels (one per order), offset from F2 in km/s versus
        detector row of the group for F1, F3 and F4 (filled: used in the
        last fit; open: rejected), with v(t).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    cols = {k: colormaps["viridis"](x) for k, x in ((0, 0.0), (2, 0.45), (3, 0.85))}
    fig, axs = plt.subplots(3, 5, figsize=(17, 9.5), sharex=True)
    tt = np.linspace(-1, 1, 200)
    for o, ax in enumerate(axs.flat):
        lims = [0.0]
        for k in (0, 2, 3):
            g = E.FIBER_INDEX[arm][k]
            t, v, u = res["seg_t"][o, g], res["seg_v"][o, g], res["seg_used"][o, g]
            rows = t * E.Y0 + E.Y0
            ax.plot(rows[u], v[u], "o", ms=3.5, color=cols[k], label=f"F{k + 1}")
            ax.plot(rows[~u], v[~u], "o", ms=3.5, mfc="none", color=cols[k])
            if res["registered"][o, g]:
                ax.plot(tt * E.Y0 + E.Y0, np.polyval(res["v_coef"][o, g], tt), "-", lw=1, color=cols[k])
                lims.append(np.max(np.abs(np.polyval(res["v_coef"][o, g], tt))))
            if u.any():
                lims.append(np.max(np.abs(v[u])))
        lim = 1.15 * max(max(lims), 0.2)
        ax.set_ylim(-lim, lim)          # rejected segments may fall outside
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_title(f"m = {m[o]}", fontsize=10)
        if o % 5 == 0:
            ax.set_ylabel("Offset From F2 (km/s)")
        if o >= 10:
            ax.set_xlabel("Detector Row")
        if o == 0:
            ax.legend(fontsize=8, loc="best")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    """Measure, fit and store the offsets of one arm; see the module docstring.

    Parameters
    ----------
    argv : list of str or None, default None
        Command-line arguments; None for sys.argv[1:].
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("arm", choices=("r", "b"))
    p.add_argument("--target", default="BL", choices=("BL", "DL", "SKY"))
    p.add_argument("--visits", default=None)
    p.add_argument("--apply", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--plot", default=None)
    a = p.parse_args(argv)
    arm = a.arm
    visits = [int(x) for x in a.visits.split(",")] if a.visits else None
    apply = False if a.apply is None else (f"{E.ROOT}/work/wavecal_register_{arm}.npz" if a.apply == "default" else a.apply)
    if apply and not a.out:
        sys.exit("--out is required with --apply")
    out = a.out or f"{E.ROOT}/work/wavecal_register_{arm}.npz"
    plot_path = a.plot or (None if apply else f"{E.ROOT}/work/qa/wavecal_register_{arm}.png")

    norm, vis = mean_spectrum(arm, a.target, visits)
    wc = E.wavecal(arm, register=apply)
    ref = E.FIBER_INDEX[arm][1]
    no, ng = norm.shape[:2]
    others = [E.FIBER_INDEX[arm][k] for k in (0, 2, 3)]
    what = "residual offset" if apply else "offset"
    print(f"{E.ARMS[arm]} {a.target} visits {vis}: {what} from F2" + (f", registration {apply} applied" if apply else ""),
          flush=True)
    v_tot = np.zeros((no, ng, DEG + 1))      # accumulated v(t) applied before the current pass
    reg = np.zeros((no, ng), bool)
    for it in range(1 if apply else MAX_ITER):
        seg_t, seg_v, seg_cc = segments(norm, E.wave_from_coef(wc["coef"] - v_tot / C_KMS), ref)
        dv = np.zeros_like(v_tot)
        prev_used = used if it >= 2 else None       # keep the second pass's segments from the third pass on
        used = np.zeros(seg_v.shape, bool)
        rms = np.full((no, ng), np.nan)
        n_used = np.zeros((no, ng), int)
        for o in range(no):
            for g in others:
                cf, u, r = fit(seg_t[o, g], seg_v[o, g], seg_cc[o, g], 0.5 if it == 0 and not apply else 0.1,
                               None if prev_used is None else prev_used[o, g])
                used[o, g] = u
                if cf is None:
                    if reg[o, g]:
                        print(f"  warning: m={wc['m'][o]} F{E.FIBER_INDEX[arm].index(g) + 1} not refitted in pass {it + 1}")
                    continue
                if it > 0 and not reg[o, g]:
                    continue                 # only groups fitted in the first pass are registered
                dv[o, g], rms[o, g], n_used[o, g] = cf, r, int(u.sum())
                if it == 0:
                    reg[o, g] = True
        seg_v = seg_v + np.array([[np.polyval(v_tot[o, g], seg_t[o, g]) for g in range(ng)] for o in range(no)])
        v_tot = v_tot + dv
        change_all = max(np.max(np.abs(np.polyval(dv[o, g], T_DENSE))) for o in range(no) for g in others)
        change = max((np.max(np.abs(np.polyval(dv[o, g], T_DENSE[(T_DENSE >= seg_t[o, g][used[o, g]].min())
                                                                  & (T_DENSE <= seg_t[o, g][used[o, g]].max())])), initial=0.0)
                      for o in range(no) for g in others if used[o, g].any()), default=0.0)
        if not apply:
            print(f"  pass {it + 1}: largest change of v(t) {change:.3f} km/s over the rows of the used segments, "
                  f"{change_all:.3f} km/s over rows 0-8100", flush=True)
            if it >= 2 and change < CONVERGE:
                break
            if it == MAX_ITER - 1:
                print(f"  not converged to {CONVERGE} km/s after {MAX_ITER} passes")
    n_iter = it + 1
    print(f"  v(t) in km/s at t = " + ", ".join(f"{t:+.1f}" for t in T_REPORT) + " (scatter of the segments about v(t), segments used)")
    for o in range(no):
        if wc["flag"][o, ref] != 0:
            print(f"  warning: F2 ThAr solution of m={wc['m'][o]} has flag {wc['flag'][o, ref]}")
        line = []
        for k, g in zip((1, 3, 4), others):
            if not reg[o, g]:
                line.append(f"F{k} not fitted ({int(used[o, g].sum())} seg)")
                continue
            line.append(f"F{k} " + " ".join(f"{np.polyval(v_tot[o, g], t):+6.2f}" for t in T_REPORT)
                        + f" ({rms[o, g]:.3f}, {n_used[o, g]})")
        print(f"  m={wc['m'][o]:3d} flag F1-F4 {''.join(str(wc['flag'][o, g]) for g in E.FIBER_INDEX[arm])}: "
              + " | ".join(line), flush=True)
    for k, g in zip((1, 3, 4), others):
        resid = (seg_v[:, g] - np.array([np.polyval(v_tot[o, g], seg_t[o, g]) for o in range(no)]))[used[:, g]]
        vv = seg_v[:, g][used[:, g]]
        mx = max((np.max(np.abs(np.polyval(v_tot[o, g], T_DENSE))) for o in range(no) if reg[o, g]), default=np.nan)
        print(f"  F{k}: {int(reg[:, g].sum())}/{no} orders fitted; used segments: median {what} {np.median(vv):+.3f} km/s, "
              f"rms {np.std(vv):.3f} km/s, rms about v(t) {np.std(resid):.3f} km/s; max |v(t)| over rows 0-8100 {mx:.2f} km/s")
    np.savez(out, kind="check" if apply else "registration", arm=arm, target=a.target, visits=np.array(vis),
             ref_group=ref, thar_coef=wc["coef_thar"], applied=apply or "", n_iter=n_iter, v_coef=v_tot,
             registered=reg, seg_t=seg_t, seg_v=seg_v, seg_cc=seg_cc, seg_used=used, rms_kms=rms, n_used=n_used)
    print(f"wrote {out}")
    if plot_path:
        title = (f"{E.ARMS[arm]} Arm: {'Residual ' if apply else ''}Offsets of F1, F3 and F4 From F2 "
                 f"({a.target} Visits {','.join(str(v) for v in vis)}"
                 f"{', Registration Applied' if apply else ', ThAr Solutions'})")
        plot(arm, wc["m"], dict(seg_t=seg_t, seg_v=seg_v, seg_used=used, v_coef=v_tot, registered=reg), plot_path, title)
        print(f"wrote {plot_path}")


if __name__ == "__main__":
    main()
