#!/usr/bin/env python3
"""LaTeX tables for the draft manuscript, generated from the reduction products.

1. tab_obslog.tex: observing log (frame number, pointing, visit, start UT,
   exposure time, airmass, and the measured S/N per resolution element of
   fibers F1-F4 in both arms; frame_log.csv).
2. tab_velocities.tex: velocity results per arm: the BL-visit offsets against
   the first visit with the model expectation (velocity_table.csv), the
   stacked SKY, DL and DL - SKY offsets against BL(t) and f_E
   (velocity_global.csv), and the absolute BL velocities from the IAG and
   Kurucz atlases minus the model (atlas_velocities.csv).

Usage
-----
python3 paper_tables.py PRODUCTS OUTDIR

Parameters
----------
PRODUCTS : str
    Product folder (reduced_local).
OUTDIR : str
    Folder for the .tex tables (created if missing).

Returns
-------
None
    Writes OUTDIR/tab_obslog.tex and OUTDIR/tab_velocities.tex.
"""
import csv
import os
import sys
import numpy as np


def obslog(prod, out):
    """Write the observing-log table.

    Parameters
    ----------
    prod : str
        Product folder.
    out : str
        Output .tex file.
    """
    rows = list(csv.DictReader(open(os.path.join(prod, "frame_log.csv"))))
    red = {r["file"][16:19]: r for r in rows if r["arm"] == "Red"}
    blue = {r["file"][16:19]: r for r in rows if r["arm"] == "Blue"}
    lines = [r"\begin{deluxetable*}{clcccccc}",
             r"\tablecaption{Observing log of 2026 November 30 UT (identical frame numbers in both arms).\label{tab:obslog}}",
             r"\tablehead{\colhead{Frame} & \colhead{Pointing} & \colhead{Visit} & \colhead{Start (UT)} & "
             r"\colhead{$t_{\rm exp}$ (s)} & \colhead{Airmass} & \colhead{S/N Red (F1/F2/F3/F4)} & \colhead{S/N Blue (F1/F2/F3/F4)}}",
             r"\startdata"]
    for k in sorted(red):
        r, b = red[k], blue.get(k, {})
        sn_r = r["sn_measured"] if r["sn_measured"] and not r["sn_measured"].startswith("-") else "\\nodata"
        sn_b = b.get("sn_measured", "") if b.get("sn_measured", "") and not b.get("sn_measured", "").startswith("-") else "\\nodata"
        lines.append(f"{k} & {r['target']} & {r['visit']} & {r['start_ut'][11:19]} & {float(r['exptime_s']):.0f} & "
                     f"{float(r['airmass']):.3f} & {sn_r} & {sn_b} \\\\")
    lines[-1] = lines[-1].rstrip("\\ ")
    lines += [r"\enddata",
              r"\tablecomments{S/N is per resolution element (2.15 rows), median over orders of the residuals of the "
              r"template fits (measure\_velocities.py), per fiber image; the two frames of a BL visit share the visit value. The FAR frame (dark sky, telescope SX only) has no "
              r"measurable continuum. Pointings were assigned from the executed sequence because the header coordinates "
              r"are $\sim$150\arcsec\ from the planned dark-limb position.}",
              r"\end{deluxetable*}"]
    open(out, "w").write("\n".join(lines) + "\n")


def velocities(prod, out):
    """Write the velocity-results table.

    Parameters
    ----------
    prod : str
        Product folder.
    out : str
        Output .tex file.
    """
    vt = list(csv.DictReader(open(os.path.join(prod, "velocity_table.csv"))))
    vg = list(csv.DictReader(open(os.path.join(prod, "velocity_global.csv"))))
    av = list(csv.DictReader(open(os.path.join(prod, "atlas_velocities.csv"))))
    lines = [r"\begin{deluxetable*}{llrrrr}",
             r"\tablecaption{Velocity measurements (m\,s$^{-1}$; LBT frame; positive = redshift).\label{tab:velocities}}",
             r"\tablehead{\colhead{Quantity} & \colhead{Data} & \colhead{Blue} & \colhead{Red} & \colhead{Model} & \colhead{Note}}",
             r"\startdata"]

    def g(arm, kind, frames="all", nd=1):
        """Return a stacked velocity_global value as 'v $\\pm$ e'.

        Parameters
        ----------
        arm : str
            "Blue" or "Red".
        kind : str
            Measurement class.
        frames : str, default "all"
            Frames column.
        nd : int, default 1
            Number of decimals.

        Returns
        -------
        tuple
            (formatted string, model string).
        """
        for r in vg:
            if r["arm"] == arm and r["kind"] == kind and r["frames"] == frames:
                return f"${float(r['stacked_ms']):.{nd}f} \\pm {float(r['err_ms']):.{nd}f}$", r["model_ms"]
        return "\\nodata", ""

    for kind in ("SKY vs BL(t)", "DL vs BL(t)", "DL-SKY vs BL(t)"):
        b, mb = g("Blue", kind); r, mr = g("Red", kind)
        lines.append(f"{kind.replace('-', ' $-$ ').replace('vs', 'vs.')} & stack, 3--5 frames & {b} & {r} & "
                     f"{mb if mb else '\\nodata'} & $\\chi^2$ stack, F1--F3 \\\\")
    for r_ in ("all",):
        b, _ = g("Blue", "f_E = [v(DL-SKY) - v(SKY)] / model", nd=3); r, _ = g("Red", "f_E = [v(DL-SKY) - v(SKY)] / model", nd=3)
        lines.append(f"$f_E$ (dimensionless) & DL $-$ SKY & {b} & {r} & \\nodata & from the stacks \\\\")
    for k, (lab) in enumerate(("visit 2", "visit 3", "visit 4")):
        vals = {}
        for arm in ("Blue", "Red"):
            rs = [x for x in vt if x["arm"] == arm and x["kind"] == "BL visit vs BL visit 1"]
            if k < len(rs):
                vals[arm] = (f"${float(rs[k]['measured_ms']):.1f} \\pm {float(rs[k]['err_ms']):.1f}$", rs[k]["expected_model_ms"])
        lines.append(f"BL {lab} vs.\\ visit 1 & BL & {vals['Blue'][0]} & {vals['Red'][0]} & {float(vals['Blue'][1]):.1f} & template = BL visit 1 \\\\")
    for arm_label, key in (("IAG", "iag"), ("Kurucz 2005", "kurucz")):
        out_ = {}
        for arm in ("Blue", "Red"):
            rs = [x for x in av if x["arm"] == arm and x["kind"] == "BL"]
            d = np.array([float(x[f"v_{key}_minus_model_ms"]) for x in rs]); e = np.array([float(x[f"err_{key}_ms"]) for x in rs])
            out_[arm] = f"${d.mean():.0f}$ (${d.min():.0f}$ to ${d.max():.0f}$)"
            out_[arm + "e"] = f"{e.mean():.0f}"
        lines.append(f"BL absolute $-$ model ({arm_label}) & 4 BL visits & {out_['Blue']} & {out_['Red']} & 0 & "
                     f"per-visit errors $\\approx${out_['Bluee']} / {out_['Rede']} \\\\")
    lines[-1] = lines[-1].rstrip("\\ ")
    lines += [r"\enddata",
              r"\tablecomments{Model = program velocity model (Section~\ref{sec:model}); for DL $-$ SKY it is "
              r"$\langle v_{\rm DL} - v_{\rm BL}\rangle$ over the DL frames. The Kurucz 2005 atlas has the solar "
              r"gravitational redshift removed, so its BL velocities are expected $\approx$636\,m\,s$^{-1}$ above the model.}",
              r"\end{deluxetable*}"]
    open(out, "w").write("\n".join(lines) + "\n")


def main(prod, outdir):
    """Write both tables; see the module docstring.

    Parameters
    ----------
    prod : str
        Product folder.
    outdir : str
        Output folder (created if missing).
    """
    os.makedirs(outdir, exist_ok=True)
    obslog(prod, os.path.join(outdir, "tab_obslog.tex"))
    velocities(prod, os.path.join(outdir, "tab_velocities.tex"))
    print("wrote tables")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
