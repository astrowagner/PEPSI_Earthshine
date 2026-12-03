#!/usr/bin/env python3
"""Velocity table of the draft for the Turnbull-method reduction (target fibers F2 and F3).

Writes tab_velocities.tex with: the stacked template-fit velocities against
BL(t) of SKY, DL, DL - SKY and the earthshine spectrum E for fibers F2 and F3
(fig_velocity_shift_peaks.csv of paper_turnbull_figs.py: chi^2 curves summed
over orders, fibers and frames; vertex and error as in velocity_global.py),
the earthshine fraction f_E of DL - SKY and the scattering factor f for F2
and F3 (turnbull_f.csv of turnbull_earthshine.py), the BL visits against the
first visit (velocity_table.csv of measure_velocities.py, all fibers
combined) and the absolute BL velocities from the atlas fits
(atlas_velocities.csv of solar_atlas_fit.py), as paper_tables.py does.

Usage
-----
python3 paper_tables_turnbull.py PRODDIR TURNBULL_DIR FIGDIR OUT_TEX

Parameters
----------
PRODDIR : str
    Product folder of the reduction (reduced_local/), with velocity_table.csv
    and atlas_velocities.csv.
TURNBULL_DIR : str
    Folder with turnbull_f.csv.
FIGDIR : str
    Folder with fig_velocity_shift_peaks.csv (paper_turnbull_figs.py).
OUT_TEX : str
    Output table.

Returns
-------
None
    Writes OUT_TEX.
"""
import csv
import os
import sys
import numpy as np


def main(prod, tdir, figdir, out):
    """Write the table; see the module docstring.

    Parameters
    ----------
    prod, tdir, figdir : str
        Input folders.
    out : str
        Output .tex file.
    """
    vt = list(csv.DictReader(open(os.path.join(prod, "velocity_table.csv"))))
    av = list(csv.DictReader(open(os.path.join(prod, "atlas_velocities.csv"))))
    pk = list(csv.DictReader(open(os.path.join(figdir, "fig_velocity_shift_peaks.csv"))))
    tf = list(csv.DictReader(open(os.path.join(tdir, "turnbull_f.csv"))))

    def stack(arm, panel):
        """Return the stacked velocity of one figure panel as a LaTeX string and its model.

        Parameters
        ----------
        arm : str
            "Blue" or "Red".
        panel : str
            Panel title in fig_velocity_shift_peaks.csv.

        Returns
        -------
        tuple of str
            ('$v \\pm e$', mean model over the frames or '').
        """
        rs = [r for r in pk if r["arm"] == arm and r["panel"] == panel]
        mods = [float(r["model_ms"]) for r in rs if r["model_ms"] not in ("", "nan")]
        mod = f"{np.mean(mods):.1f}" if mods and np.all(np.isfinite(mods)) else ""
        return f"${float(rs[0]['stack_ms']):.1f} \\pm {float(rs[0]['stack_err_ms']):.1f}$", mod

    def fib(arm, fiber, key, nd):
        """Return f_E or f of one fiber image (all frames) as a LaTeX string.

        Parameters
        ----------
        arm : str
            "Blue" or "Red".
        fiber : str
            "F2" or "F3".
        key : str
            "f_E" or "f".
        nd : int
            Decimals.

        Returns
        -------
        str
            '$x \\pm e$'.
        """
        r = [x for x in tf if x["arm"] == arm and x["fiber"] == fiber and x["what"] == "all frames"][0]
        return f"${float(r[key]):.{nd}f} \\pm {float(r[key + '_err']):.{nd}f}$"

    lines = [r"\begin{deluxetable*}{llrrrr}",
             r"\tablecaption{Velocity measurements (m\,s$^{-1}$; LBT frame; positive = redshift) and scattered-light parameters.\label{tab:velocities}}",
             r"\tablehead{\colhead{Quantity} & \colhead{Data} & \colhead{Blue} & \colhead{Red} & \colhead{Model} & \colhead{Note}}",
             r"\startdata"]
    for panel, label, data in (("SKY vs. BL(t)", "SKY vs.\\ BL($t$)", "stack, 3 frames"), ("DL vs. BL(t)", "DL vs.\\ BL($t$)", "stack, 5 frames"),
                               ("DL - SKY vs. BL(t)", "DL $-$ SKY vs.\\ BL($t$)", "stack, 5 frames"),
                               ("Earthshine E vs. BL(t)", "Earthshine $E$ vs.\\ BL($t$)", "stack, 5 frames")):
        b, mb = stack("Blue", panel); r, _ = stack("Red", panel)
        mtxt = f"{float(mb):.1f}" if mb and panel != "DL vs. BL(t)" else ("0.0" if panel.startswith("SKY") else "\\nodata")
        lines.append(f"{label} & {data} & {b} & {r} & {mtxt} & $\\chi^2$ stack, F2+F3 \\\\")
    for fiber in ("F2", "F3"):
        lines.append(f"$f_E$, {fiber} (dimensionless) & DL $-$ SKY & {fib('Blue', fiber, 'f_E', 3)} & {fib('Red', fiber, 'f_E', 3)} & "
                     f"\\nodata & Eq.~(\\ref{{eq:fE}}) \\\\")
    for fiber in ("F2", "F3"):
        lines.append(f"$f$, {fiber} (dimensionless) & SKY, FAR & {fib('Blue', fiber, 'f', 4)} & {fib('Red', fiber, 'f', 4)} & "
                     f"1.10 & Eq.~(\\ref{{eq:fscale}}); model: T06 \\\\")
    for k, lab in enumerate(("visit 2", "visit 3", "visit 4")):
        vals = {}
        for arm in ("Blue", "Red"):
            rs = [x for x in vt if x["arm"] == arm and x["kind"] == "BL visit vs BL visit 1"]
            vals[arm] = (f"${float(rs[k]['measured_ms']):.1f} \\pm {float(rs[k]['err_ms']):.1f}$", rs[k]["expected_model_ms"])
        lines.append(f"BL {lab} vs.\\ visit 1 & BL & {vals['Blue'][0]} & {vals['Red'][0]} & {float(vals['Blue'][1]):.1f} & "
                     f"template = BL visit 1 \\\\")
    for arm_label, key in (("IAG", "iag"), ("Kurucz 2005", "kurucz")):
        o = {}
        for arm in ("Blue", "Red"):
            rs = [x for x in av if x["arm"] == arm and x["kind"] == "BL"]
            d = np.array([float(x[f"v_{key}_minus_model_ms"]) for x in rs]); e = np.array([float(x[f"err_{key}_ms"]) for x in rs])
            o[arm] = f"${d.mean():.0f}$ (${d.min():.0f}$ to ${d.max():.0f}$)"; o[arm + "e"] = f"{e.mean():.0f}"
        lines.append(f"BL absolute $-$ model ({arm_label}) & 4 BL visits & {o['Blue']} & {o['Red']} & 0 & "
                     f"per-visit errors $\\approx${o['Bluee']} / {o['Rede']} \\\\")
    lines[-1] = lines[-1].rstrip("\\ ")
    lines += [r"\enddata",
              r"\tablecomments{Model = program velocity model (Section~\ref{sec:model}); for DL $-$ SKY and $E$ it is "
              r"$\langle v_{\rm DL} - v_{\rm BL}\rangle$ over the DL frames. The stacks sum the $\chi^2$ curves over the 15 orders, the "
              r"target fibers F2 and F3 and the frames. $f$ is the scaling of the scattered moonlight from the SKY to the DL position "
              r"(Section~\ref{sec:turnbull}); T06 = \citet{Turnbull2006}. The BL visit offsets combine all four fibers. The Kurucz 2005 "
              r"atlas has the solar gravitational redshift removed, so its BL velocities are expected $\approx$636\,m\,s$^{-1}$ above the model.}",
              r"\end{deluxetable*}"]
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:5])
