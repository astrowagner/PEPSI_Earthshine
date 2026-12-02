#!/usr/bin/env python3
"""Map the telluric absorption in one PEPSI arm from the airmass change between bright-limb visits.

The first BL visit (airmass ~1.26) and the last (airmass ~1.08) see the same
solar spectrum (shifted by only ~170 m/s) through different air columns, so
their ratio, continuum-normalized per order, keeps the telluric lines (deeper
in the first visit) and cancels most of the solar lines (the ~170 m/s solar
shift leaves small antisymmetric residuals). Plots the ratio for every order
of fiber group GROUP against vacuum wavelength and shades the telluric
windows adopted in es_common.TELLURIC, which were chosen by eye from this
plot; also writes them to OUTTXT.

Usage
-----
python3 qa_telluric_map.py ARM GROUP OUTPNG OUTTXT

Parameters
----------
ARM : str
    "r" or "b".
GROUP : int
    Fiber group used (0..3).
OUTPNG : str
    Output plot.
OUTTXT : str
    Output list of the adopted telluric windows (vacuum Angstrom, one
    "lo hi" pair per line).

Returns
-------
None
    Writes OUTPNG and OUTTXT and prints the windows.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import percentile_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import es_common as E  # noqa: E402

EDGE = 150


def main(arm, group, outpng, outtxt):
    """Build the map; see the module docstring.

    Parameters
    ----------
    arm : str
        "r" or "b".
    group : int
        Fiber group.
    outpng : str
        Output plot path.
    outtxt : str
        Output window list path.
    """
    rows = E.frame_log()
    bl = E.visits(rows, arm, "BL")
    wave = E.wavecal(arm)["wave"]
    a, b = bl[0]["flux"], bl[-1]["flux"]
    no = a.shape[0]
    fig, axs = plt.subplots(no, 1, figsize=(14, 1.6 * no), sharey=True)
    for i in range(no):
        r = a[i, group] / b[i, group]
        r[:EDGE] = np.nan; r[-EDGE:] = np.nan
        env = percentile_filter(np.nan_to_num(r, nan=np.nanmedian(r)), 90, size=601, mode="nearest")
        rn = r / env
        w = wave[i, group]
        low = np.zeros(w.size, bool)
        for lo, hi in E.TELLURIC[arm]:
            low |= (w >= lo) & (w <= hi)
        axs[i].plot(w, rn, lw=0.4, color="k")
        axs[i].fill_between(w, 0.9, 1.05, where=low, color=plt.get_cmap("viridis")(0.6), alpha=0.3, lw=0)
        axs[i].set_ylim(0.9, 1.03)
        axs[i].text(0.005, 0.1, f"m {E.wavecal(arm)['m'][i]}", transform=axs[i].transAxes, fontsize=8)
    axs[-1].set_xlabel("Vacuum Wavelength, LBT Frame (Angstrom)")
    axs[0].set_title(f"{E.ARMS[arm]} Arm: BL Visit 1 / BL Visit 4 (Airmass {1.26:.2f} / {1.08:.2f}), Group {group}; "
                     f"Shaded = Adopted Telluric Mask")
    fig.tight_layout()
    fig.savefig(outpng, dpi=90)
    with open(outtxt, "w") as fh:
        fh.write(f"# adopted telluric windows (vacuum Angstrom, LBT frame), {E.ARMS[arm]}; chosen by eye from {os.path.basename(outpng)}\n")
        for lo, hi in E.TELLURIC[arm]:
            fh.write(f"{lo:.2f} {hi:.2f}\n")
    print(f"{E.ARMS[arm]}: {len(E.TELLURIC[arm])} adopted telluric windows; wrote {outpng}, {outtxt}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
