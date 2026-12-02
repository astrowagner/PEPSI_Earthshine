#!/usr/bin/env python3
"""Independent check of the program velocity model from path-length rates.

Recomputes the Doppler shifts of the solar lines in moonshine (v_BL) and in
earthshine (v_DL) at LBT from the rates of change of the light-path legs,
using astropy's built-in solar-system ephemeris, and compares them with the
program model in reduced_local/velocity_model.csv:

    v_BL = d/dt ( |r_M - r_S| + |r_O - r_M| ),
    v_DL = d/dt ( |r_P - r_S| + |r_M - r_P| + |r_O - r_M| ),

where r_S, r_M and r_O are the barycentric positions of the Sun, the Moon and
the observer at LBT, and r_P is the reflection point on the Earth. Two choices
of r_P are evaluated: the Earth's center (no rotation term), and a point on the
surface at the normalized bisector of the Earth-Sun and Earth-Moon directions
(a rough centroid of the sunlit hemisphere seen from the Moon), moving with
the Earth's rotation. Derivatives are central differences over +-DT seconds of
positions taken at the same coordinate time (light-time neglected, which
changes the rates by much less than 10 m/s). The gravitational redshift is
not included. Values are in m/s, positive = redshift.

Usage
-----
python3 velocity_model_check.py MODEL_CSV OUT_CSV

Parameters
----------
MODEL_CSV : str
    reduced_local/velocity_model.csv (columns file, target, mid_ut, v_bl_ms,
    v_dl_ms, v_dl_minus_v_bl_ms).
OUT_CSV : str
    Output table.

Returns
-------
None
    Writes OUT_CSV with, per frame, the program model, the recomputed v_BL,
    v_DL (Earth center and bisector point), the elongation of the Moon and the
    differences, and prints a summary.
"""
import csv
import sys
import numpy as np
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import EarthLocation, get_body_barycentric, solar_system_ephemeris

LBT_LAT = 32.7013     # deg
LBT_LON = -109.8891   # deg
LBT_H = 3221.0        # m
DT = 30.0             # s
OMEGA = 7.2921150e-5  # rad/s
R_EARTH = 6371.0e3    # m


def positions(t, loc):
    """Return barycentric positions of the Sun, Earth, Moon and observer.

    Parameters
    ----------
    t : astropy.time.Time
        Times, shape (k,), with k the number of times.
    loc : astropy.coordinates.EarthLocation
        Observer.

    Returns
    -------
    dict
        "S", "E", "M", "O": positions in m, shape (k, 3), ICRS axes; "pole":
        the Earth's rotation axis in ICRS axes, shape (k, 3).
    """
    with solar_system_ephemeris.set("builtin"):
        S = get_body_barycentric("sun", t).xyz.to(u.m).value.T
        Ec = get_body_barycentric("earth", t).xyz.to(u.m).value.T
        M = get_body_barycentric("moon", t).xyz.to(u.m).value.T
    g = loc.get_gcrs(t)
    O = Ec + g.cartesian.xyz.to(u.m).value.T
    # rotation axis: GCRS z-axis is close to the CIP; use the observer's GCRS motion to define it
    vel = g.velocity.d_xyz.to(u.m / u.s).value.T
    pos = g.cartesian.xyz.to(u.m).value.T
    pole = np.cross(pos, vel)
    pole /= np.linalg.norm(pole, axis=1)[:, None]
    return dict(S=S, E=Ec, M=M, O=O, pole=pole)


def legs(p):
    """Return the path lengths for moonshine and the two earthshine reflection points.

    Parameters
    ----------
    p : dict
        Output of positions().

    Returns
    -------
    bl, dl_center, dl_bisector : ndarray, shape (k,)
        Path lengths in m: Sun-Moon-observer, Sun-Earth center-Moon-observer and
        Sun-bisector point-Moon-observer.
    elong : ndarray, shape (k,)
        Elongation of the Moon from the Sun seen from the Earth's center, deg.
    """
    nrm = lambda a: np.linalg.norm(a, axis=1)   # noqa: E731
    es = (p["S"] - p["E"]) / nrm(p["S"] - p["E"])[:, None]
    em = (p["M"] - p["E"]) / nrm(p["M"] - p["E"])[:, None]
    bis = es + em
    bis /= nrm(bis)[:, None]
    P = p["E"] + R_EARTH * bis
    bl = nrm(p["M"] - p["S"]) + nrm(p["O"] - p["M"])
    dlc = nrm(p["E"] - p["S"]) + nrm(p["M"] - p["E"]) + nrm(p["O"] - p["M"])
    dlb = nrm(P - p["S"]) + nrm(p["M"] - P) + nrm(p["O"] - p["M"])
    elong = np.degrees(np.arccos(np.clip(np.sum(es * em, axis=1), -1, 1)))
    return bl, dlc, dlb, elong


def main(model_csv, out_csv):
    """Compute and compare; see the module docstring.

    Parameters
    ----------
    model_csv : str
        Program model table.
    out_csv : str
        Output table.
    """
    rows = [r for r in csv.DictReader(open(model_csv)) if r["arm"] == "Red"]
    t0 = Time([r["mid_ut"] for r in rows], scale="utc")
    loc = EarthLocation.from_geodetic(LBT_LON * u.deg, LBT_LAT * u.deg, LBT_H * u.m)
    # The bisector point is fixed to the rotating Earth only through its definition at each time step;
    # its rotation velocity is added explicitly below (the bisector itself moves slowly).
    res = {}
    for sgn in (-1, 1):
        res[sgn] = legs(positions(t0 + sgn * DT * u.s, loc))
    v_bl = (res[1][0] - res[-1][0]) / (2 * DT)
    v_dlc = (res[1][1] - res[-1][1]) / (2 * DT)
    v_dlb0 = (res[1][2] - res[-1][2]) / (2 * DT)
    p = positions(t0, loc)
    nrm = lambda a: np.linalg.norm(a, axis=1)   # noqa: E731
    es = (p["S"] - p["E"]) / nrm(p["S"] - p["E"])[:, None]
    em = (p["M"] - p["E"]) / nrm(p["M"] - p["E"])[:, None]
    bis = (es + em) / nrm(es + em)[:, None]
    urot = OMEGA * R_EARTH * np.cross(p["pole"], bis)          # rotation velocity of the bisector point
    k_in = -es                                                  # Sun -> Earth
    k_out = em                                                  # Earth -> Moon
    v_rot = np.sum(urot * (k_in - k_out), axis=1)
    v_dlb = v_dlb0 + v_rot
    elong = legs(p)[3]
    out = []
    for k, r in enumerate(rows):
        out.append(dict(file=r["file"].replace("pepsir.", "").replace(".fits.gz", ""), target=r["target"], mid_ut=r["mid_ut"],
                        elongation_deg=f"{elong[k]:.2f}",
                        model_v_bl_ms=r["v_bl_ms"], check_v_bl_ms=f"{v_bl[k]:.1f}",
                        model_v_dl_ms=r["v_dl_ms"], check_v_dl_center_ms=f"{v_dlc[k]:.1f}",
                        check_v_dl_bisector_ms=f"{v_dlb[k]:.1f}", rotation_term_ms=f"{v_rot[k]:.1f}",
                        model_dl_minus_bl_ms=r["v_dl_minus_v_bl_ms"], check_dl_minus_bl_center_ms=f"{v_dlc[k] - v_bl[k]:.1f}",
                        check_dl_minus_bl_bisector_ms=f"{v_dlb[k] - v_bl[k]:.1f}"))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    for o in out:
        print(f"{o['file']} {o['target']:4s} {o['mid_ut']} elong {o['elongation_deg']:>6s}  v_BL model {float(o['model_v_bl_ms']):8.1f} "
              f"check {float(o['check_v_bl_ms']):8.1f} | v_DL model {float(o['model_v_dl_ms']):7.1f} check(center) "
              f"{float(o['check_v_dl_center_ms']):7.1f} check(bisector) {float(o['check_v_dl_bisector_ms']):7.1f} | "
              f"DL-BL model {float(o['model_dl_minus_bl_ms']):6.1f} center {float(o['check_dl_minus_bl_center_ms']):6.1f} "
              f"bisector {float(o['check_dl_minus_bl_bisector_ms']):6.1f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
