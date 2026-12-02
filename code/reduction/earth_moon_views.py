#!/usr/bin/env python3
"""Rendered views of the Earth seen from the Moon and of the Moon seen from LBT.

For the start, middle and end of the 2026 November 30 UT sequence (start of
frame 000, 10:18:17 UT; end of frame 016, 12:28:00 UT; and their midpoint),
renders from astropy's built-in solar-system ephemeris:

1. The Earth's face toward the Moon: an orthographic view centered on the
   sub-lunar point with the Earth's north up and east to the right. Land and
   ocean come from the GLOBE-based 1 km land mask of the global-land-mask
   package (Greenland and land poleward of 60 deg S drawn as ice); the day
   side is shaded with the cosine of the solar zenith angle and the night side
   is drawn at NIGHT (12%) of full brightness so the geography stays visible. Clouds are not included. The sub-lunar point (+), the sub-solar
   point (yellow star, when visible) and LBT (red dot) are marked, with a
   30-deg graticule.
2. The Moon's face seen from LBT: the lunar disk with north up and east to
   the left (sky orientation), illuminated by the Sun with a Lommel-Seeliger
   law and a uniform albedo (no maria), and the night side drawn at 2.5% of
   the peak brightness to show the earthshine-lit disk (exaggerated). The
   bright and dark limbs (the BL and DL directions) are marked along the
   projected Sun direction.

Natural colors are used instead of Viridis/Inferno because the images are
meant to look like the Earth and the Moon.

Usage
-----
python3 earth_moon_views.py OUTDIR

Parameters
----------
OUTDIR : str
    Output folder (created if missing).

Returns
-------
None
    Writes OUTDIR/earth_from_moon_{start,middle,end}.png,
    OUTDIR/moon_from_lbt_{start,middle,end}.png, OUTDIR/earth_moon_views.png
    (all six in one figure) and OUTDIR/earth_moon_geometry.csv (sub-lunar and
    sub-solar points, illuminated fractions, bright-limb position angle and
    the Moon's angular diameter at each time), and prints the geometry.
"""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import EarthLocation, get_body, ITRS, GCRS, solar_system_ephemeris
from global_land_mask import globe

LBT_LAT = 32.7013     # deg
LBT_LON = -109.8891   # deg
LBT_H = 3221.0        # m
R_MOON_KM = 1737.4
TIMES = {"start": "2026-11-30T10:18:17", "end": "2026-11-30T12:28:00"}
NPIX = 900
EARTHSHINE = 0.025
NIGHT = 0.12


def unit(v):
    """Return a vector (or rows of vectors) divided by its norm.

    Parameters
    ----------
    v : ndarray, shape (3,) or (k, 3)
        Vector(s), with k the number of vectors.

    Returns
    -------
    ndarray
        Unit vector(s) of the same shape.
    """
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def itrs_unit(body, t):
    """Return the geocentric unit vector of the Sun or the Moon in Earth-fixed (ITRS) axes.

    Parameters
    ----------
    body : str
        "sun" or "moon".
    t : astropy.time.Time
        Time.

    Returns
    -------
    ndarray, shape (3,)
        Unit vector (x toward Greenwich on the equator, z toward the north pole).
    """
    with solar_system_ephemeris.set("builtin"):
        c = get_body(body, t)
    it = c.transform_to(ITRS(obstime=t))
    return unit(it.cartesian.xyz.to(u.km).value)


def latlon(v):
    """Return the latitude and longitude (deg) of an Earth-fixed unit vector.

    Parameters
    ----------
    v : ndarray, shape (3,)
        Unit vector in ITRS axes.

    Returns
    -------
    lat, lon : float
        Geocentric latitude and east longitude in degrees.
    """
    return float(np.degrees(np.arcsin(v[2]))), float(np.degrees(np.arctan2(v[1], v[0])))


def earth_view(t):
    """Render the Earth's face toward the Moon.

    Parameters
    ----------
    t : astropy.time.Time
        Time.

    Returns
    -------
    img : ndarray, shape (NPIX, NPIX, 4)
        RGBA image, north up, east right; transparent outside the disk.
    info : dict
        Sub-lunar and sub-solar latitude/longitude, the illuminated fraction
        of the Earth seen from the Moon, the image positions of the sub-solar
        point and LBT (or None when on the far side) and the lat/lon arrays
        for the graticule.
    """
    v = itrs_unit("moon", t); s = itrs_unit("sun", t)
    e1 = unit(np.cross([0.0, 0.0, 1.0], v)); e2 = np.cross(v, e1)
    x = np.linspace(-1, 1, NPIX)
    X, Y = np.meshgrid(x, x[::-1])
    r2 = X ** 2 + Y ** 2
    disk = r2 <= 1.0
    Z = np.sqrt(np.clip(1 - r2, 0, None))
    P = X[..., None] * e1 + Y[..., None] * e2 + Z[..., None] * v
    lat = np.degrees(np.arcsin(np.clip(P[..., 2], -1, 1)))
    lon = np.degrees(np.arctan2(P[..., 1], P[..., 0]))
    land = np.zeros(X.shape, bool)
    land[disk] = globe.is_land(lat[disk], lon[disk])
    ice = land & ((lat < -60) | ((lat > 59) & (lon > -75) & (lon < -10)))
    rgb = np.zeros(X.shape + (3,))
    rgb[:] = (0.05, 0.16, 0.42)
    rgb[land] = (0.36, 0.44, 0.22)
    rgb[ice] = (0.92, 0.94, 0.96)
    cosz = np.sum(P * s, axis=-1)
    day = np.clip(cosz, 0, 1) ** 0.7
    twilight = np.clip((cosz + 0.1) / 0.1, 0, 1) * 0.06
    shade = np.maximum(day, twilight * (cosz < 0)) * 0.88 + NIGHT
    img = np.zeros(X.shape + (4,))
    img[..., :3] = rgb * shade[..., None]
    img[..., 3] = disk.astype(float)

    def project(lat_d, lon_d):
        """Return the image position of a surface point, or None if it faces away from the Moon.

        Parameters
        ----------
        lat_d, lon_d : float
            Latitude and east longitude in degrees.

        Returns
        -------
        tuple or None
            (x, y) in units of the Earth's radius.
        """
        la, lo = np.radians(lat_d), np.radians(lon_d)
        p = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        if p @ v <= 0:
            return None
        return float(p @ e1), float(p @ e2)

    slat, slon = latlon(s); mlat, mlon = latlon(v)
    phase = np.degrees(np.arccos(np.clip(s @ v, -1, 1)))      # Sun-Earth-Moon angle
    info = dict(sublunar=(mlat, mlon), subsolar=(slat, slon), frac=(1 + np.cos(np.radians(phase))) / 2,
                sun_xy=project(slat, slon), lbt_xy=project(LBT_LAT, LBT_LON), lat=np.where(disk, lat, np.nan),
                lon=np.where(disk, lon, np.nan))
    return img, info


def moon_view(t, loc):
    """Render the Moon's face seen from LBT.

    Parameters
    ----------
    t : astropy.time.Time
        Time.
    loc : astropy.coordinates.EarthLocation
        Observer.

    Returns
    -------
    img : ndarray, shape (NPIX, NPIX, 4)
        RGBA image, sky north up and east left; transparent outside the disk.
    info : dict
        Illuminated fraction, bright-limb position angle (deg, north through
        east), angular diameter (arcmin), and the image directions of the
        bright and dark limbs.
    """
    with solar_system_ephemeris.set("builtin"):
        moon = get_body("moon", t).cartesian.xyz.to(u.km).value
        sun = get_body("sun", t).cartesian.xyz.to(u.km).value
    obs = loc.get_gcrs(t).cartesian.xyz.to(u.km).value
    los = unit(moon - obs)
    s = unit(sun - moon)
    north = unit(np.array([0.0, 0.0, 1.0]) - los[2] * los)
    east = np.cross(north, los)
    x = np.linspace(-1, 1, NPIX)
    X, Y = np.meshgrid(x, x[::-1])               # X = east offset (drawn to the left below), Y = north
    r2 = X ** 2 + Y ** 2
    disk = r2 <= 1.0
    mu = np.sqrt(np.clip(1 - r2, 0, None))
    n = X[..., None] * east + Y[..., None] * north - mu[..., None] * los
    mu0 = np.sum(n * s, axis=-1)
    bright = np.where(mu0 > 0, mu0 / (mu0 + mu + 1e-9), 0.0)
    bright /= bright[disk].max()
    val = np.where(disk, np.maximum(bright, EARTHSHINE), 0.0)
    img = np.zeros(X.shape + (4,))
    img[..., 0] = img[..., 1] = img[..., 2] = val
    img[..., 2] = np.clip(val * 1.0 + (val <= EARTHSHINE) * 0.01, 0, 1)     # faint blue tint of the earthshine
    img[..., 3] = disk.astype(float)
    img = img[:, ::-1]                                                        # east to the left
    cos_phase = float(s @ (-los))
    se, sn = float(s @ east), float(s @ north)
    pa = float(np.degrees(np.arctan2(se, sn)) % 360)
    d = unit(np.array([-se, sn]))                                             # image direction (east left)
    diam = 2 * np.degrees(np.arcsin(R_MOON_KM / np.linalg.norm(moon - obs))) * 60
    return img, dict(frac=(1 + cos_phase) / 2, pa=pa, diam=diam, bl=tuple(d), dl=tuple(-d))


def main(outdir):
    """Render all views; see the module docstring.

    Parameters
    ----------
    outdir : str
        Output folder (created if missing).
    """
    os.makedirs(outdir, exist_ok=True)
    loc = EarthLocation.from_geodetic(LBT_LON * u.deg, LBT_LAT * u.deg, LBT_H * u.m)
    t0, t1 = Time(TIMES["start"], scale="utc"), Time(TIMES["end"], scale="utc")
    times = {"start": t0, "middle": t0 + (t1 - t0) / 2, "end": t1}
    big, axs = plt.subplots(2, 3, figsize=(15, 10.4))
    rows = []
    for k, (tag, t) in enumerate(times.items()):
        ut = t.utc.isot[11:19]
        img, ie = earth_view(t)
        imm, im = moon_view(t, loc)
        rows.append(dict(time=tag, ut=t.utc.isot[:19], sublunar_lat=f"{ie['sublunar'][0]:.2f}", sublunar_lon=f"{ie['sublunar'][1]:.2f}",
                         subsolar_lat=f"{ie['subsolar'][0]:.2f}", subsolar_lon=f"{ie['subsolar'][1]:.2f}",
                         earth_illuminated_fraction_from_moon=f"{ie['frac']:.3f}", moon_illuminated_fraction=f"{im['frac']:.3f}",
                         moon_bright_limb_pa_deg=f"{im['pa']:.1f}", moon_diameter_arcmin=f"{im['diam']:.2f}"))
        print(f"{tag:6s} {ut} UT: sub-lunar {ie['sublunar'][0]:+.1f}, {ie['sublunar'][1]:+.1f}; sub-solar {ie['subsolar'][0]:+.1f}, "
              f"{ie['subsolar'][1]:+.1f}; Earth lit from Moon {ie['frac']:.3f}; Moon lit {im['frac']:.3f}, bright-limb PA {im['pa']:.1f} deg, "
              f"diameter {im['diam']:.2f} arcmin")
        for target, axes_list in (("earth", [None, axs[0, k]]), ("moon", [None, axs[1, k]])):
            for j, ax in enumerate(axes_list):
                own = ax is None
                if own:
                    fig, ax = plt.subplots(figsize=(6.2, 6.6))
                ax.set_facecolor("black")
                if target == "earth":
                    ax.imshow(img, extent=[-1, 1, -1, 1], origin="upper")
                    with np.errstate(invalid="ignore"):
                        ax.contour(np.linspace(-1, 1, NPIX), np.linspace(1, -1, NPIX), ie["lat"], levels=np.arange(-60, 61, 30),
                                   colors="w", linewidths=0.4, alpha=0.35)
                        lonw = np.where(np.isfinite(ie["lon"]), ie["lon"], np.nan)
                        ax.contour(np.linspace(-1, 1, NPIX), np.linspace(1, -1, NPIX), np.sin(np.radians(lonw * 6)), levels=[0],
                                   colors="w", linewidths=0.4, alpha=0.35)
                    ax.plot(0, 0, "+", color="w", ms=10, mew=1.2)
                    if ie["sun_xy"]:
                        ax.plot(*ie["sun_xy"], "*", color="gold", ms=14, mec="k", mew=0.5)
                    if ie["lbt_xy"]:
                        ax.plot(*ie["lbt_xy"], "o", color="red", ms=6, mec="w", mew=0.8)
                    ax.set_title(f"Earth Seen From the Moon, {ut} UT ({tag.capitalize()})", fontsize=11 if own else 10, color="k")
                    ax.text(0.02, 0.02, f"Sub-Lunar Point (+) {ie['sublunar'][0]:+.1f}°, {ie['sublunar'][1]:+.1f}°\n"
                            f"Illuminated Fraction {ie['frac']:.2f}\nRed: LBT; Star: Sub-Solar Point\nLand Mask Only, No Clouds; Night Side at 12%",
                            transform=ax.transAxes, fontsize=8 if own else 7, color="w", va="bottom")
                else:
                    ax.imshow(imm, extent=[-1, 1, -1, 1], origin="upper")
                    for key, lab in (("bl", "Bright Limb (BL)"), ("dl", "Dark Limb (DL)")):
                        dx, dy = im[key]
                        ax.annotate(lab, xy=(dx * 1.0, dy * 1.0), xytext=(dx * 1.32, dy * 1.32), color="w", fontsize=8 if own else 7,
                                    ha="center", va="center", arrowprops=dict(arrowstyle="->", color="w", lw=0.8))
                    ax.text(0.02, 0.98, "N", transform=ax.transAxes, color="w", fontsize=9, va="top")
                    ax.text(0.98, 0.98, "E Left, N Up", transform=ax.transAxes, color="w", fontsize=8 if own else 7, va="top", ha="right")
                    ax.set_title(f"Moon Seen From LBT, {ut} UT ({tag.capitalize()})", fontsize=11 if own else 10, color="k")
                    ax.text(0.02, 0.02, f"Illuminated Fraction {im['frac']:.2f}\nBright-Limb PA {im['pa']:.0f}°\n"
                            f"Diameter {im['diam']:.1f}'\nUniform Albedo; Earthshine Exaggerated",
                            transform=ax.transAxes, fontsize=8 if own else 7, color="w", va="bottom")
                ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_aspect("equal")
                if own:
                    fig.tight_layout()
                    name = "earth_from_moon" if target == "earth" else "moon_from_lbt"
                    fig.savefig(os.path.join(outdir, f"{name}_{tag}.png"), dpi=150, facecolor="white")
                    plt.close(fig)
    big.suptitle("Earth's Face Toward the Moon (Top) and the Moon Seen From LBT (Bottom), 2026 November 30 UT", fontsize=13)
    big.tight_layout()
    big.savefig(os.path.join(outdir, "earth_moon_views.png"), dpi=150, facecolor="white")
    plt.close(big)
    with open(os.path.join(outdir, "earth_moon_geometry.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
