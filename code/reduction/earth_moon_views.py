#!/usr/bin/env python3
"""Rendered views of the Earth seen from the Moon and of the Moon seen from LBT.

For the start, middle and end of the 2026 November 30 UT sequence (start of
frame 000, 10:18:17 UT; end of frame 016, 12:28:00 UT; and their midpoint),
renders from astropy's built-in solar-system ephemeris:

1. The Earth's face toward the Moon: an orthographic view centered on the
   sub-lunar point with the Earth's north up and east to the right, draped
   with GOES full-disk GeoColor images (NOAA/NESDIS STAR, 1808 x 1808 px)
   from the scans nearest each time (GOES_SCAN). GeoColor is true color by
   day and infrared clouds over a city-lights map by night, so the clouds and
   the day/night boundary are the actual ones at the scan time. Each surface
   point is located in the GOES-19 (GOES-East) and GOES-18 (GOES-West) images
   through the ABI fixed-grid projection (GOES-R Product User's Guide vol. 3,
   sec. 4.2.8; projection origins 75.0 and 137.0 deg W; GOES_STEP per
   pixel), which matches the city lights in the images to 0.5 px. The two
   samples are averaged with weights cos^4(vza) times a ramp that falls from
   1 at VZA_FULL to 0 at VZA_ZERO, vza being the satellite view zenith angle.
   Where that ramp is below 1 in both images (the north polar cap, the white
   caption bar of the images near the south limb, a thin eastern strip at the
   start), the view fades to a land-mask drawing: land and ocean from the
   GLOBE-based 1 km mask of the global-land-mask package (Greenland and land
   poleward of 60 deg S drawn as ice), the day side shaded with the cosine of
   the solar zenith angle and the night side at NIGHT (12%) of full
   brightness. The sub-lunar point (+), the sub-solar point (yellow star;
   when it is on the far side, as all night on 2026 Nov 30, the star sits
   just beyond the limb in its direction) and LBT (red dot) are marked, with
   a 30-deg graticule.
   The same view is also drawn from the land mask alone, in brighter colors
   (LANDMAP_COLORS), so the continents are easy to identify.
2. The Moon's face seen from LBT, with north up and east to the left (sky
   orientation). The albedo comes from the LROC-based color map of the NASA
   SVS CGI Moon Kit (simple cylindrical, 0 deg longitude at the center),
   placed with the IAU WGCCRE 2015 rotation model of the Moon (Archinal et
   al. 2018, Celest. Mech. Dyn. Astron. 130, 22) as seen from LBT, so the
   libration is included. The surface is lit by the Sun with a
   Lommel-Seeliger law, plus a uniform, slightly bluish earthshine term of
   EARTHSHINE (16%) of the sunlit peak so the earthshine-lit night side shows
   on screen. The real earthshine is several orders of magnitude fainter;
   this term is for display only. Circles mark the planned BL, DL and SKY
   pointings (POINTINGS; not to scale), an arrow points toward FAR, and a few
   craters are labeled at their IAU positions (CRATERS).

Without the image inputs, the Earth is drawn from the land mask alone and the
Moon with a uniform albedo. Natural colors are used instead of
Viridis/Inferno because the images are meant to look like the Earth and the
Moon.

Inputs of the 2026 December 2 figures, downloaded with Chrome:
lroc_color_poles_4k.tif from
https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/ (4096 x 2048 RGB TIFF,
13,095,388 bytes; SHA-256 918649a7f8ed2f13...), and from
https://cdn.star.nesdis.noaa.gov/GOES19/ABI/FD/GEOCOLOR/ and .../GOES18/...
the files <scan>_GOES1[89]-ABI-FD-GEOCOLOR-1808x1808.jpg for the scans
20263341010, 20263341120 and 20263341220 (CC0).

Usage
-----
python3 earth_moon_views.py OUTDIR [MOON_MAP [GOES_DIR]]

Parameters
----------
OUTDIR : str
    Output folder (created if missing).
MOON_MAP : str, optional
    Simple-cylindrical lunar color map with 0 deg longitude at the center
    (lroc_color_poles_4k.tif); omitted or "-" for a uniform albedo.
GOES_DIR : str, optional
    Folder with the six GOES GeoColor JPEGs, named as on the STAR server;
    omitted for the land-mask Earth.

Returns
-------
None
    Writes OUTDIR/earth_from_moon_{start,middle,end}.png (GOES imagery),
    OUTDIR/earth_from_moon_map_{start,middle,end}.png (land map; without GOES
    images it is written as earth_from_moon_*.png instead),
    OUTDIR/moon_from_lbt_{start,middle,end}.png, OUTDIR/earth_moon_views.png
    (all in one figure: GOES Earth, land-map Earth and Moon rows),
    OUTDIR/earth_moon_views.pdf (the same figure with vector text and lines,
    the images resampled at PDF_DPI) and OUTDIR/earth_moon_geometry.csv (sub-lunar and
    sub-solar points, illuminated fractions, bright-limb position angle and
    the Moon's angular diameter at each time, and the selenographic
    coordinates of the sub-observer point and of the planned BL and DL
    pointings), and prints the geometry.
"""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Circle
from PIL import Image
from scipy.ndimage import map_coordinates
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import EarthLocation, get_body, ITRS, solar_system_ephemeris
from global_land_mask import globe

LBT_LAT = 32.7013     # deg
LBT_LON = -109.8891   # deg
LBT_H = 3221.0        # m
R_MOON_KM = 1737.4
TIMES = {"start": "2026-11-30T10:18:17", "end": "2026-11-30T12:28:00"}
NPIX = 900
PDF_DPI = 300             # resampling of the images in earth_moon_views.pdf (a panel's disk spans ~3.3 in, ~NPIX px)
EARTHSHINE = 0.16                       # earthshine term, fraction of the sunlit peak (display only; real earthshine is far fainter)
EARTHSHINE_TINT = (0.85, 0.90, 1.00)    # RGB weights of the earthshine term (bluish, as earthshine is bluer than moonlight)
NIGHT = 0.12
LANDMAP_COLORS = ((0.05, 0.16, 0.42), (0.36, 0.44, 0.22), (0.92, 0.94, 0.96))   # ocean, land, ice of the land-map views
FILL_COLORS = ((0.04, 0.10, 0.22), (0.40, 0.36, 0.26), (0.85, 0.87, 0.90))      # muted, close to GeoColor, for areas GOES misses
GOES_SATS = (("GOES19", -75.0), ("GOES18", -137.0))   # file tag and ABI fixed-grid projection origin longitude (deg)
GOES_SCAN = {"start": "20263341010", "middle": "20263341120", "end": "20263341220"}   # full-disk scan start, YYYYDDDHHMM UT
GOES_NPIX = 1808          # full-disk image size, px
GOES_STEP = 1.68e-4       # scan angle per px, rad (3 x the 56 urad pixels of the 2 km fixed grid)
GOES_BANNER = 1774        # first image row of the white caption bar at the bottom of the STAR images
H_GEO, R_EQ, R_POL = 42164.16, 6378.137, 6356.75231414   # km: satellite distance from the Earth's center; GRS80 radii
VZA_FULL, VZA_ZERO = 78.0, 86.0         # deg: the GOES weight ramp in the view zenith angle
# Planned pointings, arcsec east and north of the Moon's center at 10:34 UT (reduction note section 4,
# make_frame_log.EXPECTED). The header pointing confirms BL to 1-5"; DL and SKY are not verified from the headers.
POINTINGS = {"BL": (884.0, -326.7), "DL": (-884.5, 325.9), "SKY": (-940.9, 346.7)}
FAR_OFFSET = (35320.9, -35.1)           # header pointing of the FAR frame, arcsec east and north of the Moon's center
MARKER_ARCSEC = 25.0                    # radius of the pointing circles (the fibers are far smaller)
# IAU positions (selenographic latitude, east longitude; deg) and label offsets (points).
CRATERS = {"Tycho": (-43.31, -11.36, (-30, -12)), "Copernicus": (9.62, -20.08, (10, 14)),
           "Kepler": (8.12, -38.01, (10, -12)), "Aristarchus": (23.73, -47.49, (-22, 16)),
           "Plato": (51.62, -9.38, (14, 10)), "Grimaldi": (-5.20, -68.60, (-18, -14)),
           "Proclus": (16.07, 46.84, (-14, 14)), "Langrenus": (-8.86, 61.04, (-40, -12))}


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


def goes_sample(img, lat, lon, lon0):
    """Sample a GOES full-disk image at surface points and return their weights.

    Parameters
    ----------
    img : ndarray, shape (GOES_NPIX, GOES_NPIX, 3)
        GeoColor image, sRGB values in [0, 1].
    lat, lon : ndarray, shape (k,)
        Geocentric latitude and east longitude of k surface points, deg.
    lon0 : float
        Longitude of the fixed-grid projection origin, deg.

    Returns
    -------
    rgb : ndarray, shape (k, 3)
        Bilinearly interpolated colors; 0 where w is 0.
    w : ndarray, shape (k,)
        Coverage weight: 1 for view zenith angles below VZA_FULL, falling
        linearly in cos(vza) to 0 at VZA_ZERO; 0 off the image and on its
        caption bar.
    cosv : ndarray, shape (k,)
        Cosine of the view zenith angle; negative where the point faces away
        from the satellite.
    """
    phi = np.radians(lat); lam = np.radians(lon - lon0)
    rc = R_POL / np.sqrt(1 - (1 - R_POL ** 2 / R_EQ ** 2) * np.cos(phi) ** 2)
    sx = H_GEO - rc * np.cos(phi) * np.cos(lam)
    sy = -rc * np.cos(phi) * np.sin(lam)
    sz = rc * np.sin(phi)
    dist = np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)
    cosv = (H_GEO * np.cos(phi) * np.cos(lam) - rc) / dist
    col = np.arcsin(np.clip(-sy / dist, -1, 1)) / GOES_STEP + (GOES_NPIX - 1) / 2
    row = (GOES_NPIX - 1) / 2 - np.arctan2(sz, sx) / GOES_STEP
    ok = (cosv > 0) & (col >= 0) & (col <= GOES_NPIX - 1) & (row >= 0) & (row <= GOES_BANNER - 2)
    c_full, c_zero = np.cos(np.radians(VZA_FULL)), np.cos(np.radians(VZA_ZERO))
    w = np.where(ok, np.clip((cosv - c_zero) / (c_full - c_zero), 0, 1), 0.0)
    rr, cc = np.where(ok, row, 0.0), np.where(ok, col, 0.0)
    rgb = np.stack([map_coordinates(img[..., k], [rr, cc], order=1) for k in range(3)], -1)
    return np.where(ok[:, None], rgb, 0.0), w, cosv


def earth_view(t, goes=None, colors=FILL_COLORS):
    """Render the Earth's face toward the Moon.

    Parameters
    ----------
    t : astropy.time.Time
        Time.
    goes : list of (ndarray, float), or None
        GOES images (shape (GOES_NPIX, GOES_NPIX, 3), sRGB in [0, 1]) with
        their projection origin longitudes (deg); None for the land-mask
        drawing only.
    colors : tuple of 3 RGB tuples, default FILL_COLORS
        Ocean, land and ice colors of the land-mask drawing (LANDMAP_COLORS
        for the land-map views).

    Returns
    -------
    img : ndarray, shape (NPIX, NPIX, 4)
        RGBA image, north up, east right; transparent outside the disk.
    info : dict
        Sub-lunar and sub-solar latitude/longitude, the illuminated fraction
        of the Earth seen from the Moon, the image positions of the sub-solar
        point and LBT (or None when on the far side), the unit image-plane
        direction of the sub-solar point (``sun_dir``; where the star goes on
        the limb when the point is on the far side), the lat/lon arrays for
        the graticule, and the fraction of the disk drawn from GOES (``goes``,
        coverage-weighted).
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
    rgb[:] = colors[0]
    rgb[land] = colors[1]
    rgb[ice] = colors[2]
    cosz = np.sum(P * s, axis=-1)
    day = np.clip(cosz, 0, 1) ** 0.7
    twilight = np.clip((cosz + 0.1) / 0.1, 0, 1) * 0.06
    shade = np.maximum(day, twilight * (cosz < 0)) * 0.88 + NIGHT
    img = np.zeros(X.shape + (4,))
    img[..., :3] = rgb * shade[..., None]
    img[..., 3] = disk.astype(float)
    frac_goes = 0.0
    if goes:
        k = int(disk.sum())
        acc = np.zeros((k, 3)); wsum = np.zeros(k); cover = np.zeros(k)
        for im_s, lon0 in goes:
            c, w, cosv = goes_sample(im_s, lat[disk], lon[disk], lon0)
            ww = w * np.clip(cosv, 0, None) ** 4
            acc += ww[:, None] * c; wsum += ww; cover = np.maximum(cover, w)
        g = acc / np.where(wsum > 0, wsum, 1.0)[:, None]
        img[disk, :3] = cover[:, None] * g + (1 - cover[:, None]) * img[disk, :3]
        frac_goes = float(cover.mean())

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
    sun_dir = np.array([s @ e1, s @ e2])
    sun_dir = tuple(float(c) for c in sun_dir / np.hypot(*sun_dir))   # image-plane direction of the sub-solar point
    info = dict(sublunar=(mlat, mlon), subsolar=(slat, slon), frac=(1 + np.cos(np.radians(phase))) / 2,
                sun_xy=project(slat, slon), sun_dir=sun_dir, lbt_xy=project(LBT_LAT, LBT_LON),
                lat=np.where(disk, lat, np.nan), lon=np.where(disk, lon, np.nan), goes=frac_goes)
    return img, info


def moon_axes(t):
    """Return the Moon's body-fixed axes in ICRF (GCRS) coordinates from the IAU WGCCRE 2015 model.

    Uses the pole right ascension and declination and the prime-meridian
    angle with their 13 periodic terms (Archinal et al. 2018), so the axes
    follow the mean-Earth/polar-axis frame to a few hundredths of a degree
    (checked against Meeus, Astronomical Algorithms, example 53.a:
    librations within 0.03 deg, axis position angle within 0.04 deg).

    Parameters
    ----------
    t : astropy.time.Time
        Time.

    Returns
    -------
    xb, yb, zb : ndarray, shape (3,)
        Unit vectors toward selenographic (0 deg, 0 deg), (0 deg, 90 deg E)
        and the north pole.
    """
    d = t.tdb.jd - 2451545.0
    T = d / 36525.0
    E = np.radians(np.array([125.045 - 0.0529921 * d, 250.089 - 0.1059842 * d, 260.008 + 13.0120009 * d,
                             176.625 + 13.3407154 * d, 357.529 + 0.9856003 * d, 311.589 + 26.4057084 * d,
                             134.963 + 13.0649930 * d, 276.617 + 0.3287146 * d, 34.226 + 1.7484877 * d,
                             15.134 - 0.1589763 * d, 119.743 + 0.0036096 * d, 239.961 + 0.1643573 * d,
                             25.053 + 12.9590088 * d]))
    ca = np.array([-3.8787, -0.1204, 0.0700, -0.0172, 0, 0.0072, 0, 0, 0, -0.0052, 0, 0, 0.0043])
    cd = np.array([1.5419, 0.0239, -0.0278, 0.0068, 0, -0.0029, 0.0009, 0, 0, 0.0008, 0, 0, -0.0009])
    cw = np.array([3.5610, 0.1208, -0.0642, 0.0158, 0.0252, -0.0066, -0.0047, -0.0046, 0.0028, 0.0052, 0.0040,
                   0.0019, -0.0044])
    a0 = np.radians(269.9949 + 0.0031 * T + ca @ np.sin(E))
    d0 = np.radians(66.5392 + 0.0130 * T + cd @ np.cos(E))
    W = np.radians(38.3213 + 13.17635815 * d - 1.4e-12 * d ** 2 + cw @ np.sin(E))
    zb = np.array([np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)])
    node = np.array([-np.sin(a0), np.cos(a0), 0.0])                  # ascending node of the lunar equator on the ICRF equator
    xb = np.cos(W) * node + np.sin(W) * np.cross(zb, node)
    return xb, np.cross(zb, xb), zb


def sample_map(tex, lat, lon):
    """Bilinearly sample a simple-cylindrical map with 0 deg longitude at its center.

    Parameters
    ----------
    tex : ndarray, shape (h, w, 3)
        Map; h rows from +90 to -90 deg latitude, w columns from -180 to +180
        deg longitude (pixel centers half a pixel in from the edges).
    lat, lon : ndarray, shape (k,)
        Selenographic latitude and east longitude, deg.

    Returns
    -------
    ndarray, shape (k, 3)
        Map values, wrapped in longitude and clamped at the poles.
    """
    h, w = tex.shape[:2]
    texw = np.concatenate([tex, tex[:, :1]], axis=1)                 # one wrapped column for interpolation across 180 deg
    col = ((lon + 180.0) / 360.0 * w - 0.5) % w
    row = np.clip((90.0 - lat) / 180.0 * h - 0.5, 0, h - 1)
    return np.stack([map_coordinates(texw[..., k], [row, col], order=1) for k in range(3)], -1)


def moon_view(t, loc, tex=None, tex_norm=1.0):
    """Render the Moon's face seen from LBT.

    Parameters
    ----------
    t : astropy.time.Time
        Time.
    loc : astropy.coordinates.EarthLocation
        Observer.
    tex : ndarray, shape (h, w, 3), or None
        Lunar color map for sample_map, sRGB in [0, 1]; None for a uniform
        albedo.
    tex_norm : float, default 1.0
        Map value drawn as albedo 1 (the 99th percentile of the map's
        luminance).

    Returns
    -------
    img : ndarray, shape (NPIX, NPIX, 4)
        RGBA image, sky north up and east left; transparent outside the disk.
    info : dict
        Illuminated fraction, bright-limb position angle (deg, north through
        east), angular diameter (arcmin), the Moon's radius in arcsec
        (``r_arcsec``), image positions (x, y in units of the lunar radius,
        east left) of the pointings and of the visible CRATERS, and the
        selenographic latitude and longitude (deg) of the sub-observer point
        (``subobs``) and of the BL and DL pointings (``seleno``).
    """
    with solar_system_ephemeris.set("builtin"):
        moon = get_body("moon", t).cartesian.xyz.to(u.km).value
        sun = get_body("sun", t).cartesian.xyz.to(u.km).value
    obs = loc.get_gcrs(t).cartesian.xyz.to(u.km).value
    los = unit(moon - obs)
    s = unit(sun - moon)
    north = unit(np.array([0.0, 0.0, 1.0]) - los[2] * los)
    east = np.cross(north, los)
    xb, yb, zb = moon_axes(t)
    x = np.linspace(-1, 1, NPIX)
    X, Y = np.meshgrid(x, x[::-1])               # X = east offset (drawn to the left below), Y = north
    r2 = X ** 2 + Y ** 2
    disk = r2 <= 1.0
    mu = np.sqrt(np.clip(1 - r2, 0, None))
    n = X[..., None] * east + Y[..., None] * north - mu[..., None] * los
    mu0 = np.sum(n * s, axis=-1)
    bright = np.where(mu0 > 0, mu0 / (mu0 + mu + 1e-9), 0.0)
    bright /= bright[disk].max()
    alb = np.ones(X.shape + (3,))
    if tex is not None:
        lat_s = np.degrees(np.arcsin(np.clip(n[disk] @ zb, -1, 1)))
        lon_s = np.degrees(np.arctan2(n[disk] @ yb, n[disk] @ xb))
        alb[disk] = sample_map(tex, lat_s, lon_s) / tex_norm
    img = np.zeros(X.shape + (4,))
    for k, w in enumerate(EARTHSHINE_TINT):                                   # sunlight (gray) plus a uniform earthshine term
        img[..., k] = np.where(disk, np.clip(alb[..., k] * ((1 - EARTHSHINE) * bright + EARTHSHINE * w), 0, 1), 0.0)
    img[..., 3] = disk.astype(float)
    img = img[:, ::-1]                                                        # east to the left
    cos_phase = float(s @ (-los))
    se, sn = float(s @ east), float(s @ north)
    pa = float(np.degrees(np.arctan2(se, sn)) % 360)
    diam = 2 * np.degrees(np.arcsin(R_MOON_KM / np.linalg.norm(moon - obs))) * 60
    r_as = diam * 30.0

    def seleno(vec):
        """Return the selenographic latitude and east longitude (deg) of a unit vector from the Moon's center.

        Parameters
        ----------
        vec : ndarray, shape (3,)
            Unit vector in GCRS axes.

        Returns
        -------
        tuple of float
            Latitude and east longitude.
        """
        return float(np.degrees(np.arcsin(vec @ zb))), float(np.degrees(np.arctan2(vec @ yb, vec @ xb)))

    pts, sel = {}, {}
    for key, (oe, on) in POINTINGS.items():
        xe, yn = oe / r_as, on / r_as
        pts[key] = (-xe, yn)
        if xe ** 2 + yn ** 2 < 1:
            sel[key] = seleno(xe * east + yn * north - np.sqrt(1 - xe ** 2 - yn ** 2) * los)
    craters = {}
    for name, (la, lo, _) in CRATERS.items():
        la_r, lo_r = np.radians(la), np.radians(lo)
        vec = np.cos(la_r) * np.cos(lo_r) * xb + np.cos(la_r) * np.sin(lo_r) * yb + np.sin(la_r) * zb
        if vec @ (-los) > 0.05:                                              # visible and not on the extreme limb
            craters[name] = (-float(vec @ east), float(vec @ north))
    return img, dict(frac=(1 + cos_phase) / 2, pa=pa, diam=diam, r_arcsec=r_as, points=pts, craters=craters,
                     subobs=seleno(-los), seleno=sel)


def label(ax, xy, text, offset, fs):
    """Write a white, black-outlined label with a leader line to a point.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes.
    xy : tuple of float
        Point in data units.
    text : str
        Label.
    offset : tuple of float
        Label position relative to the point, points.
    fs : float
        Font size, points.
    """
    ax.annotate(text, xy=xy, xytext=offset, textcoords="offset points", color="w", fontsize=fs,
                ha="right" if offset[0] < 0 else "left", va="center",
                arrowprops=dict(arrowstyle="-", color="w", lw=0.5, alpha=0.9, shrinkA=1, shrinkB=2),
                path_effects=[pe.withStroke(linewidth=1.8, foreground="k")])


def load_inputs(moon_map, goes_dir):
    """Load the lunar map and the GOES images.

    Parameters
    ----------
    moon_map : str or None
        Lunar color map path; None or "-" for none.
    goes_dir : str or None
        Folder with the GOES JPEGs; None for none.

    Returns
    -------
    tex : ndarray, shape (h, w, 3), or None
        Map, sRGB in [0, 1].
    tex_norm : float
        99th percentile of the map's luminance (1.0 without a map).
    goes : dict
        For each key of GOES_SCAN, a list of (image, origin longitude) for
        the satellites whose file exists; empty lists without goes_dir.
    """
    tex, tex_norm = None, 1.0
    if moon_map and moon_map != "-":
        tex = np.asarray(Image.open(moon_map).convert("RGB"), dtype=np.float32) / 255.0
        tex_norm = float(np.percentile(tex @ np.array([0.2126, 0.7152, 0.0722], np.float32), 99))
    goes = {tag: [] for tag in GOES_SCAN}
    if goes_dir:
        for tag, scan in GOES_SCAN.items():
            for sat, lon0 in GOES_SATS:
                f = os.path.join(goes_dir, f"{scan}_{sat}-ABI-FD-GEOCOLOR-{GOES_NPIX}x{GOES_NPIX}.jpg")
                if os.path.exists(f):
                    goes[tag].append((np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255.0, lon0))
                else:
                    print(f"warning: {f} not found; {sat} not used at {tag}")
    return tex, tex_norm, goes


def main(outdir, moon_map=None, goes_dir=None):
    """Render all views; see the module docstring.

    Parameters
    ----------
    outdir : str
        Output folder (created if missing).
    moon_map : str or None, default None
        Lunar color map; None or "-" for a uniform albedo.
    goes_dir : str or None, default None
        Folder with the GOES GeoColor JPEGs; None for the land-mask Earth.
    """
    os.makedirs(outdir, exist_ok=True)
    tex, tex_norm, goes = load_inputs(moon_map, goes_dir)
    loc = EarthLocation.from_geodetic(LBT_LON * u.deg, LBT_LAT * u.deg, LBT_H * u.m)
    t0, t1 = Time(TIMES["start"], scale="utc"), Time(TIMES["end"], scale="utc")
    times = {"start": t0, "middle": t0 + (t1 - t0) / 2, "end": t1}
    panels = (["earth"] if any(goes.values()) else []) + ["map", "moon"]   # GOES Earth (if any), land-map Earth, Moon
    big, axs = plt.subplots(len(panels), 3, figsize=(15, 5.25 * len(panels) + 0.1))
    credit = ("Earth: GOES-19 and GOES-18 GeoColor, NOAA/NESDIS/STAR. " if goes_dir else "") + \
             ("Moon: NASA SVS CGI Moon Kit (LRO LROC and LOLA). " if tex is not None else "") + \
             "Geometry: astropy built-in ephemeris; lunar orientation: IAU WGCCRE 2015."
    far_deg = np.hypot(*FAR_OFFSET) / 3600.0
    rows = []
    for k, (tag, t) in enumerate(times.items()):
        ut = t.utc.isot[11:19]
        img, ie = earth_view(t, goes[tag], FILL_COLORS)
        img_map, _ = earth_view(t, None, LANDMAP_COLORS)
        imm, im = moon_view(t, loc, tex, tex_norm)
        rows.append(dict(time=tag, ut=t.utc.isot[:19], sublunar_lat=f"{ie['sublunar'][0]:.2f}", sublunar_lon=f"{ie['sublunar'][1]:.2f}",
                         subsolar_lat=f"{ie['subsolar'][0]:.2f}", subsolar_lon=f"{ie['subsolar'][1]:.2f}",
                         earth_illuminated_fraction_from_moon=f"{ie['frac']:.3f}", moon_illuminated_fraction=f"{im['frac']:.3f}",
                         moon_bright_limb_pa_deg=f"{im['pa']:.1f}", moon_diameter_arcmin=f"{im['diam']:.2f}",
                         subobserver_selenographic_lat=f"{im['subobs'][0]:.2f}", subobserver_selenographic_lon=f"{im['subobs'][1]:.2f}",
                         bl_selenographic_lat=f"{im['seleno']['BL'][0]:.1f}", bl_selenographic_lon=f"{im['seleno']['BL'][1]:.1f}",
                         dl_selenographic_lat=f"{im['seleno']['DL'][0]:.1f}", dl_selenographic_lon=f"{im['seleno']['DL'][1]:.1f}"))
        print(f"{tag:6s} {ut} UT: sub-lunar {ie['sublunar'][0]:+.1f}, {ie['sublunar'][1]:+.1f}; sub-solar {ie['subsolar'][0]:+.1f}, "
              f"{ie['subsolar'][1]:+.1f}; Earth lit from Moon {ie['frac']:.3f}; Moon lit {im['frac']:.3f}, bright-limb PA {im['pa']:.1f} deg, "
              f"diameter {im['diam']:.2f} arcmin; sub-observer selenographic {im['subobs'][0]:+.2f}, {im['subobs'][1]:+.2f}; "
              f"BL at {im['seleno']['BL'][0]:+.1f}, {im['seleno']['BL'][1]:+.1f}; DL at {im['seleno']['DL'][0]:+.1f}, "
              f"{im['seleno']['DL'][1]:+.1f}; Earth disk from GOES {ie['goes']:.3f}")
        for p_i, target in enumerate(panels):
            axes_list = [None, axs[p_i, k]]
            for ax in axes_list:
                own = ax is None
                if own:
                    fig, ax = plt.subplots(figsize=(6.2, 6.7))
                fs = 8 if own else 7
                ax.set_facecolor("black")
                if target in ("earth", "map"):
                    ax.imshow(img if target == "earth" else img_map, extent=[-1, 1, -1, 1], origin="upper")
                    with np.errstate(invalid="ignore"):
                        ax.contour(np.linspace(-1, 1, NPIX), np.linspace(1, -1, NPIX), ie["lat"], levels=np.arange(-60, 61, 30),
                                   colors="w", linewidths=0.4, alpha=0.35)
                        lonw = np.where(np.isfinite(ie["lon"]), ie["lon"], np.nan)
                        ax.contour(np.linspace(-1, 1, NPIX), np.linspace(1, -1, NPIX), np.sin(np.radians(lonw * 6)), levels=[0],
                                   colors="w", linewidths=0.4, alpha=0.35)
                    ax.plot(0, 0, "+", color="w", ms=10, mew=1.2)
                    if ie["sun_xy"]:
                        ax.plot(*ie["sun_xy"], "*", color="gold", ms=14, mec="k", mew=0.5)
                        star_txt = "Star: Sub-Solar Point"
                    else:                                              # on the far side: star just beyond the limb, in its direction
                        ax.plot(1.08 * ie["sun_dir"][0], 1.08 * ie["sun_dir"][1], "*", color="gold", ms=14, mec="k", mew=0.5)
                        star_txt = "Star: Sub-Solar Point (Beyond Limb)"
                    if ie["lbt_xy"]:
                        ax.plot(*ie["lbt_xy"], "o", color="red", ms=6, mec="w", mew=0.8)
                    ttl = "Earth Seen From the Moon" if target == "earth" else "Earth From the Moon (Land Map)"
                    ax.set_title(f"{ttl}, {ut} UT ({tag.capitalize()})", fontsize=11 if own else 10, color="k")
                    src = (f"GOES-19/18 GeoColor (NOAA/NESDIS STAR), {GOES_SCAN[tag][7:9]}:{GOES_SCAN[tag][9:11]} UT Scans\n"
                           "True Color by Day; IR Clouds and City Lights by Night") if target == "earth" else \
                        "Land Mask Only, No Clouds; Night Side at 12%"
                    ax.text(0.02, 0.02, f"Sub-Lunar Point (+) {ie['sublunar'][0]:+.1f}°, {ie['sublunar'][1]:+.1f}°\n"
                            f"Illuminated Fraction {ie['frac']:.2f}\nRed: LBT; {star_txt}\n{src}",
                            transform=ax.transAxes, fontsize=fs, color="w", va="bottom")
                else:
                    ax.imshow(imm, extent=[-1, 1, -1, 1], origin="upper")
                    rad = MARKER_ARCSEC / im["r_arcsec"]
                    for key, txt, off in (("BL", "BL", (-1, 0.6)), ("DL", "DL", (-1, 0.6)), ("SKY", "SKY", (1, 0.6))):
                        px, py = im["points"][key]
                        ax.add_patch(Circle((px, py), rad, fill=False, ec="w", lw=1.1, zorder=5))
                        ax.annotate(txt, xy=(px, py), xytext=(off[0] * 9, off[1] * 12), textcoords="offset points", color="w",
                                    fontsize=fs + 0.5, fontweight="bold", ha="right" if off[0] < 0 else "left", va="center",
                                    path_effects=[pe.withStroke(linewidth=2, foreground="k")], zorder=6)
                    yfar = FAR_OFFSET[1] / im["r_arcsec"]
                    ax.annotate("", xy=(-1.47, yfar), xytext=(-1.06, yfar), arrowprops=dict(arrowstyle="->", color="w", lw=1.0))
                    ax.text(-1.265, yfar + 0.045, f"FAR ({far_deg:.1f}° E)", color="w", fontsize=fs, ha="center", va="bottom")
                    for name, (cx, cy) in im["craters"].items():
                        ax.plot(cx, cy, "o", ms=2.6, mfc="none", mec="w", mew=0.6, zorder=4)
                        label(ax, (cx, cy), name, CRATERS[name][2], fs - 0.5)
                    ax.text(0.02, 0.98, "N", transform=ax.transAxes, color="w", fontsize=9, va="top")
                    ax.text(0.98, 0.98, "E Left, N Up", transform=ax.transAxes, color="w", fontsize=fs, va="top", ha="right")
                    ax.set_title(f"Moon Seen From LBT, {ut} UT ({tag.capitalize()})", fontsize=11 if own else 10, color="k")
                    albedo = "LROC Albedo (NASA SVS CGI Moon Kit)" if tex is not None else "Uniform Albedo"
                    ax.text(0.02, 0.02, f"Illuminated Fraction {im['frac']:.2f}\nBright-Limb PA {im['pa']:.0f}°\n"
                            f"Diameter {im['diam']:.1f}'\nCircles: Planned Pointings (Not to Scale)\n{albedo}\n"
                            f"Earthshine Exaggerated ({EARTHSHINE:.0%} of Peak)",
                            transform=ax.transAxes, fontsize=fs, color="w", va="bottom")
                ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_aspect("equal")
                if own:
                    fig.text(0.5, 0.008, credit, ha="center", va="bottom", fontsize=5.5, color="0.3", wrap=True)
                    fig.tight_layout(rect=(0, 0.03, 1, 1))
                    name = {"earth": "earth_from_moon", "moon": "moon_from_lbt",
                            "map": "earth_from_moon_map" if "earth" in panels else "earth_from_moon"}[target]
                    fig.savefig(os.path.join(outdir, f"{name}_{tag}.png"), dpi=150, facecolor="white")
                    plt.close(fig)
    big.suptitle("Earth's Face Toward the Moon: GOES Imagery (Top) and Land Map (Middle); the Moon Seen From LBT (Bottom), "
                 "2026 November 30 UT" if "earth" in panels else
                 "Earth's Face Toward the Moon (Top) and the Moon Seen From LBT (Bottom), 2026 November 30 UT", fontsize=13)
    big.text(0.5, 0.006, credit, ha="center", va="bottom", fontsize=8, color="0.3")
    top = 1 - 0.85 / big.get_figheight(); bottom = 0.45 / big.get_figheight()
    big.subplots_adjust(left=0.01, right=0.99, bottom=bottom, top=top, wspace=0.03, hspace=0.07)   # fixed layout (tight_layout moves with the labels)
    big.savefig(os.path.join(outdir, "earth_moon_views.png"), dpi=150, facecolor="white")
    big.savefig(os.path.join(outdir, "earth_moon_views.pdf"), dpi=PDF_DPI, facecolor="white")
    plt.close(big)
    with open(os.path.join(outdir, "earth_moon_geometry.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else None)
