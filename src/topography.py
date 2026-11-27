"""Bottom topography for the barotropic vorticity equation, when topography is toggled on

his module turns a high-resolution elevation map into the smooth, truncated field h on the model grid:

1. Ocean points (elevation < 0) are set to 0
2. The map is area-averaged (cos(lat) weighted) onto each cell of the quadratic
   Gaussian grid.
3. The result is truncated at the model's spectral truncation M and multiplied
   by the filter exp(-K [n(n+1) / (M(M+1))]^2) (Sardeshmukh & Hoskins 1984),
   with K chosen so the filter equals `smoothing` at n = M. This limits the
   Gibbs ringing (spurious ripples and negative heights near steep coasts and the
   Andes / Himalaya) that a sharp truncation of steep topography produces.
"""
from pathlib import Path

import numpy as np
import xarray as xr



DATA_DIR = Path(__file__).resolve().parents[1] / "INPUT" / "terrain"
DEFAULT_FILE = DATA_DIR / "etopo2022_surface_0.25deg.nc"


def load_etopo(path=None):
    """Elevation map (m, negative over the oceans) as an xarray DataArray with lat/lon.

    The reference elevation file is supplied in INPUT/terrain.
    """
    path = Path(path) if path is not None else DEFAULT_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Elevation file not found: {path}")
    with xr.open_dataset(path) as ds:
        return ds["z"].load()


def _edges(centres):
    """Cell edges for a monotonic 1-d array of cell centres (any direction)."""
    c = np.asarray(centres, dtype=float)
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def area_average(z, lat, lon, glat, glon):
    """Area-weighted mean of the field z(lat, lon) over the cells of the grid (glat, glon).

    lat, lon: 1-d coordinates of z in degrees (lon in any 360-degree range).
    glat: model latitudes (degrees, any order); glon: model longitudes (degrees, 0..360,
    equally spaced). Every model cell must contain at least one point of z.
    """
    z = np.asarray(z, dtype=float)
    lat = np.asarray(lat, dtype=float)
    lon = np.mod(np.asarray(lon, dtype=float), 360.)

    # latitude cell index (edges clipped to the poles)
    order = np.argsort(glat)
    lat_edges = np.clip(_edges(np.asarray(glat)[order]), -90., 90.)
    lat_edges[0], lat_edges[-1] = -90., 90.
    jl = np.clip(np.searchsorted(lat_edges, lat, side='right') - 1, 0, len(glat) - 1)
    jl = order[jl]

    # longitude cell index, cells centred on glon (periodic)
    dlon = 360. / len(glon)
    il = np.floor(np.mod(lon - glon[0] + 0.5 * dlon, 360.) / dlon).astype(int) % len(glon)

    J, I = np.meshgrid(jl, il, indexing='ij')
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], z.shape)
    idx = (J * len(glon) + I).ravel()
    n = len(glat) * len(glon)
    num = np.bincount(idx, weights=(w * z).ravel(), minlength=n)
    den = np.bincount(idx, weights=w.ravel(), minlength=n)
    if np.any(den == 0):
        raise ValueError('elevation map is too coarse for the model grid (empty cells)')
    return (num / den).reshape(len(glat), len(glon))


def spectral_filter(sphere, smoothing):
    """Filter exp(-K [n(n+1)/(M(M+1))]^2), equal to `smoothing` at the truncation (1 = none)."""
    if not 0 < smoothing <= 1:
        raise ValueError('smoothing must be in (0, 1]')
    n = sphere.specindxn
    M = sphere._ntrunc
    K = -np.log(smoothing)
    return np.exp(-K * (n * (n + 1.) / (M * (M + 1.))) ** 2)


def topography_spectral(sphere, elevation, smoothing,
                        land_only=True):
    """Spectral coefficients of the model topography h (m).

    Arguments:
    * sphere     : Sphere
    * elevation  : xarray DataArray z(lat, lon) in m (default: load_etopo())
    * smoothing  : value of the spectral filter at the truncation wavenumber (1 = none)
    * land_only  : set negative elevations (ocean floor) to 0
    """
    if elevation is None:
        elevation = load_etopo()
    z = elevation.values
    if land_only:
        z = np.maximum(z, 0.)
    hq = area_average(z, elevation['lat'].values, elevation['lon'].values,
                      sphere.gqlat, sphere.gqlon)
    return sphere.to_spectral(hq).astype(np.complex128) * spectral_filter(sphere, smoothing)


def cross_contour_fraction(sln, sphere, threshold=0.1):
    """Fraction of the flow that crosses the height contours, over the mountains.

        <|v . grad h|> / <|v| |grad h|>   (cos(lat)-weighted, where h > threshold * max(h))

    sln : output Dataset of Solver (or a time mean of it) with u, v and w = v . grad h.
    2/pi = 0.64 for a uniform flow over a round mountain; 0 when the flow follows
    the height contours, i.e. goes around the mountains. Returns a float, or an
    array over time if sln has a time dimension.
    """
    hx, hy = sphere.gradient(sphere.hs, realm='spec', grid='linear')
    lon = ((sphere.glon + 180.) % 360.) - 180.
    grad = xr.DataArray(np.hypot(hx, hy), coords=dict(y=sphere.glat, x=lon), dims=['y', 'x'])
    grad = grad.sel(y=sln.y, x=sln.x)
    on = sln.h > threshold * float(sln.h.max())
    wt = np.cos(np.deg2rad(sln.y)) * on
    num = (np.abs(sln.w) * wt).sum(['y', 'x'])
    den = (np.hypot(sln.u, sln.v) * grad * wt).sum(['y', 'x'])
    out = num / den
    return float(out) if out.ndim == 0 else out.values
