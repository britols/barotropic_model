"""Parcel (trajectory) tracking in the model winds.

Parcels are moved with fourth-order Runge-Kutta, using the saved winds
interpolated linearly in time, latitude and longitude. Save output often
enough for the stretch your track (e.g. every 6 h : ``ofreq=18``
at ``dt=1200``)
"""
import warnings

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

SECONDS_PER_DAY = 86400

d2r = np.pi / 180.
r2d = 180. / np.pi


def _wrap(lon):
    """Longitudes to [-180, 180)."""
    return (lon + 180.) % 360. - 180.


def _background_winds(sln, sphere):
    """Background (U, V) on the output grid, laid out like ``sln`` (built as in Solver.to_flow)."""
    U, V = sphere.vrtdiv2uv(sphere.Z_lin, sphere.vortp_div_lin, realm='grid', grid='linear')
    bg = xr.Dataset(dict(u=(('y', 'x'), U), v=(('y', 'x'), V)),
                    coords=dict(y=sphere.glat[:], x=sphere.glon[:]))
    bg = bg.assign_coords(x=_wrap(bg.x)).sortby('x').sortby('y')
    return bg.reindex(x=sln.x, y=sln.y, method='nearest', tolerance=1e-6)


def _periodic(a):
    """Copy the edge longitude columns to the other side, so interpolation works across the dateline."""
    return np.concatenate([a[..., -1:], a, a[..., :1]], axis=-1)


def calculate_trajectories(sln, lon0, lat0, t0, days, backward=False, winds='total',
                           sphere=None, substeps=1):
    """
    Track parcels through the winds of a model run.

    Arguments:
    * sln (Dataset)        : output of Solver.integrate_dynamics (needs u, v, thetap, theta)
    * lon0, lat0 (deg)     : start positions; scalars or arrays, one value per parcel
    * t0 (s)               : start time; a scalar, or one value per parcel
    * days (float)         : how long to track each parcel
    * backward (bool)      : True traces where the parcels came from (back in time)
    * winds ('total' or 'eddy') : 'eddy' removes the background wind, matching runs with
                             tracer_advect_background=False (needs ``sphere``)
    * sphere (Sphere)      : the Sphere used for the run (only for winds='eddy')
    * substeps (int)       : Runge-Kutta steps between two saved times

    Returns an xarray Dataset with dims (lag, parcel): lon, lat, time (s), and
    thetap, theta interpolated along each path. ``lag`` is days since t0
    (negative when backward); lag=0 is the start position.
    """
    radius_m = sphere.radius_m if sphere is not None else sln.attrs.get('radius_m', 6371000.)
    if winds not in ('total', 'eddy'):
        raise ValueError("winds must be 'total' or 'eddy'")
    lon0, lat0, t0 = np.broadcast_arrays(np.atleast_1d(np.asarray(lon0, float)),
                                         np.atleast_1d(np.asarray(lat0, float)),
                                         np.atleast_1d(np.asarray(t0, float)))
    g = sln.sortby('y').transpose('time', 'y', 'x')
    time, y, x = g.time.values, g.y.values, g.x.values

    u, v = g.u.values, g.v.values
    if winds == 'eddy':
        if sphere is None:
            raise ValueError("winds='eddy' needs the Sphere used for the run: sphere=...")
        bg = _background_winds(g, sphere)
        u = u - bg.u.values
        v = v - bg.v.values

    dt_out = time[1] - time[0]
    nsteps = int(round(days * SECONDS_PER_DAY / dt_out))
    sign = -1. if backward else 1.
    t_end = t0 + sign * nsteps * dt_out
    eps = 1e-6 * dt_out
    if min(t0.min(), t_end.min()) < time[0] - eps or max(t0.max(), t_end.max()) > time[-1] + eps:
        raise ValueError('parcel times %.2f-%.2f days are outside the run (%.2f-%.2f days)'
                         % (min(t0.min(), t_end.min()) / SECONDS_PER_DAY,
                            max(t0.max(), t_end.max()) / SECONDS_PER_DAY,
                            time[0] / SECONDS_PER_DAY, time[-1] / SECONDS_PER_DAY))

    xp = np.concatenate([[x[-1] - 360.], x, [x[0] + 360.]])

    def interpolator(a):
        return RegularGridInterpolator((time, y, xp), _periodic(a))

    fu, fv = interpolator(u), interpolator(v)
    fthp, fth = interpolator(g.thetap.values), interpolator(g.theta.values)

    clamped = np.zeros(lon0.shape, bool)

    def clamp(lat):
        out = (lat < y[0]) | (lat > y[-1])
        clamped[out] = True
        return np.clip(lat, y[0], y[-1])

    def points(lon, lat, t):
        return np.column_stack([np.clip(t, time[0], time[-1]), lat, _wrap(lon)])

    def rates(lon, lat, t):
        """d(lon)/dt and d(lat)/dt in degrees per second."""
        lat = clamp(lat)
        p = points(lon, lat, t)
        return (r2d * fu(p) / (radius_m * np.cos(d2r * lat)),
                r2d * fv(p) / radius_m)

    lon = np.empty((nsteps + 1, lon0.size))
    lat = np.empty((nsteps + 1, lon0.size))
    lon[0], lat[0] = _wrap(lon0), clamp(lat0.copy())
    L, P, t = lon[0].copy(), lat[0].copy(), t0.copy()
    h = sign * dt_out / substeps
    for k in range(nsteps):
        for _ in range(substeps):
            a1 = rates(L, P, t)
            a2 = rates(L + h/2 * a1[0], P + h/2 * a1[1], t + h/2)
            a3 = rates(L + h/2 * a2[0], P + h/2 * a2[1], t + h/2)
            a4 = rates(L + h * a3[0],   P + h * a3[1],   t + h)
            L = _wrap(L + h/6 * (a1[0] + 2*a2[0] + 2*a3[0] + a4[0]))
            P = clamp(P + h/6 * (a1[1] + 2*a2[1] + 2*a3[1] + a4[1]))
            t = t + h
        lon[k + 1], lat[k + 1] = L, P

    if clamped.any():
        warnings.warn('%d parcel(s) reached the last grid latitude (%.1f); their latitude was held there.'
                      % (clamped.sum(), y[-1]))

    lag = sign * dt_out * np.arange(nsteps + 1) + 0.   # + 0. turns -0. into 0.
    times = t0[None, :] + lag[:, None]
    p = points(lon.ravel(), lat.ravel(), times.ravel())
    dims = ('lag', 'parcel')
    return xr.Dataset(
        dict(lon=(dims, lon), lat=(dims, lat), time=(dims, times),
             thetap=(dims, fthp(p).reshape(lon.shape)),
             theta=(dims, fth(p).reshape(lon.shape))),
        coords=dict(lag=lag / SECONDS_PER_DAY, parcel=np.arange(lon0.size)),
        attrs=dict(winds=winds, backward=int(backward)))
