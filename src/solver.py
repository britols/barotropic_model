"""Time integration of the coupled vorticity (wind source) + tracer system.

Leapfrog with a Robert-Asselin filter (forward Euler on the first step) and
implicit spectral hyperdiffusion.
"""
import numpy as np
import xarray as xr
from .advection import AdvectionDiffusion
from .vorticity import BarotropicVorticity


class Solver:
    """Advance the two spectral fields, retaining two time levels for leapfrog."""

    def __init__(self, sphere, forcing, *, timestep_s, robert_filter,
                 friction_days, relaxation_days, retain_eddy_eddy_terms,
                 background_flow_advects_theta, laplacian_power,
                 truncation_efolding_days, ramp_days):
        self.sphere = sphere
        self.dt = timestep_s
        self.r = robert_filter
        self.ramp_s = ramp_days * 86400
        self.step = 0
        lap = abs(sphere._laplacian_eigenvalues)
        self.damping = (lap / lap.max())**laplacian_power / (86400 * truncation_efolding_days)
        self.vorticity = BarotropicVorticity(sphere, 1 / (86400 * friction_days),
                                             retain_eddy_eddy_terms, forcing)
        self.temperature = AdvectionDiffusion(sphere, 1 / (86400 * relaxation_days),
                                               background_flow_advects_theta)
        # Rows are vorticity and temperature, columns are spectral coefficients.
        self.current = np.array([sphere.to_spectral(sphere.vortp),
                                 sphere.to_spectral(sphere.thetap)], dtype=np.complex128)
        self.previous = self.current.copy()

    def advance(self):
        if self.ramp_s > 0:
            self.vorticity.topo_factor = min(1., self.step * self.dt / self.ramp_s)
        z, theta = self.current
        u, v = self.vorticity.winds(z)
        tendency = np.array([self.vorticity.tendency(z, u, v),
                             self.temperature.tendency(theta, u, v)])
        # Forward Euler at startup; subsequent leapfrog updates span two steps.
        interval = self.dt if self.step == 0 else 2 * self.dt
        following = (self.previous + interval * tendency) / (1 + interval * self.damping)
        filtered = (1 - 2*self.r) * self.current + self.r * (following + self.previous)
        self.previous, self.current = filtered, following
        self.step += 1

    def integrate_dynamics(self, steps, output_every_steps):
        """Return scheduled history through the end of this segment."""
        sp = self.sphere
        times, vort, temp = [], [], []

        def record():
            times.append(self.step * self.dt)
            vort.append(sp.to_linear_grid(self.current[0]))
            temp.append(sp.to_linear_grid(self.current[1]))

        if self.step == 0:
            record()
        for _ in range(steps):
            self.advance()
            if self.step % output_every_steps == 0:
                record()
        if not times:
            return None
        coords = dict(time=times, y=sp.glat, x=sp.glon)
        vortp = xr.DataArray(np.asarray(vort), coords=coords, dims=("time", "y", "x"))
        thetap = xr.DataArray(np.asarray(temp), coords=coords, dims=vortp.dims)
        history = self.to_flow(vortp, thetap)
        history.time.attrs["long_name"] = "elapsed model time in seconds"
        history.attrs["radius_m"] = sp.radius_m
        return history

    def to_flow(self, vortp, thetap):
        """Build the output Dataset from the perturbation fields.

        Variables: vortp/thetap (perturbations), vort/theta (totals, incl. background
        vorticity and theta_eq) and total winds u, v. x in -180..180, y in -90..90.
        With topography also: h (bottom height, m) and w = u dh/dx + v dh/dy, the
        vertical velocity (m/s) forced by the total flow at the lower boundary
        (positive: upslope flow).
        """
        N, Ny, Nx = vortp.shape
        vort = (vortp + self.sphere.Z_lin).rename('vort')
        uo = np.zeros((N, Ny, Nx), 'd')
        vo = np.zeros((N, Ny, Nx), 'd')
        for i in range(N):
            uo[i], vo[i] = self.sphere.vrtdiv2uv(vort[i].values, self.sphere.vortp_div_lin,
                                                 realm='grid', grid='linear')

        crds = [vortp.time[:], vortp.y[:], vortp.x[:]]
        vortp = vortp.rename('vortp')
        thetap = thetap.rename('thetap')
        theta = (thetap + self.sphere.thetaeq_lin).rename('theta')
        u = xr.DataArray(uo, name='u', coords=crds, dims=['time', 'y', 'x'])
        v = xr.DataArray(vo, name='v', coords=crds, dims=['time', 'y', 'x'])

        data_vars = dict(vort=vort, vortp=vortp, u=u, v=v, thetap=thetap, theta=theta)
        if self.sphere.has_topography:
            hx, hy = self.sphere.gradient(self.sphere.hs, realm='spec', grid='linear')
            data_vars['h'] = xr.DataArray(self.sphere.h_lin, name='h', coords=crds[1:], dims=['y', 'x'],
                                          attrs=dict(units='m', long_name='bottom topography'))
            data_vars['w'] = xr.DataArray(uo * hx + vo * hy, name='w', coords=crds, dims=['time', 'y', 'x'],
                                          attrs=dict(units='m/s', long_name='topographic vertical velocity v.grad(h)'))
        sln = xr.Dataset(data_vars=data_vars)
        sln = sln.assign_coords(x=(((sln.x + 180) % 360) - 180)).sortby('x')
        sln = sln.reindex(y=list(reversed(sln.y)))
        return sln
