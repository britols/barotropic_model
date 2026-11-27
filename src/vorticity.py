"""Forced barotropic vorticity equation
"""
import numpy as np




class BarotropicVorticity:
    """Barotropic vorticity dynamics that supply (u', v') to the tracer."""

    def __init__(self, sphere, rs, retain_eddy_eddy_terms, forcing):
        self.sphere = sphere
        self.rs = rs
        self.retain_eddy_eddy_terms = retain_eddy_eddy_terms
        self.forcing = forcing
        # fraction of the topography switched on (the Solver ramps it during spin-up)
        self.topo_factor = 1.0
        # non-divergent flow: dummy divergence in spectral space
        self._ds = np.zeros((sphere.nspecindx,), dtype=np.complex128)

    def initial_state(self):
        """Spectral coefficients of the initial vorticity perturbation."""
        return self.sphere.to_spectral(self.sphere.vortp)

    def winds(self, zs):
        """Perturbation winds (u', v') on the quadratic grid from spectral zeta'."""
        return self.sphere.vrtdiv2uv(zs, self._ds, realm='spec', grid='quad')

    def tendency(self, zs, u, v):
        """Explicit tendency of zeta' in spectral space (includes forcing)."""
        sp = self.sphere
        z = sp.to_quad_grid(zs)
        terrain = self.topo_factor * sp.qtopo
        background_pv = sp.f + sp.Z + terrain
        # The prescribed zonal wind advects f + Z by exactly zero. Omit
        # that flux before taking the numerical curl to preserve steady flow.
        du = (z + terrain) * sp.V + background_pv * v
        dv = -(z + terrain) * sp.U - background_pv * u
        if self.retain_eddy_eddy_terms:
            du += z * v
            dv -= z * u

        # frictional damping
        du += -u * self.rs
        dv += -v * self.rs

        dz, _ = sp.sq.getvrtdivspec(du, dv, sp._ntrunc)
        # spharm returns complex64; promote before adding the (complex128) forcing
        dz = dz.astype(np.complex128)
        dz += self.forcing()
        return dz
