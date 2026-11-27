import numpy as np
import spharm
import xarray as xr


class Sphere:
    """
    Gaussian grids, background fields and spherical harmonic transforms.
    """
    def __init__(self, truncation, radius_m, rotation_rate_s, background, profile):
        """Build the transforms, equilibrium temperature and steady background wind."""
        M = truncation
        self.radius_m = radius_m

        # Truncation
        self._ntrunc = M
        #linear grids
        self.nlon = 2*M + 1
        self.nlat = M + 1
        #quadratic grids
        self.nqlon = 3*M + 1
        self.nqlat = int(np.ceil((3*M + 1)/2))

        # Linear transform grid (for output)
        self.s = spharm.Spharmt(self.nlon, self.nlat, gridtype='gaussian',
                         rsphere=radius_m, legfunc='stored')

        # Quadradic transform grid (for numerics to avoid aliasing)
        self.sq = spharm.Spharmt(self.nqlon, self.nqlat, gridtype='gaussian',
                         rsphere=radius_m, legfunc='stored')
        
        # linear lat/lon grid in degrees
        self.glon = 360./self.nlon*np.arange(self.nlon)
        self.glat = spharm.gaussian_lats_wts(self.nlat)[0]
        self.glons,self.glats = np.meshgrid(self.glon,self.glat)

        # linear lat/lon grid in radians
        self.rlat = np.deg2rad(self.glat)
        self.rlon = np.deg2rad(self.glon)
        self.rlons, self.rlats = np.meshgrid(self.rlon, self.rlat)

        # quad. lat/lon grid in degrees
        self.gqlon = 360./self.nqlon*np.arange(self.nqlon)
        self.gqlat = spharm.gaussian_lats_wts(self.nqlat)[0]
        self.gqlons,self.gqlats = np.meshgrid(self.gqlon,self.gqlat)

        # quad. lat/lon grid in radians
        self.rqlat = np.deg2rad(self.gqlat)
        self.rqlon = np.deg2rad(self.gqlon)
        self.rqlons, self.rqlats = np.meshgrid(self.rqlon, self.rqlat)

        # assign body parameters from constants
        self.f =  2.*rotation_rate_s*np.sin(self.rqlats)
        self.beta = 2.*rotation_rate_s*np.cos(self.rqlats)/radius_m
        
        #define zonal mean background wind profiles
        self.set_base_state(**background)
        
        #nondivergent flow
        self.vortp_div = np.zeros(self.rqlats.shape, dtype = 'd')
        self.vortp_div_lin = np.zeros(self.rlats.shape, dtype = 'd')

        #temp. distribution
        self.thetaeq     = profile(self.rqlats)
        self.thetaeq_lin = profile(self.rlats)
        
        #initial temp of sphere is the equil. temp.
        self.theta = self.thetaeq
        self.dxthetam, self.dythetam  = self.gradient(self.thetaeq, grid = 'quad')
        
        #perturbation fields (none by default)
        self.vortp = np.zeros(self.gqlats.shape)
        self.thetap= np.zeros(self.gqlats.shape)
        
        #nspectral
        #truncation (based on grid)
        self.nspecindx = self.to_spectral(self.rlats).shape[0]
        #index of m,n components for spherical harmonics
        self.specindxm, self.specindxn = spharm.getspecindx(self._ntrunc)
        
        #eigenvalues of the laplacian matrix
        self._laplacian_eigenvalues = (
                self.specindxn * (1. + self.specindxn) / radius_m / radius_m
                ).astype(np.complex128, casting="same_kind")

        #flat bottom by default (see set_topography)
        self.has_topography = False
        self.qtopo = 0.0

    def set_topography(self, h, H, smoothing, land_only, f0=None):
        """
        Set the bottom topography h, which enters the vorticity equation through the
        topographic vorticity  q_topo = f h / H  (q = zeta + f + q_topo).

        Arguments:
        * h : 'etopo' -> ETOPO 2022 surface elevation in INPUT/terrain
              xarray DataArray z(lat, lon) in m -> any elevation map, regridded the same way
              ndarray on the quadratic grid (nqlat, nqlon) -> used as given (spectrally truncated)
              None     -> flat bottom
        * H : mean depth of the barotropic layer (m)
        * f0 : None uses the local Coriolis parameter f = 2 Omega sin(phi) (valid on the
               whole sphere); a number uses a constant f0 (beta-plane QG form)
        * smoothing : spectral filter value at the truncation wavenumber (1 = none), against
                      Gibbs ringing; applies to 'etopo' and DataArray input
        * land_only : set ocean (negative) elevations to zero
        """
        from . import topography as topo_mod
        self.H = H
        self.topo_f0 = f0
        if h is None:
            hs = np.zeros(self.nspecindx, dtype=np.complex128)
        elif isinstance(h, str):
            if h != 'etopo':
                raise ValueError("h must be 'etopo', a DataArray, an array or None")
            hs = topo_mod.topography_spectral(self, None, smoothing, land_only)
        elif isinstance(h, xr.DataArray):
            hs = topo_mod.topography_spectral(self, h, smoothing, land_only)
        else:
            h = np.asarray(h, dtype=float)
            if h.shape != self.rqlats.shape:
                raise ValueError('h array must be on the quadratic grid ' + str(self.rqlats.shape))
            hs = self.to_spectral(h).astype(np.complex128)
        self.hs = hs
        self.h = self.to_quad_grid(hs)          # topography on the quadratic grid (m)
        self.h_lin = self.to_linear_grid(hs)    # and on the linear (output) grid
        fq = self.f if f0 is None else f0
        self.qtopo = fq * self.h / H            # topographic vorticity f h / H (1/s)
        self.has_topography = bool(np.any(self.h != 0))

        
    def set_ics(self, ics):
        """
        set the perturbation vorticity and temperature field
        Parameters:
            ics (array : (2,nlat,nlon) : initial conditions of vorticity perturbation and temp perturbation, respectively
        """
        self.vortp = ics[0]
        self.thetap = ics[1]
        
    def set_base_state(self, name, **parameters):
        winds = {"solid": self.solid_body, "held85": self.held_1985, "gaussian": self.gaussian_jet}
        if name == "rest" and not parameters:
            self.solid_body(0.0)
        else:
            winds[name](**parameters)
        self.base_state = name
        #mean vorticity field based on background winds (recomputed whenever the base state changes)
        self.Z,_     = self.uv2vrtdiv(self.U, self.V, grid = 'quad')
        self.Z_lin,_ = self.uv2vrtdiv(self.U, self.V, grid = 'linear')
    ##+++spectral transforms+++    
    def to_spectral(self, field_grid):
        """Transform a gridded field into spectral space.
        Parameters:
            field_grid (array): Gridded representation of input field.
        Returns:
            Spectral representation of input field.
        """
        if field_grid.shape[0] == self.nlat:
           return self.s.grdtospec(field_grid, self._ntrunc)
        elif field_grid.shape[0] == self.nqlat:
           return self.sq.grdtospec(field_grid, self._ntrunc)
        else:
           raise ValueError('Shape ' + str(field_grid.shape) + ' of gridded field does not match linear or quadratic grid.')

    def to_linear_grid(self, field_spectral):
        """Transform a spectral field into grid space.
        Parameters:
            field_spectral (array): Spectral representation of input field.
        Returns:
            Gridded representation of input field.
        """
        return self.s.spectogrd(field_spectral)

    def to_quad_grid(self, field_spectral):
        """Transform a spectral field into grid space.
        Parameters:
            field_spectral (array): Spectral representation of input field.
        Returns:
            Gridded representation of input field.
        """
        return self.sq.spectogrd(field_spectral)

    def uv2vrtdiv(self, u, v, grid='quad'):
        """
        Vorticity and divergence from u and v wind
        Input: u and v (either linear or quadratic grid)
        Output: vorticity and divergence (grid specified by argument)
        """

        if u.shape[0] == self.nlat:
            vrts, divs = self.s.getvrtdivspec(u, v, ntrunc=self._ntrunc)
        elif u.shape[0] == self.nqlat:
            vrts, divs = self.sq.getvrtdivspec(u, v, ntrunc=self._ntrunc)
        else:
            raise ValueError('Shape ' + str(u.shape) + ' of gridded winds does not match linear or quadratic grid.')

        if grid == 'linear':
            s = self.s
        elif grid == 'quad':
            s = self.sq
        else:
            raise ValueError('grid (%s) must be either "linear" or "quad".' % grid)

        vrtg = s.spectogrd(vrts)
        divg = s.spectogrd(divs)
        return(vrtg, divg)

    def uv2sfvp(self, u, v, trunc=None):
        """
        Geostrophic streamfuncion and
        velocity potential from u and v winds
        Input: u and v (grid)
        Output: strf and vel potential (grid)
        """

        psig, chig = self.s.getpsichi(u, v, ntrunc=trunc)
        return(psig, chig)

    def vrtdiv2uv(self, vrt, div, realm = 'grid', grid = 'linear'):
        """
        # u and v wind from vorticity and divergence
        # Input: vrt, div (either grid or spec)
        # Output: u and v (grid)
        """
        if grid == 'linear':
           s = self.s
        elif grid == 'quad':
           s = self.sq
        else:
           raise ValueError('grid (%s) must be either "linear" or "quad".' % grid)

        if realm in ['g', 'grid']:
           vrts = self.to_spectral(vrt)
           divs = self.to_spectral(div)
        elif realm in ['s', 'spec', 'spectral']:
            vrts = vrt
            divs = div
        else:
            raise ValueError("realm (%s) must be either 'grid' or 'spectral'" % realm)

        ug, vg = s.getuv(vrts, divs)
        return(ug, vg)

    def gradient(self, var, realm = 'grid', grid = 'linear'):
        """
        Calculate horizontal gradients
        Input: var
        Output: dvar/dx, dvar/dy
        """
        if grid == 'linear':
           s = self.s
        elif grid == 'quad':
           s = self.sq
        else:
           raise ValueError('grid (%s) must be either "linear" or "quad".' % grid)

        if realm in ['g', 'grid']:
            try:
                var = var.filled(fill_value=np.nan)
            except AttributeError:
                pass
            if np.isnan(var).any():
                raise ValueError('var cannot contain missing values')
            try:
                varspec = self.to_spectral(var)
            except ValueError:
                raise ValueError('input field is not compatitble')
        elif realm in ['s', 'spec', 'spectral']:
            varspec = var
        else:
            raise ValueError("realm (%s) must be either 'grid' or 'spectral'" % realm)
        
        return s.getgrad(varspec)
    
    def laplace(self, f, n = 1):
        """Laplacian of an input field.
        Parameters:
            f (array): 2D input field.
            n (integer): power of laplacian to compute; n = 1 corresponds to \nabla^2, n=2 to \nabla^4, etc.
        Returns:
            Gridded Laplacian of **f**.
        """
        lap = self.laplace_spectral(self.to_spectral(f), n)
        return self.to_linear_grid(lap) if f.shape[0] == self.nlat else self.to_quad_grid(lap)

    def laplace_spectral(self, f, n = 1):
        """`laplace` with spectral in- and output fields: (-lambda)^n * f."""
        return (-self._laplacian_eigenvalues) ** n * f
    

    def Jacobian(self,A,B):
        """ Returns the Jacobian of two fields (A,B)"""
        #dadx*dbdy + ddx(a*dbdy) + ddy(b*dadx)
        def KK(a,dadx,b,dbdy): return dadx*dbdy + self.gradient(a*dbdy)[0] + self.gradient(b*dadx)[1]
        def K(a,b): return KK(a,self.gradient(a)[0], b,self.gradient(b)[1]) # avoids computing da/dx, db/dy twice
        J = (K(A,B)-K(B,A)) / 3.
        return J
    
    
    ####+++Several possibly useful background flow configurations+++####
    def solid_body(self, speed_m_s):
        """Zonal wind profile in solid body rotation"""
        u = speed_m_s*np.cos(self.rqlats)
        v = np.zeros_like(u)

        self.U = u
        self.V = v

    def held_1985(self, a, b, c):
        """Zonal wind profile similar to that of the upper troposphere.
        Parameters:
            A (number): Coefficient for cos-term.
            B (number): Coefficient for cos³-term.
            C (number): Coefficient for cos⁶sin²-term.

        Introduced by Held (1985), also used by Held and Phillips (1987) and
        Ghinassi et al. (2018).
        """
        cosphi = np.cos(self.rqlats)
        sinphi = np.sin(self.rqlats)
        u = (a * cosphi - b * cosphi**3 + c * cosphi**6 * sinphi**2)/2.0
        #no meridional wind
        v = np.zeros_like(u)
        
        self.U = u
        self.V = v
        
    def gaussian_jet(self, amplitude, center_lat, stdev_lat):
        """A bell-shaped, zonally-symmetric zonal jet.
        Parameters:
            amplitude (number): Peak zonal wind at the center of the jet in m/s.
            center_lat (number): Center of the jet in degrees.
            stdev_lat (number): Standard deviation of the jet in degrees.

        A linear wind profile in latitude is added to zero wind speeds at both
        poles.
        """
        u = amplitude * np.exp( -0.5 * (self.gqlats - center_lat)**2 / stdev_lat**2 )
        # Subtract a linear function to set u=0 at the poles
        u_south = u[-1,0]
        u_north = u[ 0,0]
        u = u - 0.5 * (u_south + u_north) + (u_south - u_north) * self.gqlats / 180.
        # No meridional wind
        v = np.zeros_like(u)
        
        self.U = u
        self.V = v

 
