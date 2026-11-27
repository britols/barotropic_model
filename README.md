
Code used for the EAS 6520 term project on Fall 2026. The project explores how mid-latitude temperature skewness can be shaped by the advection of temperature by eddies. The forced barotropic model is similar to [Linz et al. (2018)](https://doi.org/10.1029/2018GL079324). The original code for the model is forked from [bm3_forced_barotropic](https://github.com/cdb227/bm3_forced_barotropic)

# Barotropic model and air parcel tracker

Note: For a more comprehensive derivation of the model equations, see: `model-equations.md`

The model solves the non-divergent, incompressible, two-dimensional barotropic vorticity equation which includes a dissipation term (D) and a prescribed forcing term (F):

$$
\frac{d (\zeta+f)}{d t} = D + F
\tag{1}
$$

Air parcels are transported using an advection-diffusion equation, whereby potential temperature ($\theta$) is relaxed toward an equilibrium state ($\theta_{eq}$) at time scale ($\tau$):

$$
\frac{d\theta}{dt} = -\frac{\theta - \theta_{eq}}{\tau}
\tag{2}
$$

The model is integrated numerically in the sphere using a spectral transform method. Each field is defined as a sum of spherical harmonics ($Y_n^m$), where m is the harmonic zonal wavenumber and n is the total wavenumber. Harmonics are truncated at wavenumber N. Any harmonic with wavelength smaller than $2\pi a/N$ is not resolved by the model (for example, for $N=42$, $2\pi a/N = 950\,\mathrm{km}$). The relation of m, n and N is $m \le n \le N$.

Using the model default parameters, the variables are decomposed in a mean background flow that is time invariant (U, V, Z) and a perturbation (u', v', $\zeta '$):

$$
\begin{aligned}
u &= U + u', & U &= u_a \cos\phi, \\
v &= V + v', & V &= 0, \\
\zeta &= Z + \zeta', & Z &= -\frac{1}{a\cos\phi} \frac{d(U\cos\phi)}{d\phi}.
\end{aligned}
$$

The vorticity equation is linearized (eddy-eddy terms are dropped) and the advection-diffusion contains only the perturbed wind field, both of which can be reverted by changing model parameters. The two equations used in the model in spherical coordinates are:

$$
\frac{\partial \zeta '}{\partial t} + \frac{u_a}{a} \frac{\partial \zeta '}{\partial \lambda}  + v' \left( \frac{1}{a} \frac{d Z }{d\phi} + \beta \right)  = -r \zeta ' + F - \kappa\nabla^8\zeta'
\tag{3}
$$

$$
\frac{\partial \theta'}{\partial t} + \frac{u'}{a\cos\phi}\frac{\partial \theta'}{\partial \lambda} + \frac{v'}{a}\frac{\partial \theta'}{\partial \phi} + \frac{v'}{a}\frac{d\theta_{eq}}{d\phi} = -\frac{\theta'}{\tau} - \kappa\nabla^8\theta'
\tag{4}
$$

The test run uses the following parameters:

| Parameter | Symbol | Value |
| --- | --- | --- |
| Spectral truncation | $N$ | 42 |
| Time step | | 1200 s |
| Background wind | $u_a$ | $12\,\mathrm{m\,s^{-1}}$ |
| Frictional time scale | $1/r$ | 2 days |
| Hyperdiffusion | $\kappa\nabla^8$ | E-folding time of 0.1 day at $n = N$ |
| Stirring amplitude | $A$ | $8 \times 10^{-10}\,\mathrm{s^{-2}}$ |
| Stirring zonal wavenumber | $k$ | 6 |
| Stirring latitude | $\phi_0$ | $40^\circ$ |
| Stirring width | $d\phi$ | $10^\circ$ |
| Thermal relaxation time scale | $\tau$ | 8 days |
| Equatorial temperature | $\theta_0$ | 300 K |
| Equator-to-pole temperature difference | $\Delta\theta$ | 45 K |

The stirring parameters are used in the forced term; the same used by Linz et al. (2018):

$$
F = A \exp \left[-\left(\frac{|\phi| - \phi_0}{d\phi}\right)^2\right] Re[W(t) \exp(i k \lambda)]
\tag{5}
$$

When topography is turned on, vorticity in Eq. 1 becomes:

$$
q = \zeta + f + \frac{f h}{H},
\tag{6}
$$

where $h(\phi,\lambda)$ is the height of the orography under a layer of mean depth $H$, with $h \ll H$. The new term represents a column of air that moves up a slope, is squashed and gains anticyclonic vorticity, or moves down a slope, is stretched and gains cyclonic vorticity.

The test run uses for the layer depth H = 8 km.

## Installing

Install `uv` and a Fortran compiler such as `gfortran` to build `pyspharm`. On macOS with Homebrew, `brew install uv gcc` provides both. From the repository root, create the project environment and install the locked dependencies with

```sh
uv sync --locked
```

## Running the test case
```sh
.venv/bin/python -m src.run_case input.nml.test
```

The case saves the initial fields and daily history in `CASE/test/test.nc`. The time coordinate is in seconds. Restarts are possible using `CASE/test/restart.npz`. To continue the same experiment for another 720 steps (10 days), run

```sh
.venv/bin/python -m src.run_case input.nml.test --resume 720
```
## Custom cases

For a different experiment, copy the namelist to `input.nml.NEW_NAME` and edit it (Use `!` for comments).

- To keep the eddy-terms in the vorticity equation: in `&vorticity`, set `retain_eddy_eddy_terms` to  `.true.` 

- To enable advection by the background flow: in `&advection_diffusion`,set `background_flow_advects_theta` to  `.true.` 

## Forcing, theta profile, background wind, and topography

- Forcings are stored on `INPUT/forcing`, check `linz.py` for reference. The simulation uses the forced defined in `&forcing`

- $\theta_{eq}$ profiles are stored on `INPUT/profiles`, check `sin2.py` for reference. The simulation uses the forced defined in `&theta_equilibrium`

- Some options for background wind field can be used in `&background`. Available (`name`: `parameters`):       
    - `solid`: `speed_m_s`, 
    - `rest`, 
    - `held85`: `a`, `b`, `c`, or 
    - `gaussian`: `amplitude`, `center_lat`, `stdev_lat` (latitudes and widths in degrees)

-  `&topography` `.true.` uses the ETOPO 2022 surface elevation
