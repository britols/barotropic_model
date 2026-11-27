## Vorticity equation

I use the same model as  [linz](#ref-linz). The model is defined by the non-divergent, incompressible, two-dimensional barotropic vorticity equation with a dissipation (D), and a prescribed forcing (F) that represents a baroclinic eddy stirring:

<a name="eq-1"></a>

$$
\frac{d (\zeta+f)}{d t} = D + F
\tag{1}
$$

where $\zeta$ and $f$ are relative and planetary vorticity respectively.

The model is solved using spherical harmonics. The total derivative of $\zeta + f$ in spherical coordinates is:

<a name="eq-2"></a>

$$
\frac{d(\zeta + f)}{dt} = \frac{\partial (\zeta + f)}{\partial t} + \frac{u}{a\cos\phi} \frac{\partial (\zeta + f)}{\partial \lambda} + \frac{v}{a} \frac{\partial (\zeta + f)}{\partial \phi}
\tag{2}
$$

where $\lambda$ is longitude, $\phi$ is latitude, u is the zonal wind speed, v is the meridional wind speed and a is the Earth's radius. $f = 2 \Omega \sin (\phi)$ is a function of latitude only, thus $\partial f/\partial t = 0$ and $\partial f/\partial \lambda = 0$. Re-writing Equation [(1)](#eq-1):

<a name="eq-3"></a>

$$
\frac{\partial \zeta}{\partial t} + \frac{u}{a\cos\phi} \frac{\partial \zeta}{\partial \lambda} + \frac{v}{a} \frac{\partial \zeta}{\partial \phi} + \beta v = -r \zeta + F
\tag{3}
$$

where r is an inverse frictional time scale,  $\beta = 2 \Omega \cos\phi/a$, and $\Omega$ is Earth's angular velocity.

The variables are decomposed in a mean background flow that is time invariant (U, V, Z) and a perturbation (u', v', $\zeta '$):

$$
\begin{aligned}
u &= U + u', & U &= u_a \cos\phi, \\
v &= V + v', & V &= 0, \\
\zeta &= Z + \zeta', & Z &= -\frac{1}{a\cos\phi} \frac{d(U\cos\phi)}{d\phi}.
\end{aligned}
$$

Substituting in Eq. [(3)](#eq-3):

<a name="eq-4"></a>

$$
\frac{\partial \zeta '}{\partial t} + \frac{u_a}{a} \frac{\partial \zeta '}{\partial \lambda} + \frac{u'}{a\cos\phi} \frac{\partial \zeta '}{\partial \lambda} + \frac{v'}{a} \frac{\partial \zeta '}{\partial \phi} + v' \left( \frac{1}{a} \frac{d Z }{d\phi} + \beta \right)  = -r \zeta ' + F
\tag{4}
$$

We linearize Eq. [(4)](#eq-4) and assume the eddy-eddy terms are small and can be dropped:

<a name="eq-5"></a>

$$
\frac{\partial \zeta '}{\partial t} + \frac{u_a}{a} \frac{\partial \zeta '}{\partial \lambda}  + v' \left( \frac{1}{a} \frac{d Z }{d\phi} + \beta \right)  = -r \zeta ' + F
\tag{5}
$$

According to Eq. [(5)](#eq-5), vorticity perturbations ($\zeta '$) are advected exclusively by the background mean flow ($u_a$).

The perturbed wind field (u', v') can be calculated during any step of the simulation by defining  a stream function ($\psi '$), in which $u' = -\frac{1}{a}\frac{\partial \psi '}{\partial \phi}$ and $v' = \frac{1}{a \cos\phi}\frac{\partial \psi '}{\partial \lambda}$ and solving $\zeta ' = \nabla^2 \psi$.

## Advection-diffusion equation

Air parcels are transported by the wind field. To model this process, we define the advection-diffusion equation as a passive tracer. In other words, the potential temperature ($\theta$) field doesn't affect the wind field. We parametrize diabatic heating using a Newtonian relaxation toward an equilibrium temperature profile $\theta_{eq}$:

<a name="eq-6"></a>

$$
\frac{d\theta}{dt} = -\frac{\theta - \theta_{eq}}{\tau}
\tag{6}
$$

where $\tau$ is the thermal relaxation time scale and

<a name="eq-7"></a>

$$
\theta_{eq} = \theta_0 - \Delta\theta \sin^2\phi
\tag{7}
$$

with $\theta_0$ the temperature at the Equator and $\Delta\theta$ the equator-to-pole gradient. Expanding the total derivative in spherical coordinates:

<a name="eq-8"></a>

$$
\frac{\partial \theta}{\partial t} + \frac{u}{a\cos\phi}\frac{\partial \theta}{\partial \lambda} + \frac{v}{a}\frac{\partial \theta}{\partial \phi} = -\frac{\theta - \theta_{eq}}{\tau}
\tag{8}
$$

We set $\theta(\phi,\lambda,t) = \theta_{eq}(\phi) + \theta ' (\phi,\lambda,t)$, and impose that $\theta$ is transported by the perturbed wind field (u',v'):

<a name="eq-9"></a>

$$
\frac{\partial \theta '}{\partial t} + \frac{u'}{a\cos\phi}\frac{\partial \theta '}{\partial \lambda} + \frac{v '}{a}\frac{\partial \theta '}{\partial \phi} + \frac{v '}{a}\frac{d \theta_{eq}}{d \phi}= -\frac{\theta '}{\tau}
\tag{9}
$$

Unlike the vorticity equation, we don't drop the eddy-eddy terms. The non-linear term $\frac{v '}{a}\frac{\partial \theta '}{\partial \phi}$ is particularly important because it represents the meridional advection by the eddies, it moves warm air poleward and cold air equatorward.

## Numerical integration

The model is integrated numerically in the sphere using a spectral transform method. Each field is defined as a sum of spherical harmonics ($Y_n^m$), where m is the harmonic zonal wavenumber and n is the total wavenumber:

<a name="eq-10"></a>

$$
\zeta (\phi,\lambda,t) = \sum_n^N \sum_m^n \zeta^m_n(t) Y_n^m (\phi,\lambda)
\tag{10}
$$

Harmonics are truncated at wavenumber N. Any harmonic with wavelength smaller than $2\pi a/N$ is not resolved by the model (for example, for N=42, $2\pi a/N$ = 950 km). The relation of m, n and N is $m \le n \le N$.

By using a spectral grid, the solution of $\zeta ' = \nabla^2 \psi$ becomes:

<a name="eq-11"></a>

$$
\psi'^{m}_n = -\frac{a^2}{n(n+1)}\zeta'^{m}_n
\tag{11}
$$

The spectral grid is converted into a latitude and longitude grid for integration of products of fields. A quadratic grid of 3N+1 longitudes is used to prevent aliasing.

Finally, we add a hyperdiffusion term to Eq. [(5)](#eq-5) and Eq. [(9)](#eq-9) to remove the enstrophy that cascades to small scales, yielding the equations used in the model:

<a name="eq-12"></a>

$$
\frac{\partial \zeta '}{\partial t} + \frac{u_a}{a} \frac{\partial \zeta '}{\partial \lambda}  + v' \left( \frac{1}{a} \frac{d Z }{d\phi} + \beta \right)  = -r \zeta ' + F - \kappa\nabla^8\zeta'
\tag{12}
$$

<a name="eq-13"></a>

$$
\frac{\partial \theta'}{\partial t} + \frac{u'}{a\cos\phi}\frac{\partial \theta'}{\partial \lambda} + \frac{v'}{a}\frac{\partial \theta'}{\partial \phi} + \frac{v'}{a}\frac{d\theta_{eq}}{d\phi} = -\frac{\theta'}{\tau} - \kappa\nabla^8\theta'
\tag{13}
$$

## Forcing

The forcing F that acts as a stirring of the barotropic flow by baroclinic eddies is defined as a stochastic forcing:

<a name="eq-14"></a>

$$
F = A \exp \left[-\left(\frac{|\phi| - \phi_0}{d\phi}\right)^2\right] Re[W(t) \exp(i k \lambda)]
\tag{14}
$$

Eq. [(14)](#eq-14) is the same used in  [linz](#ref-linz), where W(t) is randomly sampled from a normal distribution with mean zero and variance 1. Figure [1](#fig-forcing) shows an example of a forcing with $\phi_0 = 45$ and k = 6.

<a name="fig-forcing"></a>

![Example stochastic forcing](forcing_example.png)

**Figure 1.** Left: Forcing zonal structure for $\phi_0 = 45$. Right: Forcing spatial structure for W = 0.21 + 0.98j and wavenumber k=6.

## Orography

To add orography to the model, the quasi-geostrophic potential vorticity becomes ([vallis](#ref-vallis)):

<a name="eq-15"></a>

$$
q = \zeta + f + \frac{f h}{H},
\tag{15}
$$

where $h(\phi,\lambda)$ is the height of the orography under a layer of mean depth $H$, with $h \ll H$. The new term represents a column of air that moves up a slope, is squashed and gains anticyclonic vorticity, or moves down a slope, is stretched and gains cyclonic vorticity.

Replacing $(\zeta + f)$ by q from  Eq. [(15)](#eq-15); Eq. [(12)](#eq-12) becomes:

<a name="eq-16"></a>

$$
\frac{\partial \zeta '}{\partial t} + \frac{u_a}{a} \frac{\partial \zeta '}{\partial \lambda}  + v' \left( \frac{1}{a} \frac{d Z }{d\phi} + \beta \right) + (\mathbf{U} + \mathbf{u}')\cdot\nabla\left(\frac{f h}{H}\right) = -r \zeta ' + F - \kappa\nabla^8\zeta'
\tag{16}
$$

Where $\mathbf{U} = (U, 0)$ and $\mathbf{u}' = (u', v')$.

I use ETOPO 2022 surface elevation data ([etopo](#ref-etopo)), with ocean points set to zero. It is area-averaged onto the model grid and truncated at wavenumber $N$.

## References

The LaTeX excerpt supplies citation keys. Add the corresponding bibliography entries here.

- <a name="ref-linz"></a> `linz`
- <a name="ref-vallis"></a> `vallis`
- <a name="ref-etopo"></a> `etopo`
