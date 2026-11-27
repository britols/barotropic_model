"""Linz stirring (equation 14). Prepare the patterns once and draw W each step."""
import numpy as np


def linz(sphere, rng, *, amplitude_s2, zonal_wavenumber, latitude_deg, width_deg):
    if width_deg <= 0 or not 1 <= zonal_wavenumber <= sphere._ntrunc:
        raise ValueError("Linz forcing needs positive width and a resolved zonal wavenumber")
    mask = np.exp(-((abs(sphere.glats) - latitude_deg) / width_deg)**2)
    phase = zonal_wavenumber * sphere.rlons
    cosine = sphere.to_spectral(mask * np.cos(phase)).astype(np.complex128)
    sine = sphere.to_spectral(mask * np.sin(phase)).astype(np.complex128)
    cosine[sphere.specindxm != zonal_wavenumber] = 0
    sine[sphere.specindxm != zonal_wavenumber] = 0

    def tendency():
        real, imag = rng.standard_normal(2)
        return amplitude_s2 * (real * cosine - imag * sine)

    return tendency
