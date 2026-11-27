"""Equilibrium potential temperature (K) at latitude in radians."""
import numpy as np


def sin2(latitude_rad, *, theta_equator_k, delta_theta_k):
    return theta_equator_k - delta_theta_k * np.sin(latitude_rad)**2
