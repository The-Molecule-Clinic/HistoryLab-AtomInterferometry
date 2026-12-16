from dataclasses import dataclass


@dataclass
class PhysicalParameters:
    g: float = 9.81
    k_eff: float = 1.6e7
    T: float = 2.0
    omega_earth: float = 7.2921159e-5

def acceleration_phase(g, k_eff, T):
    # Standard Mach-Zehnder light-pulse atom interferometer
    return k_eff * g * T**2

def rotation_phase(k_eff, Omega, T, area_factor=1.0):
    # Leading phenomenological rotational/Sagnac contribution.
    # Geometry-dependent factor is explicit rather than hidden.
    return 2.0 * k_eff * Omega * T**2 * area_factor

def standard_phase(params, Omega):
    gravity = acceleration_phase(params.g, params.k_eff, params.T)

    # We keep rotation separate so reversal analysis is transparent.
    rotation = rotation_phase(
        params.k_eff,
        Omega,
        params.T
    )

    return gravity + rotation

# Odd/even decomposition mirrors core/statistics.py (the canonical numpy
# statistics module); this stdlib-only chain avoids a numpy dependency
# by design — keep the formulas in sync.
def odd_phase(phi_plus, phi_minus):
    return 0.5 * (phi_plus - phi_minus)

def even_phase(phi_plus, phi_minus):
    return 0.5 * (phi_plus + phi_minus)
