import numpy as np

LAMBDA = 780e-9
K_EFF = 4*np.pi/LAMBDA

def phase_from_acceleration(a, T):
    return K_EFF * a * T**2

def acceleration_from_phase(phi, T):
    return phi / (K_EFF*T**2)

def residual(measured, standard):
    return measured - standard
