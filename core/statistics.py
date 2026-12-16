import numpy as np


def mean_error(values):
    x = np.asarray(values, dtype=float)
    return np.mean(x), np.std(x, ddof=1) / np.sqrt(len(x))

def z_score(value, error):
    if error <= 0:
        return np.nan
    return value / error

def odd(a_plus, a_minus):
    return (a_plus - a_minus) / 2.0

def even(a_plus, a_minus):
    return (a_plus + a_minus) / 2.0

def combine_errors(*errors):
    return np.sqrt(np.sum(np.asarray(errors, dtype=float)**2))

def acceleration_from_phase(phi, k_eff, T):
    return phi / (k_eff * T**2)
