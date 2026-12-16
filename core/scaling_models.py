"""Model comparison and systematic budget for the HDX-001 protocol.

Implements the analysis stage documented in docs/EXPERIMENTAL_PROTOCOL.md:
five competing phenomenological models (M0-M4) for a possible
history-dependent odd-channel phase, information-criterion selection
(AIC / BIC) and the 10-component systematic error budget.

Canonical building blocks are reused, never redefined:

- odd/even decomposition and RSS error combination come from
  core/statistics.py (the single canonical statistics module);
- the final verdict goes through the canonical status machine in
  core/status.py (|Z| >= 5 -> CANDIDATE_ANOMALY; sigma_sys > 50% of
  sigma_total -> SYSTEMATICS_DOMINATE).

Information-criterion convention: all models see the same data and the same
total per-point uncertainty sigma_total = sqrt(sigma_stat^2 + sigma_sys^2),
so the additive Gaussian-likelihood constants cancel in every criterion and

    AIC = chi2 + 2 k            BIC = chi2 + k ln(n)

with chi2 the weighted residual sum of squares in units of sigma_total, k
the number of free parameters and n the number of records. Lower is better.

The module is numpy-only by design: the exponential models (M3/M4) are
fitted with a deterministic two-stage logarithmic scan over tau (scipy is
archive-only and must not enter the active pipeline).
"""

import math

import numpy as np

from .statistics import combine_errors, even, odd
from .status import classify_status

#: Competing models of docs/EXPERIMENTAL_PROTOCOL.md Section 4.
MODEL_SPECS = {
    "M0": {"k": 0, "formula": "D = 0"},
    "M1": {"k": 1, "formula": "D = A * Omega"},
    "M2": {"k": 1, "formula": "D = A * Omega**2"},
    "M3": {"k": 2, "formula": "D = A * Omega * exp(-T / tau)"},
    "M4": {"k": 2, "formula": "D = A * Omega * Tprep * exp(-T / tau)"},
}

MODEL_NAMES = ("M0", "M1", "M2", "M3", "M4")

#: Per-model fit status labels. UNIDENTIFIABLE_DESIGN marks an exponential
#: model (M3/M4) whose design carries no variation in the readout time T (or,
#: for M4, no variation in T_prep): A and tau are then mathematically
#: degenerate, the fit is reported with AIC = BIC = inf and excluded from
#: winner selection instead of crashing or overfitting.
FIT_STATUS_OK = "OK"
FIT_STATUS_UNIDENTIFIABLE = "UNIDENTIFIABLE_DESIGN"

#: The 10 components of the systematic budget (protocol Section 5), in RSS
#: order. The gravity-gradient term is computed from physical inputs; the
#: other nine are entered as conservative absolute bounds in radians.
SYSTEMATIC_COMPONENTS = (
    "gravity_gradient",
    "laser_phase_noise",
    "zeeman_magnetic_gradient",
    "stark_shift",
    "wavefront_aberration",
    "reversal_imperfection",
    "thermal_expansion",
    "vibration",
    "raman_frequency_drift",
    "contrast_calibration",
)


def extract_channels(phi_plus, phi_minus):
    """Odd/even decomposition of one +Omega/-Omega reversal pair.

    Mirrors the canonical formulas in core/statistics.py (D_odd is odd under
    sign reversal of Omega and carries the history signal; D_even is the
    standard-model control channel).
    """
    return {
        "D_odd": float(odd(phi_plus, phi_minus)),
        "D_even": float(even(phi_plus, phi_minus)),
    }


def _as_array(values, name):
    x = np.asarray(values, dtype=float)
    if x.ndim == 0:
        x = x.reshape(1)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must contain only finite values")
    return x


def _has_design_variation(values):
    """True when a design column carries more than one distinct value.

    Both conditions are checked explicitly (protocol identifiability rule):
    more than one unique entry AND a non-zero standard deviation. With a
    constant column the exponential decay exp(-T/tau) collapses into a
    constant factor that is absorbed by the amplitude A, so tau cannot be
    identified from the data.
    """
    x = np.asarray(values, dtype=float)
    return len(np.unique(x)) > 1 and float(np.std(x)) > 0.0


def model_basis(name, omega, t_prep, T=None, tau=None):
    """History basis b(...) of a model such that D_model = A * b.

    omega    : test rotation rates (rad/s), scalar or 1-D array
    t_prep   : preparation durations (s), same shape as omega
    T        : interferometer free evolution times (s); required for M3/M4
    tau      : memory relaxation time (s, > 0); required for M3/M4

    Returns the basis column(s) as a float array. For M0 the basis is
    identically zero (the model has no free parameter; A is undefined).
    Boundary behaviour is part of the protocol: at T = 0 the memory factor
    is exp(0) = 1, and at omega = 0 every basis vanishes (D = 0).
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
    omega = _as_array(omega, "omega")
    if name == "M0":
        return np.zeros_like(omega)
    if name == "M1":
        return omega
    if name == "M2":
        return omega ** 2
    # M3/M4: exponential memory models require T and tau > 0.
    if T is None:
        raise ValueError(f"model {name} requires the interferometer time T")
    if tau is None or not np.isfinite(tau) or tau <= 0:
        raise ValueError(f"model {name} requires a memory time tau > 0")
    T = _as_array(T, "T")
    decay = np.exp(-T / tau)
    if name == "M3":
        return omega * decay
    t_prep = _as_array(t_prep, "t_prep")
    if t_prep.shape != omega.shape:
        raise ValueError("t_prep must have the same shape as omega")
    if T.shape != omega.shape:
        raise ValueError("T must have the same shape as omega")
    return omega * t_prep * decay


def _weighted_fit(basis, D, sigma):
    """Weighted least squares for D = A * basis. Returns (A, chi2, sigma_A)."""
    w = 1.0 / sigma ** 2
    sbb = float(np.sum(basis ** 2 * w))
    if sbb <= 0.0:
        raise ValueError("degenerate design: basis is zero within the weights")
    A = float(np.sum(basis * D * w) / sbb)
    chi2 = float(np.sum(((D - A * basis) / sigma) ** 2))
    return A, chi2, math.sqrt(1.0 / sbb)


def _chi2_at_tau(name, omega, t_prep, T, D, sigma, tau):
    basis = model_basis(name, omega, t_prep, T, tau=tau)
    _, chi2, _ = _weighted_fit(basis, D, sigma)
    return chi2


def _scan_tau(name, omega, t_prep, T, D, sigma):
    """Deterministic two-stage logarithmic scan over tau (no scipy).

    Stage 1: coarse geometric grid spanning tau in [1e-3, 1e4] * max(T).
    Stage 2: fine geometric grid inside the winning coarse bracket. Every
    scan point solves the linear amplitude A in closed form. The scan is a
    pure function of its inputs, so fits are bit-reproducible.
    """
    T_scale = float(np.max(T))
    if T_scale <= 0.0:
        raise ValueError("T must contain at least one positive value for M3/M4")
    coarse = np.geomspace(1e-3 * T_scale, 1e4 * T_scale, 97)
    values = [_chi2_at_tau(name, omega, t_prep, T, D, sigma, t) for t in coarse]
    i_best = int(np.argmin(values))
    lo = coarse[max(i_best - 1, 0)]
    hi = coarse[min(i_best + 1, len(coarse) - 1)]
    fine = np.geomspace(lo, hi, 161)
    fine_values = [_chi2_at_tau(name, omega, t_prep, T, D, sigma, t) for t in fine]
    return float(fine[int(np.argmin(fine_values))])


def fit_model(name, omega, t_prep, T, D, sigma):
    """Fit one model to the history channel and compute AIC/BIC.

    omega   : test rotation rates (rad/s)
    t_prep  : preparation durations (s)
    T       : interferometer free evolution times (s)
    D       : measured odd-channel residuals (rad), already standard-subtracted
    sigma   : total per-point uncertainty sigma_total (rad), strictly > 0

    Returns a dict with the fit quality (chi2, aic, bic), the fitted
    amplitude A and its uncertainty sigma_A (None for M0), the memory time
    tau for M3/M4, and the amplitude significance Z = A / sigma_A. The keys
    "identifiable" and "status" report the design identifiability: exponential
    models M3/M4 fitted on a design with constant T (std(T) == 0, or fewer
    than two unique values) -- and M4 additionally on a constant T_prep --
    cannot separate A from tau. Such fits never raise; they are returned with
    status "UNIDENTIFIABLE_DESIGN", chi2 = aic = bic = inf and A/tau/sigma_A/Z
    set to None, so winner selection simply excludes them.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
    omega = _as_array(omega, "omega")
    t_prep = _as_array(t_prep, "t_prep")
    T = _as_array(T, "T")
    D = _as_array(D, "D")
    sigma = _as_array(sigma, "sigma")
    n = len(D)
    if not (len(omega) == len(t_prep) == len(T) == n):
        raise ValueError("omega, t_prep, T and D must have the same length")
    if np.any(sigma <= 0.0):
        raise ValueError("sigma must be strictly positive at every point")

    k = MODEL_SPECS[name]["k"]
    result = {
        "model": name,
        "formula": MODEL_SPECS[name]["formula"],
        "k": k,
        "n": n,
        "A": None,
        "tau": None,
        "sigma_A": None,
        "Z": None,
        "identifiable": True,
        "status": FIT_STATUS_OK,
    }

    if name in ("M3", "M4") and (
        not _has_design_variation(T)
        or (name == "M4" and not _has_design_variation(t_prep))
    ):
        # Identifiability rule (protocol): tau is identifiable only when the
        # readout time T varies across the campaign; M4 additionally requires
        # variation in T_prep. Constant columns make A and tau degenerate, so
        # the model is flagged UNIDENTIFIABLE_DESIGN instead of being fitted.
        result.update(
            {
                "identifiable": False,
                "status": FIT_STATUS_UNIDENTIFIABLE,
                "chi2": float("inf"),
                "aic": float("inf"),
                "bic": float("inf"),
            }
        )
        return result

    if name == "M0":
        chi2 = float(np.sum((D / sigma) ** 2))
    elif name in ("M1", "M2"):
        basis = model_basis(name, omega, t_prep, T)
        A, chi2, sigma_A = _weighted_fit(basis, D, sigma)
        result.update({"A": A, "sigma_A": sigma_A})
    else:
        tau = _scan_tau(name, omega, t_prep, T, D, sigma)
        basis = model_basis(name, omega, t_prep, T, tau=tau)
        A, chi2, sigma_A = _weighted_fit(basis, D, sigma)
        result.update({"A": A, "tau": tau, "sigma_A": sigma_A})

    if result["A"] is not None:
        result["Z"] = float(result["A"] / sigma_A) if sigma_A > 0.0 else float("nan")
    result["chi2"] = chi2
    result["aic"] = chi2 + 2.0 * k
    result["bic"] = chi2 + k * math.log(n)
    return result
def compute_systematic_budget(
    k_eff,
    T,
    T_zz=0.0,
    delta_z=0.0,
    delta_v_z=0.0,
    sigma_laser_phase=0.0,
    sigma_zeeman_magnetic_gradient=0.0,
    sigma_stark_shift=0.0,
    sigma_wavefront_aberration=0.0,
    sigma_reversal_imperfection=0.0,
    sigma_thermal_expansion=0.0,
    sigma_vibration=0.0,
    sigma_raman_frequency_drift=0.0,
    sigma_contrast_calibration=0.0,
):
    """Full 10-component HDX-001 systematic error budget (all terms in rad).

    The gravity-gradient term is the only physically derived component: a
    gravity acceleration gradient T_zz = dg/dz (units s^-2) acting on cloud position and
    velocity residuals (delta_z, delta_v_z) produces

        delta_phi_gg = k_eff * T_zz * (delta_z + delta_v_z * T) * T^2

    which scales as T^2 like the gravity phase itself. The sign of T_zz only
    flips the phase; the budget stores the uncertainty magnitude, so the
    component enters RSS as |delta_phi_gg|. The remaining nine components
    (protocol Section 5) are conservative absolute bounds. All ten are
    combined by the canonical RSS rule (core.statistics.combine_errors):

        sigma_sys = sqrt(sum_i sigma_i^2)

    Returns a dict with the ten component keys listed in
    SYSTEMATIC_COMPONENTS plus the combined "sigma_sys".
    """
    k_eff = float(k_eff)
    T = float(T)
    if k_eff <= 0.0:
        raise ValueError("k_eff must be positive")
    if T <= 0.0:
        raise ValueError("T must be positive")
    for name, value in (("T_zz", T_zz), ("delta_z", delta_z), ("delta_v_z", delta_v_z)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")

    gravity_gradient = abs(
        k_eff * float(T_zz) * (float(delta_z) + float(delta_v_z) * T) * T ** 2
    )
    components = {
        "gravity_gradient": float(gravity_gradient),
        "laser_phase_noise": float(sigma_laser_phase),
        "zeeman_magnetic_gradient": float(sigma_zeeman_magnetic_gradient),
        "stark_shift": float(sigma_stark_shift),
        "wavefront_aberration": float(sigma_wavefront_aberration),
        "reversal_imperfection": float(sigma_reversal_imperfection),
        "thermal_expansion": float(sigma_thermal_expansion),
        "vibration": float(sigma_vibration),
        "raman_frequency_drift": float(sigma_raman_frequency_drift),
        "contrast_calibration": float(sigma_contrast_calibration),
    }
    for name, value in components.items():
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be a non-negative finite radian bound")

    budget = dict(components)
    budget["sigma_sys"] = float(combine_errors(*components.values()))
    return budget
def run_protocol(
    records,
    systematic_inputs=None,
    source="SIMULATION",
    standard_odd_fn=None,
    D_odd_standard=None,
):
    """End-to-end HDX-001 analysis: fits, model selection and status verdict.

    records: sequence of dicts with keys omega (rad/s), t_prep (s), T (s),
        sigma_stat (rad) and either D_odd (rad, standard-subtracted odd
        channel) or a reversal pair phi_plus / phi_minus (rad) from which
        the odd channel is extracted with the canonical decomposition.
    systematic_inputs: optional kwargs for compute_systematic_budget; when
        omitted the campaign runs with sigma_sys = 0.
    source: provenance label ("SIMULATION" by default; nothing in this
        repository ever sets a physics claim — see README).
    standard_odd_fn: mandatory when any record supplies raw reversal pairs
        (phi_plus / phi_minus) instead of a pre-subtracted D_odd. Callable
        standard_odd_fn(omega, t_prep, T) returning the standard-model odd
        prediction per point (e.g. the Coriolis response
        2*k_eff*Omega*v_perp*T^2 of core/physical_model.py). Without it a raw
        campaign is rejected: fitting the known standard physics as a history
        model would fabricate an M1/M2 "anomaly".
    D_odd_standard: alternative to standard_odd_fn — per-record list/array of
        standard-model odd predictions in rad, subtracted pointwise.

    The comparison of models M0-M4 always runs on the residual
    R_odd = D_odd_meas - D_odd_std (mandatory standard-model subtraction);
    records that already carry D_odd are contractually pre-subtracted.

    Returns a dict with per-model fits (weighted by sigma_total), the AIC/BIC
    winners, per-record canonical statuses from core.status.classify_status,
    the campaign summary status of the most significant record, and the
    always-BLOCKED physics claim. Models flagged UNIDENTIFIABLE_DESIGN
    (exponential M3/M4 on a constant-T / constant-T_prep design) are excluded
    from winner selection.
    """
    if not records:
        raise ValueError("records must not be empty")

    budget = None
    sigma_sys = 0.0
    if systematic_inputs:
        budget = compute_systematic_budget(**systematic_inputs)
        sigma_sys = budget["sigma_sys"]

    omega, t_prep, T, D, sigma_stat = [], [], [], [], []
    needs_standard = False
    has_pre_subtracted = False
    for record in records:
        try:
            omega.append(float(record["omega"]))
            t_prep.append(float(record["t_prep"]))
            T.append(float(record["T"]))
            sigma_stat.append(float(record["sigma_stat"]))
            if "D_odd" in record:
                D.append(float(record["D_odd"]))
                has_pre_subtracted = True
            else:
                channels = extract_channels(record["phi_plus"], record["phi_minus"])
                D.append(channels["D_odd"])
                needs_standard = True
        except KeyError as exc:
            raise ValueError(f"record is missing the key {exc}") from exc

    omega = np.asarray(omega)
    t_prep = np.asarray(t_prep)
    T = np.asarray(T)
    D = np.asarray(D)
    sigma_stat = np.asarray(sigma_stat)
    if np.any(sigma_stat <= 0.0):
        raise ValueError("sigma_stat must be strictly positive at every point")

    # Mandatory standard-model subtraction (protocol rule): raw reversal data
    # is fitted strictly on the residual R_odd = D_odd_meas - D_odd_std.
    # Records carrying an explicit D_odd are contractually pre-subtracted;
    # records carrying raw phi_plus/phi_minus require a standard prediction.
    if needs_standard and has_pre_subtracted:
        raise ValueError(
            "records must be uniformly pre-subtracted (D_odd) or uniformly "
            "raw reversal pairs (phi_plus/phi_minus), not a mixture"
        )
    if needs_standard and standard_odd_fn is None and D_odd_standard is None:
        raise ValueError(
            "raw reversal pairs require the standard-model odd prediction to be "
            "subtracted before model comparison: pass standard_odd_fn(omega, "
            "t_prep, T) or a per-record D_odd_standard"
        )
    if needs_standard:
        if D_odd_standard is not None:
            std_odd = _as_array(D_odd_standard, "D_odd_standard")
            if len(std_odd) != len(D):
                raise ValueError("D_odd_standard must match the record count")
        else:
            std_odd = _as_array(standard_odd_fn(omega, t_prep, T), "standard_odd")
            if std_odd.shape != D.shape:
                raise ValueError("standard_odd_fn must return one value per record")
        D = D - std_odd

    # Canonical RSS combination of the per-point statistical and campaign-wide
    # systematic uncertainties: sigma_total = sqrt(sigma_stat^2 + sigma_sys^2).
    sigma_total = np.asarray([combine_errors(s, sigma_sys) for s in sigma_stat])

    fits = {name: fit_model(name, omega, t_prep, T, D, sigma_total) for name in MODEL_NAMES}
    # Winner selection ignores designs where tau is not identifiable: those
    # fits carry AIC = BIC = inf and must never win (no crash, no overfit).
    selectable = [name for name in MODEL_NAMES if fits[name]["identifiable"]]
    if not selectable:
        raise ValueError("no identifiable model remains for winner selection")
    best_aic = min(selectable, key=lambda m: (fits[m]["aic"], MODEL_NAMES.index(m)))
    best_bic = min(selectable, key=lambda m: (fits[m]["bic"], MODEL_NAMES.index(m)))

    # Canonical status machine integration: every record's odd-channel
    # residual is classified with the full budget; the campaign summary is
    # the status of the most significant record.
    record_statuses = [
        classify_status(float(D[i]), float(sigma_total[i]), sigma_sys)
        for i in range(len(D))
    ]
    i_strongest = int(np.argmax(np.abs(D) / sigma_total))
    summary_status = record_statuses[i_strongest]

    return {
        "source": source,
        "n_records": len(records),
        "models": fits,
        "best_aic": best_aic,
        "best_bic": best_bic,
        "sigma_sys": sigma_sys,
        "systematic_budget": budget,
        "record_statuses": record_statuses,
        "status": summary_status,
        # Repository discipline: a computational run never declares physics,
        # even when the status machine reaches CANDIDATE_ANOMALY.
        "physics_claim": "BLOCKED",
    }
