# HDX-001 — Experimental Protocol: History Dependence of Cold-Atom Dynamics under Rotation

**Experiment:** HDX-001 (History Dependence Experiment)
**System:** ultracold rubidium-87 (`^87Rb`), light-pulse atom interferometer
**Status:** computational / simulation protocol. `physics claim: BLOCKED`.
No run of this repository establishes new physics; the canonical status machine
(`core/status.py`) is the single source of truth for any verdict.

---

## 1. Problem statement

### 1.1 Null hypothesis H_M (Markovian evolution)

The standard hypothesis is that the future measurement outcome `X(t)` of the
interferometer is a deterministic-functional plus noise map of the *complete
current physical state* at the start of the measurement cycle, `t_0`:

```
H_M:   X(t) = F[ X(t_0) ] + noise,        t > t_0
```

i.e. the evolution is Markovian: all information about the history of the
atomic ensemble (in particular, any prior rotation phase with `Omega != 0`)
is fully encoded in `X(t_0)` (positions `r`, velocities `v`, internal state,
temperature). Under `H_M`, after exact subtraction of the standard model
(gravity + rotational/Sagnac contributions), the residual odd-channel phase is
zero up to statistical and systematic noise:

```
D_odd(Omega, T_prep) = 0   (up to noise)
```

### 1.2 Alternative hypothesis H_H (history-dependent evolution)

The alternative under test allows the dynamics to depend on an additional
history functional `Q(t_0)` accumulated during the preparation phase with
non-zero rotation `Omega != 0` over time `T_prep`:

```
H_H:   X(t) = F[ X(t_0), Q(t_0) ] + noise,     Q(t_0) = f_hist{ Omega(t') : t' < t_0 }
```

Under `H_H`, a reproducible residual survives the subtraction of the standard
model. Because the standard model is even under the sign reversal of the test
rotation in the relevant channels, the discriminating observable is the
*odd* channel of the `+Omega / -Omega` reversal pair (Section 3).

The experiment is a *null-control protocol*: the shipped analysis pipeline runs
with the artificial history coefficient switched off (`HISTORY_COEFFICIENT =
0.0` in `hdx001.py`), so under `H_M` the residual is pure Monte-Carlo noise by
construction. Any non-zero measured amplitude is only ever reported as
`CANDIDATE_ANOMALY` (`|Z| >= 5`) and requires independent replication,
reversal tests, blind analysis and systematic control before any physical
interpretation.

---

## 2. Three-stage experimental scheme

### Stage 1 — Preparation with non-zero rotation

The `^87Rb` ensemble (laser-cooled, optical dipole trap / spinning lattice) is
prepared and held with a controlled laboratory-frame rotation `Omega != 0` for
a duration `T_prep`. The history functional accumulated in this stage is
parametrised phenomenologically as

```
Q(t_0) ~ Omega * T_prep        (linear response ansatz; M1/M4 in Section 4)
```

with possible relaxation during/after preparation, parametrised by a memory
time `tau > 0` (models M3/M4). `T_prep` is scanned over a grid so that any
`T_prep`-proportional component of the residual can be separated from purely
rotational ones.

### Stage 2 — Isolation and alignment before the measurement cycle

Before each interferometric read-out, all classical kinematic and internal
parameters are aligned and their residuals bounded, because they feed directly
into the systematic budget (Section 5):

- position residuals `Delta z` about the interferometer axis (gravity-gradient
  coupling);
- velocity residuals `Delta v_z` along the same axis;
- transverse velocity / beam overlap `v_perp` (Sagnac/Coriolis channel of the
  standard model);
- polarization and internal-state purity `p` (light-shift control);
- interaction energy `E_int` (mean-field / collisional phase);
- atomic temperature `T_atom` (cloud expansion during the free evolution);
- magnetic field magnitude and gradient (Zeeman / Stark budgets).

The state at `t_0` is then as close to a reproducible reference condition as
the apparatus allows; *all* parameter drifts are budgeted, not assumed away.

### Stage 3 — Release and interferometric read-out with sign reversal

The cloud is released into a Mach–Zehnder light-pulse interferometer
(`pi/2 - pi - pi/2` three-photon Raman sequence) with effective wave vector
`k_eff = 4*pi/lambda` (`lambda = 780.241 nm` for `^87Rb D2 F=2 -> F'=1`,
`k_eff ~= 1.61e7 m^-1`) and free evolution time `T`. The read-out phase is
recorded for both reversal arms, `+Omega` and `-Omega`, over a campaign grid
`(Omega, T_prep, T)`.

Standard-model reference (leading order, mirrored in the repository):

```
phi_g      = -k_eff * g * T^2                              (gravity / acceleration)
phi_cor    = +2 k_eff * (Omega_earth + omega) * v_perp * T^2   (Coriolis/Sagnac)
phi_std    = phi_g + phi_cor
residual   = phi_measured - phi_std                        (history channel input)
```

---

## 3. Odd/even channel extraction

For each reversal pair `(phi_plus, phi_minus)` measured at identical aligned
conditions, the canonical decomposition (identical to `core/statistics.py`) is

```
D_odd  = ( phi_plus - phi_minus ) / 2        # odd under Omega -> -Omega
D_even = ( phi_plus + phi_minus ) / 2        # even under Omega -> -Omega
```

`D_even` is the *control* channel: it must be consistent with the standard
model and its scatter calibrates the systematic floor. `D_odd` carries the
would-be history signal; a genuine history-dependent effect must appear in

### 3.1 Mandatory standard-model subtraction (protocol rule)

The comparison of models M0–M4 **always** runs on the residual after exact
subtraction of the standard model, never on the raw measured odd channel:

```
R_odd = D_odd_meas - D_odd_std               # fitted quantity for M0-M4
D_odd_std = 2 * k_eff * Omega_test * v_perp * T^2     (Coriolis/Sagnac odd part)
```

`run_protocol` enforces this contractually: a campaign supplied as raw
reversal pairs (`phi_plus` / `phi_minus`) must provide the standard-model odd
prediction — either via `standard_odd_fn(omega, t_prep, T)` (e.g. built from
`core/physical_model.py`, whose `standard_odd` mirrors the formula above) or
via a per-record `D_odd_standard` array. Raw pairs without a standard
prediction are rejected with `ValueError`: fitting the *known* standard
physics as a history model would fabricate a spurious M1/M2 "anomaly"
(regression test `test_standard_physics_alone_selects_m0`). Records that
already carry an explicitly standard-subtracted `D_odd` are analysed as-is;
mixing pre-subtracted and raw records within one campaign is rejected.
---

## 4. Competing phenomenological models M0–M4

All models predict the odd-channel response `D = D(Omega, T_prep, T)`; the
information criteria are computed on the *same* data with the *same* total
per-point uncertainty `sigma_total = sqrt(sigma_stat^2 + sigma_sys^2)`.
Gaussian-likelihood constants cancel in all criteria, so

```
AIC = chi2 + 2 k                BIC = chi2 + k ln(n)
```

with `chi2` the weighted residual sum of squares in units of `sigma_total`,
`k` the number of free parameters, `n` the number of records. Model with the
lower criterion wins; `|Delta| < 2` is "indistinguishable" and the simpler
model is preferred.

| Model | Form of `D` | `k` | Meaning |
|---|---|---|---|
| `M0` | `D = 0` | 0 | null hypothesis H_M: no history dependence |
| `M1` | `D = A * Omega` | 1 | instantaneous linear rotational history response |
| `M2` | `D = A * Omega^2` | 1 | quadratic (non-linear) rotational response |
| `M3` | `D = A * Omega * exp(-t / tau)` | 2 (`A, tau > 0`) | linear response with memory relaxation time `tau` (`t` = free evolution time `T`) |
| `M4` | `D = A * Omega * T_prep * exp(-t / tau)` | 2 (`A, tau > 0`) | `T_prep`-proportional response with relaxation |

Boundary behaviour is part of the protocol definition: at `t = 0` the memory
factor is `exp(0) = 1`, and at `Omega = 0` every model M1–M4 gives `D = 0`
identically (the history channel is blind without rotation).

Fitting conventions (implementation: `core/scaling_models.py`):

- linear models (M0–M2) are fitted in closed form by weighted least squares;
- exponential models (M3/M4) use a deterministic two-stage logarithmic scan
  over `tau` (no external optimiser; scipy is archive-only), each scan point
  solved linearly for `A`;
- **identifiability of `tau` requires a multi-point readout-time grid**: the
  campaign must contain more than one unique readout time `T` with non-zero
  `std(T)` (and, for M4 additionally, variation in `T_prep`). On a
  constant-`T` design the decay `exp(-T/tau)` collapses into a constant
  factor absorbed by `A`, so `A` and `tau` are mathematically indistinguishable.
  Such a fit never crashes: the model is reported with `identifiable = False`,
  `status = "UNIDENTIFIABLE_DESIGN"`, `AIC = BIC = inf`, and is excluded from
  winner selection (regression test
  `test_constant_readout_time_does_not_crash_m3`);
- amplitude significance `Z = A / sigma_A` is reported per model; only
  `|Z| >= 5` may ever produce `CANDIDATE_ANOMALY`, and only after the status
  machine has passed the systematic-dominance gate.

---

## 5. Systematic error budget (10 components)

All ten components are expressed as absolute phase uncertainties in radians
(except the gravity-gradient term, which is computed from physical parameters)
and combined by the canonical RSS rule (`combine_errors` in
`core/statistics.py`):

```
sigma_sys     = sqrt( sum_i sigma_i^2 )
sigma_total   = sqrt( sigma_stat^2 + sigma_sys^2 )
Z             = residual / sigma_total
```

If `sigma_sys > 0.5 * sigma_total`, the canonical status machine returns
`SYSTEMATICS_DOMINATE` and the residual is not interpreted at all.

| # | Effect | Symbol / input | Form of contribution to the odd channel |
|---|---|---|---|
| 1 | Gravity-gradient coupling with residual positions/velocities | `T_zz`, `Delta z`, `Delta v_z` | `delta_phi_gg = k_eff * T_zz * (Delta z + Delta v_z * T) * T^2` |
| 2 | Laser phase noise (Raman beam jitter, arm-correlated) | `sigma_laser_phase` | absolute rad floor |
| 3 | Quadratic Zeeman / magnetic gradients | `sigma_zeeman_magnetic_gradient` | second-order Zeeman shift of the interferometer phase |
| 4 | Stark / AC-Stark (light) shifts of the pulses | `sigma_stark_shift` | pulse-area / light-shift phase error |
| 5 | Wavefront aberrations (Gouy phase, beam curvature mismatch) | `sigma_wavefront_aberration` | geometry-dependent phase across the cloud |
| 6 | Imperfect `+/-Omega` reversal (`eps_rev`) | `sigma_reversal_imperfection` | even-channel leakage into the odd channel after sign flip |
| 7 | Thermal expansion of the cloud during free evolution | `sigma_thermal_expansion` | drift of the `k_eff`-coupling geometry with `T_atom` |
| 8 | Platform vibration noise | `sigma_vibration` | correlated inertial phase noise |
| 9 | Raman beam frequency drift (AOM detuning drift) | `sigma_raman_frequency_drift` | detuning-dependent phase error |
| 10 | Fringe-contrast calibration error | `sigma_contrast_calibration` | bias in the amplitude estimator |

The gravity-gradient term (component 1) is the only one derived from explicit
kinematic residuals: the gravity acceleration gradient
`T_zz = ∂g/∂z` (units s⁻²) acting on a cloud whose centre-of-mass and velocity are offset by `Delta z` and
`Delta v_z` produces the differential acceleration phase above; it scales as
`T^2` like the gravity term itself and therefore cannot be removed by the
standard-model subtraction. Components 2–10 are entered as conservative
absolute bounds measured or estimated for the apparatus.

---

## 6. Decision rule (canonical, from `core/status.py`)

| Condition | Status |
|---|---|
| `sigma_total == 0` and residual == 0 | `NULL_CONTROL` |
| `sigma_total == 0`, residual != 0 | `INVALID_UNCERTAINTY` |
| non-finite `Z` | `INVALID_UNCERTAINTY` |
| `sigma_sys > 50% of sigma_total` | `SYSTEMATICS_DOMINATE` |
| `\|Z\| < 2` | `NULL_COMPATIBLE` |
| `2 <= \|Z\| < 5` | `INTERESTING_BUT_NOT_SIGNIFICANT` |
| `\|Z\| >= 5` | `CANDIDATE_ANOMALY` |

A run of this repository never declares new physics. The current datasets are
simulations; every artifact carries `physics_claim: BLOCKED` until real
experimental data, independent replication and full systematic control are
available.

---

## 7. Контрольная валидация на параметрах литературы (⁸⁷Rb)

A reproducible end-to-end control runs the full analysis chain on the published
cold-atom interferometry parameters of a classical three-pulse
(`pi/2 - pi - pi/2`) Mach–Zehnder interferometer on `^87Rb` (`D2` line):

```
lambda  = 780.24 nm        k_eff = 4*pi/lambda ~= 1.6106e7 m^-1
Omega   ~ Omega_earth = 7.292e-5 rad/s   (controlled +/- Omega reversal)
v_perp  = 1.0e-2 m/s       T in [0.05, 0.20] s,  T_prep in {2, 5, 10, 20} s
```

Reference formulas for the standard Coriolis response of the odd reversal
channel: Peters, Chung & Chu, *Metrologia* **38**, 25 (2001); Barrett et al.,
*Comptes Rendus Physique* **15**, 875–883 (2014), arXiv:1412.0711:

```
Delta_phi_cor = 2 * k_eff * (Omega x v_perp) * T^2
```

Reproduce with:

```bash
.venv/bin/python -m analysis.published_benchmark
```

The benchmark (`analysis/published_benchmark.py`, deterministic seed
`20261216`, 24-point campaign, full 10-component systematic budget) verifies:

1. the canonical Coriolis phase of `core/physical_model.py` matches the
   published analytic formula to within float64 machine precision (max
   relative error ~2.3e-16 < 1e-12; the check runs on the pure-rotation
   channel because the even gravity phase cancels in the reversal by
   construction);
2. **no false positive**: after the mandatory standard-model subtraction the
   null model `M0` wins by AIC and BIC with per-record `|Z| < 2`;
3. a weak injected linear history signal (`A*Omega`, `A = 25`) on the same
   realistic background is confidently recognised: `best_aic / best_bic != M0`
   with amplitude significance `|Z| >= 5`.

The control never writes or modifies anything under `results/` (CLI output
only) and every run carries `physics_claim: BLOCKED`: the data are a
reproduction of simulation control parameters, not raw stand data. Regression
coverage: `tests/test_published_benchmark.py`.
