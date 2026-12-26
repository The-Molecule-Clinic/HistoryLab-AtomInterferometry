# HistoryLab

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25600874.svg)](https://doi.org/10.5281/zenodo.25600874)

**Author:** [Valerii Soboliev (ORCID)](https://orcid.org/0009-0005-1186-2137) · [Release v0.2.0](https://github.com/The-Molecule-Clinic/HistoryLab-AtomInterferometry/releases/tag/v0.2.0)

[Русская версия](README.ru.md)

HistoryLab implements **HDX-001**, a computational protocol for cold-atom interferometry. It tests whether an analysis can distinguish a synthetic signal linked to prior rotation from a null control after subtracting the predicted gravity and rotation response.

**Scope:** HDX-001 remains a synthetic computational protocol. Version 0.2.0 adds separate numerical and ingestion checks on published experimental data from UC Berkeley and Imperial College London (AION). It does not establish HDX-001, experimental false-discovery performance, or a discovery of new physics. External datasets are not shipped.

## Related research: GW150914-like ringdown controls

[![Technical report DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25646824.svg)](https://doi.org/10.5281/zenodo.25646824)

The separate [HistoryLab GW Ringdown technical report (v1.0)](https://doi.org/10.5281/zenodo.25646824) studies model validity and detection sensitivity using off-source GWOSC detector noise, synthetic mode injections and numerical-relativity references. In a conditional coherent H1/L1 campaign of 360 paired controls, 3/180 null controls, 74/90 strong synthetic injections and 0/90 numerical-relativity reference injections crossed the prescribed evidence threshold. The reference injections are not a ground-truth overtone class.

**Scientific admission: UNKNOWN / NOT_ADMITTED.** No observed GW150914 ringdown was fitted or astrophysical detection inferred. The Zenodo archive includes the report, recorded decision outputs, checksums and an MIT-licensed decision verifier. The report and derived outputs are CC BY 4.0; the computational GW adapter and raw/model input arrays are not distributed. This is a separate research record, not a new release of the MIT-licensed cold-atom software below.

## Related research: omitted-mode confounding in ringdown spectroscopy

[![Technical note DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25653842.svg)](https://doi.org/10.5281/zenodo.25653842)

The separate [technical note (v1.0)](https://doi.org/10.5281/zenodo.25653842) evaluates known-zero and known-coefficient ringdown controls using selected public GWOSC O1/O4 backgrounds. In one mixed known-zero control, adding competing modes reduced false support for the 221 overtone from 580/960 to 0/960 (O4) and 310/960 to 0/960 (O1); true-positive recovery at standalone SNR 6 was only 37/960 and 19/960, respectively. The median conditional projected SNR was 1.072 in a separate diagnostic. Subsequent held-out physical-mode stress tests exposed residual false support and sensitivity losses.

**Scientific status: UNKNOWN / NOT_ADMITTED.** No on-source event was fitted or interpreted. The CC BY 4.0 Zenodo package provides the report, supplements, figures, derived score/count ledgers and arithmetic verification scripts, not a full independent inference replay. The closed computational adapter and raw third-party data are not distributed. This is a separate technical note, not a software release or a claim of new physics.

## Public data numerical validation

The [reproducible report](reports/public_data_validation_20261224/README.md) records verified data provenance and two scoped tests: 11 published Berkeley contrast observations for generic weighted least squares and information-criterion arithmetic; 11 AION CSVs with 135,686 rows (not independent experiments) for table ingestion and generic mean/error arithmetic. The results agree with independently computed numerical references. Missing domain-specific inputs are not replaced or interpreted as null outcomes.

After installing requirements, download and verify exact public files using:

```sh
python -m analysis.fetch_public_data --dataset both
python -m analysis.public_data_statistics_check
python -m analysis.public_data_archive_check
```

The downloader validates byte counts, MD5 and SHA-256. The 134.5 MB archive stays outside Git.

## Quick Start

Reproduce the HDX-001 synthetic null and signal-injection controls from the `v0.2.0` release. Use Python 3.11 or newer. No Ollama or GPU is needed.

```bash
git clone --branch v0.2.0 --depth 1 https://github.com/The-Molecule-Clinic/HistoryLab-AtomInterferometry.git
cd HistoryLab-AtomInterferometry
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m analysis.published_benchmark
```

**Expected:** `ALL CHECKS PASSED`. Both AIC and BIC select the null model (`M0`) for the simulated null control and a non-null model when a synthetic signal is injected. `physics_claim` remains `BLOCKED`: this is a simulation check, not experimental validation.

## How HDX-001 works

The [full protocol (Russian)](docs/EXPERIMENTAL_PROTOCOL.md) contrasts a standard state-dependent model, `X(t_0) → X(t)`, with an alternative that also depends on rotation history, `X(t_0), Q(t_0) → X(t)`. It defines three stages: prepare at nonzero rotation for `T_prep`, isolate and match the initial state, then release and read out with `±Omega` reversal. The reversal separates even and odd components of the phase.

- **Subtract the standard response first.** Model comparison uses the odd-channel residual `R_odd = D_odd_meas - D_odd_std`. Raw reversal pairs without a standard-response prediction are rejected.
- **Compare five candidate models.** [The model comparison module](core/scaling_models.py) fits `M0`–`M4` and ranks them by AIC and BIC. The exponential models use a deterministic, two-stage logarithmic scan over `tau`. They are excluded when the design cannot identify `tau`: readout time must vary, and `M4` also needs variation in preparation time.
- **Account for systematic uncertainty.** The ten-component budget includes the effect of a gravity gradient coupled to residual position and velocity offsets. Statistical and systematic uncertainties are combined in quadrature.

### Interpretation rules

A threshold crossing flags a candidate for follow-up. It is not a discovery. Independent reproduction, reversal checks, blinded analysis, and control of systematic errors are required before interpreting an apparent anomaly.

| Condition | Status |
|---|---|
| Zero total uncertainty and zero residual | `NULL_CONTROL` |
| Zero total uncertainty and nonzero residual | `INVALID_UNCERTAINTY` |
| Systematic uncertainty exceeds 50% of total uncertainty | `SYSTEMATICS_DOMINATE` |
| \|Z\| < 2 | `NULL_COMPATIBLE` |
| 2 ≤ \|Z\| < 5 | `INTERESTING_BUT_NOT_SIGNIFICANT` |
| \|Z\| ≥ 5 | `CANDIDATE_ANOMALY` |

### What the benchmark checks

The [benchmark](analysis/published_benchmark.py) uses a three-pulse Mach–Zehnder interferometer model for cold rubidium-87. It compares the code's Coriolis phase against the analytical expression used in Peters, Chung & Chu (*Metrologia* 38, 25, 2001) and Barrett et al. (*Comptes Rendus Physique* 15, 875–883, 2014).

It then runs two 24-point synthetic campaigns with fixed seed `20261216`. In the null control, both AIC and BIC should select `M0` and every point should have `|Z| < 2`. With a known signal injected, both criteria should select a non-null model, and the fitted signal should reach `|Z| ≥ 5` by the benchmark check. The command prints its findings without modifying archived results.

### Model limitations

- The V6 model uses leading-order gravity and Coriolis terms. At zero transverse velocity, the modeled odd-channel rotation response vanishes and the reversal check cannot measure it.
- The rotation term in [the reference model](physics/standard_model.py) is phenomenological, with an explicit `area_factor = 1.0`. It is not a first-principles derivation.
- The null control in [the Monte Carlo protocol](hdx001.py) sets `HISTORY_COEFFICIENT = 0.0`. Its residual under the null is simulated noise.

## Repository guide

- [`analysis/`](analysis/): literature-parameter benchmark and the HDX-PHYSICAL-001 computational null control.
- [`core/`](core/): physics, statistics, status classification, and model comparison. [`core/status.py`](core/status.py) is the canonical source for classification.
- [`config/`](config/): active V6 JSON configuration and a legacy YAML design record.
- [`dashboard/`](dashboard/): optional Streamlit interface. [`llm/`](llm/) contains the optional local Ollama integration, separate from the benchmark.
- [`tests/`](tests/): null controls, signal injection, model regression, status rules, and artifact reproducibility.
- [`results/`](results/) and [`reports/`](reports/): archived outputs. [`archive/`](archive/) contains legacy prototypes excluded from the active pipeline and test suite.

## Additional commands

From the repository root, after installing the requirements in Quick Start:

```bash
.venv/bin/python hdx001.py
.venv/bin/python -m analysis.physical_run
.venv/bin/python -m core.analyze
.venv/bin/streamlit run dashboard/app.py
```

The first three commands regenerate their corresponding outputs explicitly. The Quick Start benchmark does not. To check a change to the Python code:

```bash
.venv/bin/ruff check .
.venv/bin/python -m pytest
```

## Citation and license

Use **Cite this repository** or [`CITATION.cff`](CITATION.cff) to cite the software. Archived versions: [v0.2.0](https://doi.org/10.5281/zenodo.25600874), [v0.1.0](https://doi.org/10.5281/zenodo.25267750); [concept DOI for all versions](https://doi.org/10.5281/zenodo.25267749).

Released under the [MIT License](LICENSE).
