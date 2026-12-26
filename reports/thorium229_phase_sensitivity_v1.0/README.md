# Phase-dependent sampling sensitivity in the Th-229 nuclear-clock frequency scan
Valerii Soboliev | ORCID 0009-0005-1186-2137 | HistoryLab | 27 December 2026
Published technical report and full verification package: [Zenodo DOI 10.5281/zenodo.25669680](https://doi.org/10.5281/zenodo.25669680). Independent technical report; not peer reviewed. No physical-detection claim and no revision of the complete dark-matter exclusion curve.

## Reproduce
Download the four CSV files listed in SOURCE_SHA256SUMS from Sebastian Lahs, Zenodo v2: https://doi.org/10.5281/zenodo.23341251 (CC BY 4.0). Do not use v1. The current artifact does not redistribute those source CSVs. Verify SHA-256 against the manifest.

In an isolated Python environment install numpy, scipy and Astropy 7.2.0. Commands:
```
python verify_geometry.py --data-dir /path/to/zenodo-csvs --output GEOMETRY_RESULTS.json
python verify_astropy72.py --data-dir /path/to/zenodo-csvs --output ASTROPY72_RESULTS.json
```
The fast replay uses the full published frequency grid, exact archived cadence and fixed Monte Carlo seed 2026122703. The 95% intervals reported for simulations are conditional on shared inner addback samples and fixed noise scale, not uncertainty from an independent experiment. Astropy 8.0.3 is not numerically equivalent to 7.2.0 for this archived fast spectrum. The exact independent geometry check requires NumPy; the fast verification additionally requires SciPy and Astropy.

## License boundaries
- Original report (available on Zenodo), README, derived aggregate JSON and manifests: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
- Only the two standalone verification programs: MIT (LICENSE-MIT.txt). Their use of Astropy and SciPy is subject to those projects' independent licenses; no third-party library distributions bundled.
- Source CSVs remain governed by the original Zenodo CC BY 4.0; cited, not redistributed.
- Private HistoryLab computational core, domain adapters, proprietary tools, and raw instrument records are not in this artifact.

## References
Toscani De Col et al., A thorium-229 optical nuclear clock with feedback loop. Nature (2026), https://doi.org/10.1038/s41586-026-11084-4.
Lahs, S. (2026), dataset v2, https://doi.org/10.5281/zenodo.23341251.
VanderPlas (2018), Understanding the Lomb-Scargle Periodogram, https://doi.org/10.3847/1538-4365/aab766.
Press & Rybicki (1989), Fast algorithm for spectral analysis of unevenly sampled data, https://doi.org/10.1086/167197.
