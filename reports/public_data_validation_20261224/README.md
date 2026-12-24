# HistoryLab — public laboratory data: numerical and ingestion checks

Date: 2026-12-24. Scope: offline statistical software validation only, not validation of HDX-001 or a physical experiment model. No calibration, phase reconstruction, instrument optimization or detection performance claim.

## Data sources

- C. D. Panda et al., UC Berkeley, [Zenodo v1](https://doi.org/10.5281/zenodo.7187202). The five original CSV files are retained unchanged in `data/external_zenodo_7187202`; `SOURCE.json` records their checksums. The reported numerical check uses the 11 published contrast measurements in Fig3a.csv, excludes the authors' fitted curve, and compares the generic weighted least squares routine and information-criterion arithmetic to an independently calculated Decimal reference. The bases are arbitrary numerical controls, not physical models. A [newer version](https://doi.org/10.5281/zenodo.15227841) exists; v1 is pinned for this reproduction and is not an independent replication of v2.
- C. Baynham / AION collaboration, Imperial College London, [Zenodo](https://doi.org/10.5281/zenodo.19592552). The unchanged 134,533,837-byte archive matched the published MD5 f2898d155564d1ec9e11cdea17e76de6; SHA-256 16d694bd3fa7ac9f40cb80a302232fdf49b33eff3b6297dcbc119c4d669f22b6. Eleven processed measurement CSVs (135,686 table rows, not independent observations) passed strict table-shape and arithmetic comparison against Python standard-library statistics. Author code was not executed. No physical fitting, re-extraction of phase/frequency or anomaly scoring was attempted.

## Reproduction

The data are downloaded separately and excluded from Git. The fetcher checks pinned byte count, published MD5, and SHA-256 before keeping a file. No ZIP is extracted. To reproduce:
```sh
.venv/bin/python -B -m analysis.fetch_public_data --dataset both
.venv/bin/python -B -m analysis.public_data_statistics_check
.venv/bin/python -B -m analysis.public_data_archive_check
```

See accompanying Berkeley and AION JSON reports. Five status-machine unit controls use explicitly synthetic inputs. The real observations cannot be classified by HDX-001's status contract without the required matched experimental design and uncertainty budget. No false-discovery claim can be made; the two public datasets do not establish the controlled rotation-history hypothesis. Published data, fits, simulation and repeated/injected-signal run groups are distinct. Do not silently set missing uncertainty to zero or label the recordings as a confirmed null control. A future scientific validation requires a domain-reviewed independent labeled control protocol and a complete uncertainty model; this report only demonstrates data ingestion and generic arithmetic reproducibility.
