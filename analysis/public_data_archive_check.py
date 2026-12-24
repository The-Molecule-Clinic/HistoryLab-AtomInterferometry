"""Read-only format/provenance smoke check; no imported archive code."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
from pathlib import Path
from zipfile import ZipFile

from core.statistics import mean_error

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/external_zenodo_19592552/data_analysis.zip"
SHA256 = "16d694bd3fa7ac9f40cb80a302232fdf49b33eff3b6297dcbc119c4d669f22b6"


def main() -> None:
    with ARCHIVE.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == SHA256
    assert ARCHIVE.stat().st_size == 134533837
    counts = []
    with ZipFile(ARCHIVE) as archive:
        members = archive.infolist()
        processed = [
            i for i in members
            if "/intermediate_data/" in i.filename
            and i.filename.endswith((".csv", ".npy", ".npz"))
        ]
        precomputed = [
            i for i in members
            if "/precomputed_true_signals/" in i.filename
            and i.filename.endswith(".npz")
        ]
        # Only read observed CSV table structure, not experimental code,
        # precomputed signal solutions or Monte Carlo files.
        for member in processed:
            if not ("/excitation_fraction_" in member.filename
                    and member.filename.endswith(".csv")):
                continue
            with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig",
                                  newline="") as stream:
                reader = csv.reader(line for line in stream
                                    if not line.startswith("#"))
                header = next(reader)
                column = header.index("excitation_fraction_forward")
                values = []
                missing = 0
                row_count = 0
                ragged = 0
                for row in reader:
                    if row:
                        row_count += 1
                        if len(row) != len(header):
                            ragged += 1
                            continue
                        try:
                            value = float(row[column])
                        except ValueError:
                            missing += 1
                            continue
                        if not math.isfinite(value):
                            missing += 1
                            continue
                        values.append(value)
            assert row_count > 0 and ragged == 0
            assert len(values) >= 2 and len(values) + missing == row_count
            # A numerical implementation check, not a scientific standard error:
            # these observations may be correlated and contain injected signals.
            m, se = mean_error(values)
            ref_m = statistics.mean(values)
            ref_se = statistics.stdev(values) / math.sqrt(len(values))
            assert math.isclose(m, ref_m, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(se, ref_se, rel_tol=1e-12, abs_tol=1e-12)
            counts.append({"file": Path(member.filename).name,
                           "rows": row_count, "columns": len(header),
                           "ragged_rows": ragged,
                           "finite_observations": len(values),
                           "excluded_nonfinite_or_missing": missing,
                           "mean_error_matches_reference": True})
        print(json.dumps({
            "dataset_doi": "10.5281/zenodo.19592552",
            "sha256": SHA256,
            "archive_entries": len(members),
            "processed_files": len(processed),
            "precomputed_npz": len(precomputed),
            "csv_format_checks": counts,
            "rows_total_not_independent": sum(c["rows"] for c in counts),
            "experimental_status": "NOT_EVALUATED_INSUFFICIENT_HDX_INPUTS",
            "limitations": [
                "Structure, identity and arithmetic checks only; no source code executed.",
                "Mean/SE arithmetic is not a valid uncertainty model for correlated data.",
                "Processing and injected signal labels are not independent HDX truth.",
                "Repeated run IDs mean row counts are not independent experiments."
            ]
        }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
