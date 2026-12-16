"""HistoryLab core: statistics, physics and analysis pipeline.

`core/statistics.py` is the single canonical statistics module for the
numpy-based pipelines (odd/even decomposition, error combination,
z-score). Stdlib-only entry points (historylab.py, hdx001.py,
physics/standard_model.py) intentionally mirror the same formulas
without requiring numpy.
"""