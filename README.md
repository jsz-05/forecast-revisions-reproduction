# Forecast Revisions Without New Observations

This code tests whether a forecasting model changes its prediction for a fixed future time when missing entries are appended to the same observed history. It includes the experiment code, pinned model revisions, reported numerical results, and case-level scores for offline replay.

## Replay the results

Use Python 3.12. No model weights, source datasets, or TeX installation are needed for this command.

```bash
python3.12 -m venv .venv-analysis
.venv-analysis/bin/pip install -r requirements-analysis.txt
.venv-analysis/bin/python reproduce.py
```

The replay checks release hashes, recomputes 408 comparisons from case-level scores, and checks the results against the reported values. This covers the primary and control comparisons, bootstrap sensitivities, Moirai-2 interfaces, revision distributions, air-quality results, and context/horizon checks. It also checks Gaussian expected losses from synthetic forecasts, verifies the saved corrected and GluonTS forecasts agree on all 4,388 cases, and regenerates the tables and figures.

Recomputed summaries and the verification report appear in `results/`. Tables and plots appear in `output/`. The supplied numerical reference is in `cached/reported/`. The case cache contains loss, drift, coverage, and alert measurements with date labels, not observation histories or vendor price data. Cached replay verifies aggregation and uncertainty calculations. It does not rerun models or reconstruct measurements from the original sources. Other saved diagnostic results remain archived measurements; their inference scripts are included.

## Read the additional pause checks

Run `python src/pause_summary.py` in the analysis environment for just the new
table. It compares eight and sixteen requested outputs on the same paused
input, moves the missing entries to the front as a control, and measures how
often revisions help or hurt. See `results/pause_summary.csv` for the numbers
and `EXPERIMENTS.md` for the definitions. Run `python src/test_pause.py` for
two small examples that check timestamp alignment and the loss calculation.

## Run the models

The experiments used CPU inference on macOS with Python 3.12. Separate environments are needed for Chronos, Moirai-1.1, and Moirai-2. The lock files record the versions used. See `RERUN.md` for downloads and the complete command. No model training is required.

The Moirai-2 input-orientation example can be run without benchmark data or weights in the Moirai-2 environment:

```bash
python minimal_moirai2_reproducer.py
```

The original array imputer produces eight zeros. The corrected orientation produces the same causal means as GluonTS. With downloaded weights, add `--model-root models` to compare forecasts too. The full experiment checks the correction on all 4,388 original evaluation cases.

## Data and experiment scope

The original evaluation uses six ETFs and fourteen ETT channels. The exploratory extension adds 24 Beijing air-quality series, with 1,667 complete windows from 237 dates. `EXPERIMENTS.md` defines the splits, metrics, comparisons, and seeds. All favorable and unfavorable comparisons are retained, including the short-context scoring-floor sensitivity.

The code downloads the public ETT and Beijing archives and checks their hashes. Financial data are downloaded separately from Yahoo Finance. Historical adjusted prices can change, so a fresh download is a new-data rerun and may not reproduce the archived financial numbers. Exact input-level financial reproduction requires the November 13, 2026 archive identified in `provenance/etf_source_manifest.json`, which is not redistributed here. The bundled case scores reproduce the reported financial summaries without that archive.

## Provenance

ETT comes from the dataset authors (ETDataset), under CC BY-ND 4.0. Its license is in `provenance/ETT_LICENSE.txt`. Beijing Multi-Site Air Quality is Chen, S. (2017), UCI DOI 10.24432/C5RK5G, under CC BY 4.0. Source hashes and exclusions are recorded in `provenance/air_quality_manifest.json`. Model identifiers, revisions, and file hashes are in the two asset manifests. Third-party data and models retain their source terms.
