# When Forecasts Change Without New Data: An Audit of Time Series Foundation Models

**Jayden Bautista and Jeffrey Zhou**

California Institute of Technology

Oral presentation at the [AAAI 2027 Workshop on Artificial Intelligence for Time Series Analysis (AI4TS)](https://uconn-dsis.github.io/ai4ts-aaai2027/)

Suppose a sensor sends its last reading at 23:00, then pauses for scheduled maintenance. At 07:00 someone asks again for the forecast for 15:00. There are still 16 hours between the last measurement and the target. Does the forecast change if the model sees eight missing hours?

| Request | History | Outputs requested | Prediction for 15:00 |
| --- | --- | ---: | ---: |
| Original | 256 readings | 16 | Step 16 |
| After the pause | Same readings and 8 blanks at the end | 8 | Step 8 |
| Longer request | Same readings and 8 blanks at the end | 16 | Step 8 |

The last two requests gave exactly the same predictions for every shared hour across four releases and 4,388 cases. Both differed from the original forecast. We also moved the blanks to the front, examined how missing values enter the models, and compared changes in predictions with changes in accuracy.

## Reproduce the results

Use Python 3.12. The offline replay needs no model weights, raw observations or TeX installation.

```bash
python3.12 -m venv .venv-analysis
.venv-analysis/bin/pip install -r requirements-analysis.txt
.venv-analysis/bin/python reproduce.py
```

The script verifies the release files, recomputes 408 comparisons and checks the additional pause controls against their saved summaries. It also evaluates the Gaussian experiment and verifies that the corrected Moirai-2 array forecasts agree with GluonTS. Find the generated figures and tables in `output/` and the checks in `results/replay_verification.json`.

To run just the additional analysis or its small tests, use the same environment.

```bash
.venv-analysis/bin/python src/pause_summary.py
.venv-analysis/bin/python src/test_pause.py
```

[The experiment notes](EXPERIMENTS.md) define the metrics, data splits, controls and seeds. [The pause check](src/pause_controls.py) sets up the inputs. [The summary](src/pause_summary.py) compares the smaller and larger revisions within each series and writes `results/pause_summary.csv`.

### Moirai-1.1 and missing readings

In the exploratory comparison, we store the last reading in all eight missing
slots and keep their flags set to missing. This reduced drift and mean loss
relative to the default zero in the three datasets. Keeping the original
forecast still gave lower average loss. The [placeholder analysis](src/placeholder_summary.py)
computes the paired loss reductions, intervals and drift summaries from the
saved case scores. Run `python src/placeholder_summary.py` in the analysis
environment or see `output/placeholders.csv` after the offline replay.

### ETF alerts and the choice of price reference

Run `python src/etf_reference.py` to replay the exploratory check in the
appendix. Each of the 2,736 cases uses the same target, 16 trading sessions
after the last price. We express a $100 position as either its value or
the difference from $100. We add $100 back to the second set of forecasts
before comparing the three target quantiles and applying the alert rule.

With eight trailing blanks, the two representations disagree on 2,342
alerts at $95 and 27 at $99. The median shift is $11.22, calculated by
averaging absolute changes across the three quantiles within each case
and taking the median across cases. The original 1,551 flips at $95
compare request times with the price representation fixed. The script
writes both comparisons to `results/etf_reference.json`. The cache
contains model predictions only.

## Rerun the models

[Inference instructions](RERUN.md) cover data downloads, model revisions and the separate Python environments for Chronos, Moirai-1.1 and Moirai-2. The experiments use CPU inference without training. Offline replay checks calculations from saved scores. It does not run the models again.

To reproduce the Moirai-2 input problem without downloading weights, run `python minimal_moirai2_reproducer.py` in the Moirai-2 environment. With eight missing values after the numbers 0 through 255, one interface inserts zeros. Changing the array orientation gives the same running means as GluonTS. Add `--model-root models` to compare forecasts with downloaded weights.

## Data and provenance

The main evaluation covers six exchange-traded funds and fourteen electricity channels. The air-quality extension adds 24 series and 1,667 complete windows from 237 dates. The [ETT dataset](https://github.com/zhouhaoyi/ETDataset) is under [CC BY-ND 4.0](provenance/ETT_LICENSE.txt). The [Beijing Multi-Site Air Quality dataset](https://doi.org/10.24432/C5RK5G) is by Chen, S. (2017), UCI, under CC BY 4.0.

The repository includes scores and model diagnostics. It excludes raw financial prices, source datasets and model weights. Yahoo Finance can revise historical adjusted prices. The saved scores reproduce the reported financial comparisons. An exact rerun from the input level requires the November 13, 2026 panel identified in the [source manifest](provenance/etf_source_manifest.json). A fresh download may differ.
