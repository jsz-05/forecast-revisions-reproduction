# When Forecasts Change Without New Data: An Audit of Time Series Foundation Models

Jayden Bautista and Jeffrey Zhou · California Institute of Technology

[AAAI 2027 Workshop on AI for Time Series Analysis (AI4TS)](https://uconn-dsis.github.io/ai4ts-aaai2027/) · Oral presentation

A transformer sensor sends its last reading at 23:00. We ask Moirai-2 to
forecast the oil temperature at 15:00 the next day. To simulate a maintenance
break, we withhold the next eight readings. At 07:00 we ask again, with eight
blanks at the end of the same history.

In the December 1 example below, the predicted median went from **4.38 to 6.69**
without a single new measurement. The recorded value at 15:00 was **4.15**.

![Two Moirai-2 forecasts on the ETTh1 dataset. The original and revised predictions diverge more on December 1 than on October 24.](docs/paired_examples.png)

The dots mark the predicted medians at 15:00. The shaded bands show 80%
prediction intervals. We ranked 118 days by how much the forecast moved
relative to the original interval width. The left panel shows a typical
change and the right one is near the 90th percentile.

We tested Chronos-2, Chronos-Bolt, Moirai-1.1 and Moirai-2 on 44 time series.
The comparison always holds the target time fixed. Here, 15:00 is step 16
in the first request and step 8 in the second. When the pause itself tells
you nothing new, you can keep the original forecast for that time.

## Reproduce the paper

From the repository root, run the following with Python 3.12.

```bash
python3.12 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r requirements-analysis.txt
.venv-analysis/bin/python reproduce.py
```

Once the dependencies are installed, this runs offline. It checks the release
files, recomputes 408 comparisons from saved scores and regenerates the tables
and plots. The paper cites [commit 8c446b5](https://github.com/jsz-05/forecast-revisions-reproduction/tree/8c446b5c8b8903bece24ff38ecc24b6f51c1b141).

- `output/figures/paired_examples.png` is the plot above.
- `output/tables/` contains the LaTeX tables. `output/placeholders.csv` compares ways to represent missing readings in Moirai-1.1.
- `results/replay_verification.json` records the checks, including the comparison of 4,388 Moirai-2 forecasts across two interfaces.

Run the unit tests with `.venv-analysis/bin/python -m unittest discover -s src`.

## Where to start in the code

| Question | Code |
| --- | --- |
| How do the target times line up? | [Generate the requests](src/run_pauses.py) and [score the shared targets](src/analyze_gaps.py) |
| Does the requested forecast length matter? | [Vary the length and the placement of the blanks](src/pause_controls.py) |
| Can a number marked as missing still affect the forecast? | [Change only the stored values](src/controls.py) and [compare the results](src/placeholder_summary.py) |
| Why did the two Moirai-2 interfaces disagree? | [Inspect the input shapes](minimal_moirai2_reproducer.py) or [check the correction](src/moirai2_repair.py) |
| When do ETF alerts change? | [Compare prices with changes from the last price](src/etf_reference.py) |

[Experiment notes](EXPERIMENTS.md) give the data splits, metrics, seeds and
exploratory checks. To generate fresh predictions, follow the
[model setup and inference instructions](RERUN.md).

## Data

The repository includes scores and selected predictions. The raw datasets
and model weights are downloaded separately.

- [ETT](https://github.com/zhouhaoyi/ETDataset) provides 14 hourly electricity series across ETTh1 and ETTh2. [CC BY-ND 4.0](provenance/ETT_LICENSE.txt)
- [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G) provides 24 pollution series from 12 stations. Chen, S. (2017), UCI. CC BY 4.0.
- The six ETF series use adjusted closing prices from Yahoo Finance. Historical prices can change. The [source manifest](provenance/etf_source_manifest.json) identifies the November 13, 2026 snapshot used in the paper.
