# Experiment specification

The primary pause experiment was fixed before held-out inference. The encoding intervention, Moirai-2 replication, air-quality domain, and alternative context/horizon settings are subsequent diagnostic or exploratory checks.

The primary comparison retains all 256 observed values and predicts the target sixteen slots after the last observation. The second request appends eight unobserved slots and asks for eight forecasts. Quantiles are 0.1, 0.5, and 0.9. Other pause lengths are 1, 4, and 15. Each comparison uses the same absolute target. Secondary suffix scores average all common target timestamps. Chronos receives NaNs. Moirai-1.1 uses numerical zeros with false observation indicators. Moirai-2 uses its GluonTS transformation unless an interface comparison is explicitly labeled.

Financial contexts are origin-relative adjusted wealth, ending at 100. The funds are SPY, IWM, QQQ, EFA, EEM, and XLF. Development uses SPY and IWM in 2014–2016. Evaluation uses all six funds in 2017–2025 at the last session each week, with the full 64-session future buffer remaining within the partition. ETT uses all seven channels from each dataset, contexts in original units, daily origins, and nominal training/development/test boundaries 8640/11520/14400. A 64-hour future buffer stays within the partition. Financial origin labels identify the last observation; ETT labels identify the first forecast hour. There are 4,388 original test cases.

Mean pinball loss averages the three quantiles and divides by the observed context's mean absolute first difference, floored at 1e-8. Revision D divides the mean absolute change in the three endpoint quantiles by the original 80% interval width. Primary means average series within a date before averaging dates. Uncertainty uses 2,000 synchronized circular date-block bootstrap draws, seed 20261118, with eight-week financial blocks and seven-day ETT blocks. Sensitivity uses 4/16 weeks and 3/14 days. Case-distribution summaries pool cases. Invalid widths are excluded from width-normalized distributions, with counts retained; loss includes those cases.

Forward-fill, original-median-fill, fresh-data, and conventional forecasts are retained. Fresh data is the only arm given actual observations from the pause. The conventional rule uses empirical increments for ETFs and seasonal residuals with period 24 for ETT. Alert thresholds are wealth 95 for ETFs and each ETT channel's training 95th percentile. Moirai-1.1 also tests mean and last-value placeholders under false masks, and zeros after normalization. The latter is an exploratory mechanism probe.

The Gaussian control uses 512 independent standard-normal-increment histories ending at 100, seed 2026111801. Its sixteen-step target law is N(100,16). Expected pinball loss is integrated analytically. This distinguishes revisions from noise in a finite set of realized targets.

The air-quality extension uses PM2.5 and PM10 at twelve Beijing stations, daily origins in 2016, context 256 and a 64-hour future buffer. Only complete contexts and targets are retained. Of 8,784 candidates, 48 fail the boundary rule, 6,478 have incomplete context, and 591 have incomplete targets. The remaining 1,667 cases cover 237 dates. Loss averages the available series per date; bootstrap samples all 366 calendar days, including empty days, with seven-day blocks and 3/14-day sensitivity. All 24 station/pollutant results are retained. These are synthetic pauses in a selected complete-window cohort.

Alternative settings are L128/H16/g8 and L256/H32/g16 on the original test rows. Four constant short ETTh2 histories activate the scale floor. The L128 results therefore also report scores with the original 256-observation scale. This sensitivity is separate from the declared short-context score. One Moirai-2 long-horizon ETTh2 case has a nonpositive outer interval width and is excluded only from width-normalized revision statistics.

All inference uses fixed checkpoint revisions. The consistency claim assumes a known noninformative pause, no new covariates, unchanged model parameters, and a fixed absolute target. Reusing an anchored forecast guarantees consistency, not predictive accuracy.

## Which value is stored in a missing slot?

For Moirai-1.1 we changed the eight numbers stored during the pause and kept
their observation flags false. The default stores zeros. The last-reading
condition stores the last observed value eight times. Ordinary forward fill
stores the same numbers with the flags set to true. The anchor always forecasts
from the last reading with no added gap.

We examined the placeholder choices after seeing the initial results.
The main comparison uses the last reading because it reduced mean drift,
median drift and mean loss relative to the default in all three datasets.
The appendix reports the context mean and zeroing all missing coordinates
after scaling, including padding. These are exploratory comparisons on the
same cases. The intervals do not correct for the choice of intervention.

Run `python src/placeholder_summary.py` to regenerate both tables and
`output/placeholders.csv`. The median is taken over case-level drift D,
which already averages the movement of the three quantiles. Loss reduction
is 100 times one minus the ratio of the mean losses for last reading and
default zero. The paired bootstrap uses the same date blocks as the primary
analysis. To analyze a new score export, add
`--cache output/new_case_scores --output output/new_placeholders`.

## Are the Moirai-2 paths equivalent after correction?

The offline replay compares all eight steps and three reported quantiles in
the saved batched GluonTS forecasts and corrected array forecasts. During
inference, `src/moirai2_repair.py` also calls the official GluonTS predictor
on all paused evaluation inputs and records its maximum absolute difference
from the corrected array forecasts in `results/moirai2_repair.json`.

## What happens if we change the request length?

This exploratory check reuses the original 4,388 held-out cases. Forecast A
starts from the last reading at time t. Its sixteenth output is for t+16.
Forecast N starts after eight missing entries. Its eighth output is for t+16.
Ask for 16 outputs from that same paused input and compare the first eight
to N. They refer to t+9 through t+16. Output 16 of that new request refers
to t+24 and is never used to score t+16.

For a second control, prepend the eight missing entries to the 256 readings.
Take output 16 of a 16-step request. This keeps the total input length and
number of blanks identical to the extended request, but the final reading
now ends the input. Compare each control to A using the original interval
width. The placement comparison changes both patch layout and output position.
Moirai-2 uses GluonTS. The adjusted Moirai-1.1 run sets missing coordinates
to zero after scaling, including padding.

## How often do larger revisions hurt?

For each model and each individual series, rank cases by the original
three-quantile drift. Split the ranked cases into halves, breaking ties by
date. Each dataset has the same series composition in both halves. For each
case subtract anchored loss from native loss. Report the fraction of positive
differences, the mean absolute difference and the signed mean. A positive
difference means a worse forecast after the pause. These comparisons describe
the evaluation sample. The split is not a deployable decision threshold.

The file cached/pause_scores.csv.gz contains per-case drift, maximum absolute
change over all 24 shared predictions (8 steps times 3 quantiles), and the
paired change in scaled loss. It contains no raw observations. The offline
replay checks the summaries against cached/pause_reference.csv.
