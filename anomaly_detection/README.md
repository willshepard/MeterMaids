# Anomaly detection (IF3)

Finds likely leaks in hourly smart water meter data (Galveston, 2024) with **IF3**, an Isolation Forest
that compares every meter only with its own past. Because the data has no confirmed leaks, we inject
synthetic leaks and bursts with known meter, start, end and size into meters that look clean, then
measure which ones the model finds and how often it flags meters with no injected anomaly.

## Folder contents

| File | What it does |
|---|---|
| `inject.py` | Step 1. Injects one synthetic anomaly into 15% of clean meters (slow leak, growing leak or burst; three sizes). |
| `make_sample.py` | Step 2. Builds the data set to score: the full data (all clean meters) or a small development sample. |
| `meter_rules.py` | Per-meter record features (used by IF3) and the custom rules model. |
| `if_model_3.py` | IF3, the final model. |
| `evaluate.py` | Step 3. Scores one model on one data set: what it caught, the confirmed check, false alarms. |
| `run_full.py` | Step 4. Runs `evaluate.py` on the full data for every seed, then `false_positives.py`. |
| `false_positives.py` | False-alarm table for every saved run. |
| `run_compression.py` | Optional. What PAA compression (6, 12, 24 hours) costs IF3, on the development samples. |
| `anomaly_detection_final_plots.py` | Step 5. The report figures. |
| `archive/` | IF1 (`if_baseline.py`, the original model, which also writes the clean meter list) and IF2 (`if_model_2.py`), replaced by IF3. `evaluate.py` can still score them. See `archive/README.md`. |

Every script has a **SETTINGS** block at the top (seed, full data or sample, model) and a docstring
listing its inputs and outputs.

## Data (not in the repository)

The scripts read two files from `data/` at the top of the repository:

- `final_trimmed.parquet`: hourly data from `data_prep/trim.py`, one row per meter-hour: `meter_id`,
  `timestamp_utc` (UTC), `usage_m3`, `n_reads` (15-minute reads in the hour, complete = 4), `max_15min_m3`
- `combined_accepted.parquet`: the clean meter list (`meter_id`), meters IF1 did not flag. Make it once with
  `python archive/if_baseline.py` (or the notebook `archive/if_combined_pipeline.ipynb`, same result)

The injected data and samples the scripts make are written to this folder; results and figures go to
`eval_results/`, which is created when needed. Both are ignored by git.
Run each script from this folder, e.g. `python inject.py`.

## Setup

```
pip install -r requirements.txt
```

## How to run

| Step | Command | Settings to check |
|---|---|---|
| 0 | `python archive/if_baseline.py` | once: writes the clean meter list to `data/` |
| 1 | `python inject.py` | `SEED` (7, then 42) |
| 2 | `python make_sample.py` | same `SEED`; `FULL = True` (use `False` for the development sample used by `run_compression.py`) |
| 3–4 | `python run_full.py` | `SEEDS`, `DETECTORS` |
| 5 | `python anomaly_detection_final_plots.py` | `SEED`, or `POOLED = True` to combine both seeds |
| optional | `python run_compression.py` | needs the development samples (`FULL = False` in step 2) |

Run steps 1 and 2 once for each seed. `evaluate.py` can also be run on its own (`DETECTOR`, `SEED`, `FULL`).
The full data is about 88 million rows: each model and seed takes about 5 minutes and up to about 5 GB of memory.

## How results are measured

- **Flag budget:** each model flags the top 0.1% of meter-days. An anomaly is **caught** if at least one of
  its days is flagged.
- **Chance:** the number caught if 0.1% of meter-days were flagged at random (about 16 on the full data).
- **Confirmed:** the model also runs on the same data with the anomalies removed. A catch is confirmed
  only if the flagged day is not flagged without the anomaly.
- **False alarms:** flags on clean meters (meters with no injected anomaly). These are upper bounds,
  since clean meters may have real leaks.
- IF3 needs 30 days of history, so anomalies that end in January cannot be caught.

## Main results (full data, top 0.1% of meter-days)

| | Seed 7 | Seed 42 |
|---|---|---|
| Anomalies injected | 1,511 | 1,511 |
| Caught by IF3 | 629 (42%) | 659 (44%) |
| Slow leaks / growing leaks / bursts caught | 292/505, 336/505, 1/501 | 321/504, 333/487, 5/520 |
| Expected by chance | 16 | 16 |
| Clean meter-days flagged | 0.084% | 0.083% |
| Alerts per clean meter per year | 0.31 | 0.30 |
| Precision (flagged days that are injected anomalies) | 17.5% | 18.2% |

For comparison, IF1 caught 11 and 16, IF2 30 and 34, and the custom rules 387 and 399.

## Limitations

- **Bursts** (1–6 hours) are almost never caught: an injected burst is usually no bigger than the meter's
  own biggest hour of the past 60 days.
- **Review, not real-time alarms:** IF3 scores the whole year at once and keeps only the strongest day of
  each run of high days, so a leak is usually flagged in its last days. Early warning would need a
  version that scores each day using only earlier data.
- **Synthetic anomalies:** results are on injected anomalies, not confirmed real leaks.
- **Compression:** PAA beyond hourly data cuts IF3's catches by more than half (development samples).
- The seed-42 development sample in the report was cut from an earlier seed-42 injection into 5% of
  meters, so rerunning `run_compression.py` gives slightly different seed-42 numbers. The full-data
  results above use 15% for both seeds and can be reproduced exactly.

AI disclosure: the scripts in this folder were written with help from Claude (Anthropic).
