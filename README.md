# MeterMaids: Smart Water Meter Clustering and Leak Detection

Virginia Tech CMDA Capstone, Fall 2026, for **Connected Things Inc.**

Code for analyzing a year of 15-minute synthetic smart water meter data from Galveston, TX (about 25,000 meters).
The goal is to understand water use across a whole utility without inspecting every meter by hand.
The repository covers four pieces of work:

1. **Data preparation.** Roll the 15-minute reads up to hourly data and keep the meters that recorded all of 2024.
2. **Meter clustering.** Group meters by *how* they use water (daily, weekly and seasonal shape), not *how much*, with k-means and a Gaussian mixture model.
3. **Frequency analysis.** Describe each meter by the frequencies in its hourly usage (Welch spectra) and group residential meters into four behavior types, including likely continuous-flow (leak) candidates.
4. **Anomaly (leak) detection.** Build a clean baseline of meters with an Isolation Forest, inject synthetic leaks and bursts with known size and timing, and measure how many the final model (**IF3**) finds.

## Repository layout

```
MeterMaids/
├── README.md                     this file
├── requirements.txt              Python packages for everything below
├── data_prep/
│   ├── make_rollups.py           15-minute reads -> hourly, daily and weekly files
│   ├── 6hr_chunking.py           Hourly reads -> 6 hour chunks. Run after make_rollups.py
│   └── trim.py                   keep meters that recorded all of 2024 -> final_trimmed.parquet
├── water_meter_filter_pipe.ipynb filter the data to 0.625" (residential) meters
├── meter_clustering.ipynb        k-means and GMM clustering of meter usage profiles
├── frequency_analysis.ipynb      spectral features and behavior groups
├── anomaly_detection/            clean meter list, leak injection, IF3 model, evaluation, figures
│   ├── README.md                 full instructions and results for this step
│   └── archive/                  earlier models IF1 and IF2, and the IF1 notebooks
└── data/                         put the Connected Things data here (not in the repository)
```

## Data

The meter data belongs to Connected Things and is not included. Create a `data/` folder at the top of the
repository. Every script and notebook reads from and writes to it.

Files from Connected Things:

| File | One row per | Columns used |
|---|---|---|
| `combined_galveston_reduced.parquet` | 15-minute reading | `meter_uuid`, `timestamp_UTC`, `water_usage_m3` |
| `combined_galveston_metadata_reduced.parquet` | meter | `meter_uuid`, `meter_size_inches` |

Files the code builds:

| File | Made by | Contents |
|---|---|---|
| `combined_galveston_hourly.parquet` (also `_daily`, `_weekly`) | `data_prep/make_rollups.py` | hourly totals for every meter |
| `final_trimmed.parquet` | `data_prep/trim.py` | hourly data for meters that recorded from January 1, 2024 to the end of the year with no gap over 24 hours: `meter_id`, `timestamp_utc` (UTC), `usage_m3`, `n_reads` (15-minute reads in the hour, complete = 4), `max_15min_m3` |
| `combined_galveston_6h_chunks.parquet` | `data_prep/6hr_chunking.py` | the same data in 6-hour totals starting at 00, 06, 12 and 18 UTC (`meter_id`, `timestamp_utc`, `usage_m3`, `n_reads`, `max_hourly_m3`, `max_15min_m3`) |
| `*_0625.parquet` | `water_meter_filter_pipe.ipynb` | the two files above, 0.625" meters only |
| `combined_accepted.parquet`, `combined_rejected.parquet` | `anomaly_detection/archive/if_baseline.py` | clean meter list for anomaly testing, and the meters removed |

All timestamps are UTC and are converted to local time (America/Chicago) inside the code.

## Setup

Python 3.10 or newer.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

Run from the top of the repository, in this order (open the notebooks with `jupyter lab`).

| Step | Command | Writes |
|---|---|---|
| 1 | `python data_prep/make_rollups.py` | `data/combined_galveston_hourly.parquet` (+ daily, weekly) |
| 2 | `python data_prep/trim.py` | `data/final_trimmed.parquet` |
| 3 | `water_meter_filter_pipe.ipynb` | `data/*_0625.parquet` |
| 4 | `meter_clustering.ipynb`, run twice: `DATASET = "hourly"`, restart the kernel, then `DATASET = "daypart"` | `clustering_output/` |
| 5 | `frequency_analysis.ipynb` | `outputs/frequency_analysis/` |
| 6 | `anomaly_detection/`, starting with `python anomaly_detection/archive/if_baseline.py` (see [its README](anomaly_detection/README.md)) | `data/combined_*.parquet`, `anomaly_detection/eval_results/` |

Steps 5 and 6 only need step 2. Every script checks its own output (`make_rollups.py` and `trim.py` stop
with an error if a reading or a meter is lost) and has a settings block at the top.

**Compute.** `make_rollups.py` works through the readings in batches (about 0.6 GB per 2 million rows).
Clustering and frequency analysis each need about 1 GB and a few minutes. Anomaly detection on the full data
(about 88 million rows) takes about 5 minutes and up to about 5 GB of memory per model and seed.

## Main results

**Clean meter screen.** Two Isolation Forests (6-hour window shape and daily summary) scored 11,102 meters.
Flagging the top 0.1% of meter-days removed 1,026 meters (9.2%), leaving 10,076 clean meters as the baseline
for anomaly testing.

**Clustering.** 11,219 meters with complete 2024 data, each reduced to a 168-value hour-of-week shape and a
12-value monthly shape, clustered with K = 4. Cluster profiles, the k sweep used to choose K, and an outlier
check are saved in the notebook and in `clustering_output/`.

**Frequency analysis.** Active 5/8" meters fall into four groups: *typical residential*, *scheduled timed use*,
*intermittent use* and *continuous flow*. Meters whose usage never reaches zero on at least 90% of days are
listed as leak candidates. Every number quoted in the report is saved to
`outputs/frequency_analysis/report_numbers.json`.

**Leak detection.** On the full data, with 1,511 synthetic anomalies injected per run and the top 0.1% of
meter-days flagged:

| | Seed 7 | Seed 42 |
|---|---|---|
| Anomalies caught by IF3 | 629 (42%) | 659 (44%) |
| Expected by chance | 16 | 16 |
| Alerts per clean meter per year | 0.31 | 0.30 |

IF3 catches about 60% of slow leaks and two-thirds of growing leaks, but almost no short bursts. See the
[anomaly detection README](anomaly_detection/README.md) for the full breakdown and comparison models.

## Limitations

- **Synthetic anomalies.** The data has no confirmed leaks, so detection is measured on injected ones.
  Flags on clean meters are upper bounds on false alarms, since clean meters may hold real leaks.
- **Review, not real-time.** IF3 scores a full year at once, so a leak is usually flagged near its end.
  Early warning would need a version that scores each day using only earlier data.
- **Bursts.** Bursts of 1 to 6 hours are rarely caught because they are usually no larger than the meter's own
  biggest hour of the previous 60 days.
- **Compression.** Averaging hourly data into 6, 12 or 24-hour blocks (PAA) cut IF3's catches by more than half.

## AI disclosure

Parts of this code were written with help from Claude (Anthropic), as noted in each script.
