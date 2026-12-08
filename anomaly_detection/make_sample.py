"""
make_sample.py - step 2: build the data set the models are scored on, from one injection run.

FULL = True  (the report's main results): every meter on the clean meter list and every anomaly on them.
FULL = False (quick development sample): up to PER_CELL anomalous meters per anomaly type x size (9 cells,
             so small cells are not drowned out) plus N_CLEAN meters with no anomaly, about 1,000 meters.

Either way it keeps injected_m3, so evaluate.py can rebuild each meter's original usage
(usage_m3 - injected_m3) and score every meter with and without its anomaly.

Inputs (in this folder, from inject.py, plus the clean meter list)
    hourly_injected_seed<SEED>.parquet, anomaly_labels_seed<SEED>.csv, ../data/combined_accepted.parquet
Outputs (in this folder)
    FULL = True:   sample_hourly_full_seed<SEED>.parquet, sample_labels_full_seed<SEED>.csv
    FULL = False:  sample_hourly_seed<SEED>.parquet,      sample_labels_seed<SEED>.csv

Usage: python make_sample.py
Memory: FULL = True streams the data to disk without sorting it (about 88 million rows).

AI disclosure: this script was written with help from Claude (Anthropic).
"""
from pathlib import Path

import polars as pl

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
SEED = 7                   # injection run to use (inject.py SEED): 7 or 42
FULL = True                # True = all clean-list meters; False = small development sample

HERE = Path(__file__).resolve().parent     # inputs and outputs sit next to this script
CLEAN_LIST_FILE = "../data/combined_accepted.parquet"         # relative to this folder
PER_CELL = 45              # sample only: anomalous meters per type x size (up to 405)
N_CLEAN = 600              # sample only: meters with no anomaly
SAMPLE_SEED = 0            # sample only: random draw of meters
KEEP_COLS = ["meter_id", "timestamp_utc", "usage_m3", "n_reads", "max_15min_m3",
             "is_anomaly", "anomaly_id", "injected_m3", "injected_rate_m3_per_hour"]

part = "_full" if FULL else ""
out_hourly = HERE / f"sample_hourly{part}_seed{SEED}.parquet"
out_labels = HERE / f"sample_labels{part}_seed{SEED}.csv"

# ---------------------------------------------------------------------------
# keep clean-list meters only
# ---------------------------------------------------------------------------
clean_list = pl.read_parquet(HERE / CLEAN_LIST_FILE, columns=["meter_id"])["meter_id"]
bench = (pl.scan_parquet(HERE / f"hourly_injected_seed{SEED}.parquet")
         .filter(pl.col("meter_id").is_in(clean_list.implode())).select(KEEP_COLS))
labels = pl.read_csv(HERE / f"anomaly_labels_seed{SEED}.csv")

if FULL:
    bench_ids = bench.select("meter_id").unique().collect(engine="streaming")["meter_id"]
    picked = labels.filter(pl.col("meter_id").is_in(bench_ids.implode()))
    n_clean = bench_ids.len() - picked["meter_id"].n_unique()
    bench.sink_parquet(out_hourly, compression="zstd")      # no sort: every model sorts its own meters
else:
    bench_ids = bench.select("meter_id").unique().collect()["meter_id"].sort()   # sorted: reproducible draw
    labels = labels.filter(pl.col("meter_id").is_in(bench_ids.implode()))
    picked = (labels.sample(fraction=1.0, shuffle=True, seed=SAMPLE_SEED)
              .group_by("anomaly_type", "size", maintain_order=True).head(PER_CELL))
    clean_ids = (pl.DataFrame({"meter_id": bench_ids})
                 .filter(~pl.col("meter_id").is_in(labels["meter_id"].implode()))
                 .sample(n=min(N_CLEAN, bench_ids.len() - labels.height), seed=SAMPLE_SEED)["meter_id"])
    n_clean = clean_ids.len()
    (bench.filter(pl.col("meter_id").is_in(pl.concat([picked["meter_id"], clean_ids]).implode()))
     .sort("meter_id", "timestamp_utc").sink_parquet(out_hourly, compression="zstd"))
picked.sort("anomaly_id").write_csv(out_labels)

print(picked.group_by("anomaly_type", "size").len().sort("anomaly_type", "size"))
print(f"{picked.height} anomalies + {n_clean} meters without one -> {out_hourly.name} "
      f"({out_hourly.stat().st_size / 1e6:.0f} MB), {out_labels.name}")
