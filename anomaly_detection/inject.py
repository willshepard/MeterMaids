"""
inject.py - step 1: inject labelled synthetic anomalies into the hourly water meter data.

The real data has no confirmed leaks, so we add our own (with known meter, start, end and size) to
meters that look clean, and later check which ones each model finds.

What it does
    1. Keeps only meters on the clean meter list (CLEAN_LIST_FILE), so anomalies go into a clean baseline.
    2. Computes each meter's mean hourly usage (anomaly sizes are scaled to it).
    3. Randomly picks FRAC_METERS of those meters to get ONE anomaly each. All other meters are left
       untouched (they are needed to measure false alarms).
    4. For each picked meter, chooses a type, a size and a window of consecutive complete hours
       (4 fifteen-minute reads each), and adds the extra water.
    5. Writes the data with the anomalies added, and an answer key with one row per anomaly.

Anomaly types (sizes scale with each meter's mean hourly usage)
    slow_leak     constant extra flow of 5% / 20% / 50% of mean hourly usage, 3-21 days
    growing_leak  extra flow ramping up from ~0 to twice that size (same average), 7-28 days
    burst         5x / 15x / 40x mean hourly usage, 1-6 hours
    Types and sizes are equally likely. The same SEED (with the same input files) always gives the same
    anomalies.

Inputs (in data/ at the top of the repository)
    final_trimmed.parquet       hourly data from data_prep/trim.py: meter_id, timestamp_utc (UTC), usage_m3,
                                n_reads (15-minute reads in the hour, complete = 4), max_15min_m3
    combined_accepted.parquet   clean meter list (meter_id), from archive/if_baseline.py
Outputs (in this folder)
    hourly_injected_seed<SEED>.parquet   input data + anomalies, plus columns injected_m3,
                                          injected_rate_m3_per_hour, is_burst, anomaly_id, is_anomaly
    anomaly_labels_seed<SEED>.csv        answer key: one row per anomaly (meter, type, size, start,
                                          end, duration, magnitude, ...)

Usage: python inject.py      (the results in the report used SEED = 7 and SEED = 42)

Note: negative readings in the original data are kept as they are (also when computing mean usage).

AI disclosure: this script was written with help from Claude (Anthropic).
"""
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
SEED = 7                   # which meters and anomalies are drawn (in final report we used: 7 and 42)
FRAC_METERS = 0.15         # share of clean meters that get one anomaly each

HERE = Path(__file__).resolve().parent     # outputs are written next to this script
INPUT_FILE = "../data/final_trimmed.parquet"                  # relative to this folder
CLEAN_LIST_FILE = "../data/combined_accepted.parquet"         # set to None to allow every meter

ANOMALY_TYPES = ["slow_leak", "growing_leak", "burst"]
TYPE_PROBS = [1 / 3, 1 / 3, 1 / 3]
LEAK_SIZES = {"small": 0.05, "medium": 0.20, "large": 0.50}   # x mean hourly usage, added every hour
BURST_SIZES = {"small": 5.0, "medium": 15.0, "large": 40.0}   # x mean hourly usage, added every hour
DURATION_HOURS = {"slow_leak": (3 * 24, 21 * 24), "growing_leak": (7 * 24, 28 * 24), "burst": (1, 6)}
COMPLETE_READS = 4         # a complete hour has four 15-minute reads
MAX_TRIES_PER_METER = 50   # attempts to find a valid window on one meter before skipping it


# ---------------------------------------------------------------------------
# choose a window of complete hours on one meter
# ---------------------------------------------------------------------------
def find_window(series, n_rows, rng):
    """Index of the first row of n_rows consecutive complete hours, or None if there is none.
    series = one meter's rows sorted by time."""
    t = series["timestamp_utc"]
    row_idx = ((t - t[0]).dt.total_seconds() // 3600).cast(pl.Int64).to_numpy()
    good = series.select(pl.col("usage_m3").is_not_null() & (pl.col("n_reads") == COMPLETE_READS)
                         ).to_series().to_numpy()
    grid = np.zeros(row_idx[-1] + 1, dtype=np.int32)       # missing hours count as bad
    grid[row_idx[good]] = 1
    if grid.size < n_rows:
        return None
    csum = np.concatenate([[0], np.cumsum(grid)])
    valid_starts = np.flatnonzero((csum[n_rows:] - csum[:-n_rows]) == n_rows)
    if valid_starts.size == 0:
        return None
    start = int(rng.choice(valid_starts))
    return int(np.searchsorted(row_idx, start))


# ---------------------------------------------------------------------------
# build one anomaly on one meter
# ---------------------------------------------------------------------------
def make_anomaly(series, mean_usage, anomaly_id, rng):
    a_type = str(rng.choice(ANOMALY_TYPES, p=TYPE_PROBS))
    size = str(rng.choice(list(LEAK_SIZES)))
    lo, hi = DURATION_HOURS[a_type]
    hours = int(rng.integers(lo, hi + 1))

    start_row = find_window(series, hours, rng)
    if start_row is None:
        return None, None
    window = series.slice(start_row, hours)
    k = np.arange(hours)

    if a_type == "slow_leak":
        peak_rate = LEAK_SIZES[size] * mean_usage
        rate = np.full(hours, peak_rate)
    elif a_type == "growing_leak":                          # ramps up to 2x the size: average = size
        peak_rate = 2 * LEAK_SIZES[size] * mean_usage
        rate = peak_rate * (k + 1) / hours
    else:
        peak_rate = BURST_SIZES[size] * mean_usage
        rate = np.full(hours, peak_rate)
    added = rate                                            # one row per hour: m3 added = rate per hour

    hits = window.select("meter_id", "timestamp_utc").with_columns(
        pl.Series("injected_m3", added),
        pl.Series("injected_rate_m3_per_hour", rate),
        pl.lit(a_type == "burst").alias("is_burst"),
        pl.lit(anomaly_id).alias("anomaly_id"))
    start = window["timestamp_utc"][0]
    label = {
        "anomaly_id": anomaly_id, "meter_id": window["meter_id"][0], "anomaly_type": a_type, "size": size,
        "start_utc": start, "end_utc": start + timedelta(hours=hours),   # end is exclusive
        "n_rows": hours, "duration_hours": hours,
        "magnitude_m3_per_hour": peak_rate,                 # growing_leak: the final (peak) rate
        "meter_mean_m3_per_hour": mean_usage, "total_added_m3": float(added.sum()),
    }
    return label, hits


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    input_path = HERE / INPUT_FILE
    output_path = HERE / f"hourly_injected_seed{SEED}.parquet"
    labels_path = HERE / f"anomaly_labels_seed{SEED}.csv"
    print(f"Input: {input_path}  (seed {SEED}, {FRAC_METERS:.0%} of clean meters)")
    rng = np.random.default_rng(SEED)
    lf = pl.scan_parquet(input_path)

    # meters that can receive an anomaly: on the clean list, with usage above zero on average
    stats = (lf.group_by("meter_id").agg(mean_usage=pl.col("usage_m3").mean())
             .collect().sort("meter_id"))                   # sorted, so the random draw is reproducible
    elig = stats.filter(pl.col("mean_usage") > 0)
    if CLEAN_LIST_FILE is not None:
        clean_ids = pl.read_parquet(HERE / CLEAN_LIST_FILE, columns=["meter_id"])["meter_id"]
        elig = elig.filter(pl.col("meter_id").is_in(clean_ids.implode()))
    n_target = max(1, round(FRAC_METERS * elig.height))
    print(f"  {stats.height:,} meters in data, {elig.height:,} eligible, {n_target:,} get an anomaly")

    # draw extra candidates in case some meters have no valid window
    order = rng.permutation(elig.height)[:min(elig.height, int(n_target * 1.5) + 10)]
    candidates = elig[order.tolist()]
    cand_data = (lf.filter(pl.col("meter_id").is_in(candidates["meter_id"].implode()))
                 .collect().sort("meter_id", "timestamp_utc"))
    by_meter = cand_data.partition_by("meter_id", as_dict=True)

    labels, hits_list = [], []
    for rec in candidates.iter_rows(named=True):
        if len(labels) >= n_target:
            break
        for _ in range(MAX_TRIES_PER_METER):
            label, hits = make_anomaly(by_meter[(rec["meter_id"],)], rec["mean_usage"], len(labels) + 1, rng)
            if label is not None:
                labels.append(label)
                hits_list.append(hits)
                break
    if len(labels) < n_target:
        print(f"  Warning: only placed {len(labels)} of {n_target} anomalies.")
    labels_df, hits_df = pl.DataFrame(labels), pl.concat(hits_list)

    # add the water: usage and the 15-minute max (extra flow spread evenly over the hour's 4 reads)
    out = (lf.join(hits_df.lazy(), on=["meter_id", "timestamp_utc"], how="left")
           .with_columns(pl.col("injected_m3").fill_null(0.0), pl.col("injected_rate_m3_per_hour").fill_null(0.0),
                         pl.col("is_burst").fill_null(False), is_anomaly=pl.col("anomaly_id").is_not_null())
           .with_columns(max_15min_m3=pl.col("max_15min_m3") + pl.col("injected_m3") / 4)
           .with_columns(usage_m3=pl.col("usage_m3") + pl.col("injected_m3")))
    print("Writing injected data ...")
    try:
        out.sink_parquet(output_path)
    except Exception as err:                                # older polars versions cannot stream this join
        print(f"  Streaming write failed ({err}); collecting in memory instead.")
        out.collect().write_parquet(output_path)
    labels_df.write_csv(labels_path)

    print(f"\nDone. {labels_df.height} anomalies injected.")
    print(labels_df.group_by("anomaly_type", "size").len().sort("anomaly_type", "size"))
    print(f"  Data   -> {output_path}\n  Labels -> {labels_path}")


if __name__ == "__main__":
    main()
