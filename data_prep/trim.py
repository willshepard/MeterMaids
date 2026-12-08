"""
trim.py - keep only meters that recorded for the whole study period (all of 2024), and only rows in it.

A meter is kept if it
    1. started recording on or before START,
    2. was still recording at the end (a reading within END_TOLERANCE of the period's last hour),
    3. never stopped recording for more than MAX_GAP_HOURS in a row anywhere in the period
       (catches meters that drop out and come back; None = no gap limit), and
    4. optionally, has data for at least MIN_PCT_HOURS of the period's hours (None = no limit).
An hour counts as having data if it has at least one 15-minute reading (n_reads > 0).
It also prints how many meters other gap limits would keep, to help choose MAX_GAP_HOURS.

Input:  data/combined_galveston_hourly.parquet (from make_rollups.py)
Output: data/final_trimmed.parquet (the input of the notebooks and of anomaly_detection/)
(data/ is the folder at the top of the repository)
The output is checked after writing: right meters, no rows outside the period, no gap over the limit.

Usage: python trim.py

AI disclosure: this script was written with help from Claude (Anthropic).
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent.parent / "data"   # input and output: data/ at the top of the repository
HOURLY_FILE = "combined_galveston_hourly.parquet"
TRIMMED_FILE = "final_trimmed.parquet"
START = datetime(2024, 1, 1, tzinfo=timezone.utc)   # UTC; END is exclusive, so the last hour kept
END = datetime(2025, 1, 1, tzinfo=timezone.utc)     # is 2024-12-31 23:00 UTC
END_TOLERANCE = timedelta(days=1)              # "still recording at the end" = a reading this close to it
MAX_GAP_HOURS = 24                             # longest run of hours with no data a meter may have
MIN_PCT_HOURS = None                           # e.g. 0.95 = data for at least 95% of hours; None = off
METERS_PER_BATCH = 2000                        # meters per batch when measuring gaps (lower = less memory)

LAST_HOUR = END - timedelta(hours=1)
PERIOD_HOURS = int((END - START).total_seconds() // 3600)
in_period = pl.col("timestamp_utc").is_between(START, END, closed="left")


def longest_gaps(lf, meter_ids):
    """Longest run of hours without data inside the period, per meter, for one batch of meters
    (including the hours before a meter's first reading and after its last)."""
    return (lf.filter(pl.col("meter_id").is_in(meter_ids), pl.col("n_reads") > 0, in_period)
            .select("meter_id", "timestamp_utc").collect().sort("meter_id", "timestamp_utc")
            .group_by("meter_id")
            .agg(max_gap_hours=pl.max_horizontal(
                (pl.col("timestamp_utc").diff().dt.total_hours() - 1).max().fill_null(0),   # between readings
                (pl.col("timestamp_utc").min() - pl.lit(START)).dt.total_hours(),          # before the first
                (pl.lit(LAST_HOUR) - pl.col("timestamp_utc").max()).dt.total_hours())))    # after the last


def main():
    hourly = pl.scan_parquet(DATA_DIR / HOURLY_FILE)

    # 1. each meter's first reading, last reading before END, and hours with data in the period
    meters = (hourly.filter(pl.col("n_reads") > 0).group_by("meter_id")
              .agg(first_ts=pl.col("timestamp_utc").min(),
                   last_ts=pl.col("timestamp_utc").filter(pl.col("timestamp_utc") < END).max(),
                   hours_in_period=in_period.sum())
              .collect(engine="streaming"))
    if meters["last_ts"].max() < LAST_HOUR - END_TOLERANCE:
        raise ValueError(f"The data ends at {meters['last_ts'].max()}, before the end of the study period.")

    # 2. longest gap per meter, in batches so the whole file is never loaded at once
    ids = meters["meter_id"].sort().to_list()
    gaps = pl.concat([longest_gaps(hourly, ids[i:i + METERS_PER_BATCH]) for i in range(0, len(ids), METERS_PER_BATCH)])
    meters = (meters.join(gaps, on="meter_id", how="left")
              .with_columns(max_gap_hours=pl.col("max_gap_hours").fill_null(PERIOD_HOURS),   # no data in period
                            pct_hours=pl.col("hours_in_period") / PERIOD_HOURS,
                            started=pl.col("first_ts") <= START,
                            to_end=(pl.col("last_ts") >= LAST_HOUR - END_TOLERANCE).fill_null(False)))

    # 3. choose the meters and report why the others were dropped
    spans = meters.filter("started", "to_end")
    keep = spans
    if MAX_GAP_HOURS is not None:
        keep = keep.filter(pl.col("max_gap_hours") <= MAX_GAP_HOURS)
    if MIN_PCT_HOURS is not None:
        keep = keep.filter(pl.col("pct_hours") >= MIN_PCT_HOURS)
    print(f"Study period {START:%Y-%m-%d %H:%M} -> {END:%Y-%m-%d %H:%M} UTC ({PERIOD_HOURS:,} hours)")
    print(f"Meters: {meters.height:,}; dropped: {meters.filter(~pl.col('started')).height:,} started late, "
          f"{meters.filter(pl.col('started') & ~pl.col('to_end')).height:,} stopped early, "
          f"{spans.height - keep.height:,} too many missing hours; KEPT {keep.height:,}")
    print("Meters spanning the period that each gap limit would keep (hours): " + ", ".join(
        f"{g}: {spans.filter(pl.col('max_gap_hours') <= g).height:,}" for g in (0, 1, 6, 24, 72, 168)))
    print("... and each minimum share of hours with data: " + ", ".join(
        f"{t:.0%}: {spans.filter(pl.col('pct_hours') >= t).height:,}" for t in (0.80, 0.90, 0.95, 0.99)))

    # 4. write the kept meters' rows inside the period
    out = DATA_DIR / TRIMMED_FILE
    hourly.filter(in_period, pl.col("meter_id").is_in(keep["meter_id"].implode())).sink_parquet(out, compression="zstd")

    # 5. check the written file on its own
    trimmed = pl.scan_parquet(out)
    per_meter = (trimmed.filter(pl.col("n_reads") > 0).group_by("meter_id")
                 .agg(last_ts=pl.col("timestamp_utc").max()).collect(engine="streaming"))
    b = trimmed.select(rows=pl.len(), start=pl.col("timestamp_utc").min(),
                       end=pl.col("timestamp_utc").max()).collect().row(0, named=True)
    assert per_meter.height == keep.height, "number of meters in the file doesn't match"
    assert START <= b["start"] and b["end"] < END, "rows outside the study period"
    assert per_meter["last_ts"].min() >= LAST_HOUR - END_TOLERANCE, "a kept meter stops before the end"
    if MAX_GAP_HOURS is not None:
        kept = per_meter["meter_id"].sort().to_list()
        written = pl.concat([longest_gaps(trimmed, kept[i:i + METERS_PER_BATCH])
                             for i in range(0, len(kept), METERS_PER_BATCH)])
        assert written["max_gap_hours"].max() <= MAX_GAP_HOURS, "a kept meter has a gap over MAX_GAP_HOURS"
    print(f"Wrote {out.name}: {b['rows']:,} rows, {keep.height:,} meters, {b['start']} -> {b['end']}. Checks passed.")


if __name__ == "__main__":
    main()
