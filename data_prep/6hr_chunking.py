# # Aggregates hourly dataset into 6-hour chunks.
#
# Processes the meters in batches. Each batch is loaded, summed to 6 hour chunks, checked
# against the original, and written to its own small file. At the end the small files
# are stitched into one 6hr chunk parquet file. Memory use depends on the batch size
# (TARGET_ROWS_PER_CHUNK), NOT on how big the whole file is.
#
# If you still run out of memory, lower TARGET_ROWS_PER_CHUNK (e.g. 1_000_000).

import math
import os
import shutil
from pathlib import Path
import polars as pl

# Path should lead to data folder in the github repo
BASE_DIR = Path(__file__).resolve().parent.parent / "data"

READINGS_PATH = BASE_DIR / "combined_galveston_hourly.parquet"        # input  (hourly data)
SIXHOUR_CHUNK_PATH = BASE_DIR / "combined_galveston_6h_chunks.parquet"            # output (6 hourly)
PARTS_DIR = BASE_DIR / "combined_galveston_6hr_parts"                 # temporary, deleted at the end

EVERY = "6h"
READS_PER_BUCKET = 6  # 

# How many 15-minute rows to process at a time. 
# Lower it if you get memory errors (smaller batches cost almost no extra time).
TARGET_ROWS_PER_CHUNK = 2_000_000

# Size up the job
# Row count comes from the parquet file's metadata (no data is read). The list of meters
# is found with the STREAMING engine, which de-duplicates as it reads instead of loading
# the whole (very large) meter-ID column into memory first.

def collect_streaming(lazy_frame):
    """Run a lazy query in streaming mode (works on both newer and older polars)."""
    try:
        return lazy_frame.collect(engine="streaming")
    except (TypeError, ValueError):  # older polars doesn't accept engine="streaming"
        return lazy_frame.collect(streaming=True)


raw = pl.scan_parquet(READINGS_PATH)
n_rows = raw.select(pl.len()).collect()[0, 0]
meter_ids = collect_streaming(raw.select("meter_id").unique().sort("meter_id"))["meter_id"].to_list()
n_meters = len(meter_ids)

meters_per_chunk = max(1, int(TARGET_ROWS_PER_CHUNK * n_meters / n_rows))
chunks = [meter_ids[i : i + meters_per_chunk] for i in range(0, n_meters, meters_per_chunk)]
print(f"{n_rows:,} rows, {n_meters:,} meters -> {len(chunks)} chunks of up to {meters_per_chunk:,} meters")

# Process one batch of meters at a time
# Each batch is checked against the original (same number of readings, same total usage)
# before it is written, so a problem stops the run immediately.

if PARTS_DIR.exists():
    shutil.rmtree(PARTS_DIR)  # clear leftovers from any earlier interrupted run
PARTS_DIR.mkdir()

total_raw_values = 0
total_raw_usage = 0.0

for i, ids in enumerate(chunks):
    # filter FIRST (on the original column name) so only this batch's rows are read
    chunk = (
        raw.filter(pl.col("meter_id").is_in(ids))
        .select(
            pl.col("meter_id"),
            pl.col("timestamp_utc"),
            pl.col("usage_m3"),
            pl.col("max_15min_m3"),
        )
        .collect()
    )

    hourly_part = (
        chunk.group_by("meter_id", pl.col("timestamp_utc").dt.truncate(EVERY))
        .agg(
            pl.col("usage_m3").sum().alias("usage_m3"),
            pl.col("usage_m3").count().alias("n_reads"),  # count() skips nulls
            pl.col("usage_m3").max().alias("max_hourly_m3"),
            pl.col("max_15min_m3").max(),
        )
        # an chunk whose values were ALL null would otherwise sum to 0.0 — make it null instead
        .with_columns(pl.when(pl.col("n_reads") > 0).then(pl.col("usage_m3")).alias("usage_m3"))
        .sort("meter_id", "timestamp_utc")
    )

    # reconcile this batch against its own raw rows
    raw_values = chunk["usage_m3"].count()
    raw_usage = chunk["usage_m3"].sum() or 0.0
    part_values = hourly_part["n_reads"].cast(pl.Int64).sum()
    part_usage = hourly_part["usage_m3"].sum() or 0.0
    assert raw_values == part_values, f"chunk {i}: reading counts don't match!"
    assert math.isclose(raw_usage, part_usage, rel_tol=1e-9, abs_tol=1e-9), f"chunk {i}: usage doesn't match!"

    total_raw_values += raw_values
    total_raw_usage += raw_usage
    hourly_part.write_parquet(PARTS_DIR / f"part_{i:05d}.parquet", compression="zstd")
    print(f"  chunk {i + 1}/{len(chunks)}: {chunk.height:,} Hourly rows -> {hourly_part.height:,} 6 hour rows")
    del chunk, hourly_part

# Stitch the parts into one file
# Batches were made in sorted-meter order and each is sorted by (meter, time), so the
# combined file is sorted by meter then time. Streamed, so it stays small in memory.

pl.scan_parquet(sorted(PARTS_DIR.glob("part_*.parquet"))).sink_parquet(SIXHOUR_CHUNK_PATH, compression="zstd")
shutil.rmtree(PARTS_DIR)
print(f"Wrote {SIXHOUR_CHUNK_PATH}")

# Final checks, size comparison, completeness

hourly_scan = pl.scan_parquet(SIXHOUR_CHUNK_PATH)
final = hourly_scan.select(
    pl.len().alias("n_rows"),
    pl.col("n_reads").cast(pl.Int64).sum().alias("n_values"),
    pl.col("usage_m3").sum().alias("total_usage"),
    (pl.col("n_reads") == READS_PER_BUCKET).sum().alias("complete_hours"),
    (pl.col("n_reads") < READS_PER_BUCKET).sum().alias("partial_hours"),
    (pl.col("n_reads") > READS_PER_BUCKET).sum().alias("hours_with_duplicates"),
).collect()

assert final["n_values"][0] == total_raw_values, "final file lost or gained readings!"
assert math.isclose(final["total_usage"][0], total_raw_usage, rel_tol=1e-9, abs_tol=1e-9), "final total usage differs!"
print("Checks passed: same number of readings and same total usage as the hourly file.\n")

raw_mb = os.path.getsize(READINGS_PATH) / 1e6
hourly_mb = os.path.getsize(SIXHOUR_CHUNK_PATH) / 1e6
print(f"Rows:  {n_rows:,} -> {final['n_rows'][0]:,} ({n_rows / final['n_rows'][0]:.1f}x fewer)")
print(f"File:  {raw_mb:,.1f} MB -> {hourly_mb:,.1f} MB ({raw_mb / hourly_mb:.1f}x smaller)")
print("\nHour completeness:\n", final.select("complete_hours", "partial_hours", "hours_with_duplicates"))
print("\nPreview:")
print(hourly_scan.head(8).collect())

