"""
make_rollups.py - build hourly, daily and weekly files from the 15-minute meter readings.

Reads the 15-minute file one batch of meters at a time and builds every rollup in ROLLUPS from each
batch. Every batch, and every finished file, is checked against the original readings (same number of
readings, same total usage).

Buckets: hourly = UTC hours (they line up with local hours); daily = local calendar days; weekly = local
weeks starting Monday. Local = Galveston time, so days run midnight to midnight there.

Output columns: meter_id, a time column (hourly: timestamp_utc; daily: date_local; weekly:
week_start_local), usage_m3 (sum of the 15-minute values; null if all were null), n_reads (non-null
values in the bucket), max_15min_m3 (peak 15-minute value). Daily and weekly also get expected_reads
(96 per day, adjusted on daylight-saving days): n_reads below it = gaps, above it = duplicates.

Input:   data/combined_galveston_reduced.parquet (meter_uuid, timestamp_UTC, water_usage_m3)
Outputs: data/combined_galveston_hourly.parquet (next: trim.py), data/combined_galveston_daily.parquet,
         data/combined_galveston_weekly.parquet
(data/ is the folder at the top of the repository)
Memory:  about 0.6 GB per 2 million rows in a batch; lower TARGET_ROWS_PER_CHUNK if you run out.

Usage: python make_rollups.py

AI disclosure: this script was written with help from Claude (Anthropic).
"""
import math
import shutil
from pathlib import Path

import polars as pl

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
ROLLUPS = ["hourly", "daily", "weekly"]   # which files to build
DATA_DIR = Path(__file__).resolve().parent.parent / "data"   # input and outputs: data/ at the top of the repository
READINGS_FILE = "combined_galveston_reduced.parquet"
LOCAL_TZ = "America/Chicago"
TARGET_ROWS_PER_CHUNK = 2_000_000         # 15-minute rows per batch (lower = less memory)
# rollup -> (bucket length, time column name, output file)
SPECS = {"hourly": ("1h", "timestamp_utc", "combined_galveston_hourly.parquet"),
         "daily": ("1d", "date_local", "combined_galveston_daily.parquet"),
         "weekly": ("1w", "week_start_local", "combined_galveston_weekly.parquet")}


def rollup(chunk, name):
    """Totals per meter and bucket for one batch. Returns (table, duplicate rows found)."""
    every, time_col, _ = SPECS[name]
    ts = pl.col("timestamp_utc")
    if name != "hourly":
        ts = ts.dt.convert_time_zone(LOCAL_TZ)               # local days/weeks, daylight saving handled
    agg = (chunk.group_by("meter_id", ts.dt.truncate(every).alias("start"))
           .agg(usage_m3=pl.col("usage_m3").sum(),
                n_reads=pl.col("usage_m3").count(),          # count() skips nulls
                max_15min_m3=pl.col("usage_m3").max(),
                dups=pl.len() - pl.col("timestamp_utc").n_unique())
           .with_columns(usage_m3=pl.when(pl.col("n_reads") > 0).then("usage_m3")))   # all null -> null, not 0
    if name == "hourly":
        table = agg.select("meter_id", pl.col("start").alias(time_col), "usage_m3", "n_reads", "max_15min_m3")
    else:
        slots = (pl.col("start").dt.offset_by(every) - pl.col("start")).dt.total_minutes() // 15
        table = agg.select("meter_id", pl.col("start").dt.date().alias(time_col), "usage_m3", "n_reads",
                           slots.cast(pl.Int32).alias("expected_reads"), "max_15min_m3")
    return table.sort("meter_id", time_col), int(agg["dups"].sum())


def main():
    raw = pl.scan_parquet(DATA_DIR / READINGS_FILE)
    n_rows = raw.select(pl.len()).collect().item()
    meters = raw.select("meter_uuid").unique().sort("meter_uuid").collect(engine="streaming")["meter_uuid"].to_list()
    step = max(1, TARGET_ROWS_PER_CHUNK * len(meters) // n_rows)
    batches = [meters[i:i + step] for i in range(0, len(meters), step)]
    print(f"{n_rows:,} rows, {len(meters):,} meters -> {len(batches)} batches; building {', '.join(ROLLUPS)}")

    parts = {r: DATA_DIR / f"{r}_parts" for r in ROLLUPS}       # temporary batch files, deleted at the end
    for d in parts.values():
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()

    total_reads, total_usage, dups = 0, 0.0, dict.fromkeys(ROLLUPS, 0)
    for i, ids in enumerate(batches):
        chunk = (raw.filter(pl.col("meter_uuid").is_in(ids))
                 .select(meter_id="meter_uuid", timestamp_utc="timestamp_UTC", usage_m3="water_usage_m3")
                 .collect())
        reads, usage = chunk["usage_m3"].count(), chunk["usage_m3"].sum() or 0.0
        total_reads, total_usage = total_reads + reads, total_usage + usage
        for r in ROLLUPS:
            table, n = rollup(chunk, r)
            assert table["n_reads"].sum() == reads, f"batch {i}, {r}: reading counts don't match"
            assert math.isclose(table["usage_m3"].sum() or 0.0, usage, rel_tol=1e-9, abs_tol=1e-9), \
                f"batch {i}, {r}: usage doesn't match"
            dups[r] += n
            table.write_parquet(parts[r] / f"part_{i:05d}.parquet", compression="zstd")
        print(f"  batch {i + 1}/{len(batches)}: {chunk.height:,} rows")

    for r in ROLLUPS:
        out = DATA_DIR / SPECS[r][2]
        pl.scan_parquet(sorted(parts[r].glob("part_*.parquet"))).sink_parquet(out, compression="zstd")
        shutil.rmtree(parts[r])
        expected = pl.lit(4) if r == "hourly" else pl.col("expected_reads")
        f = pl.scan_parquet(out).select(
            rows=pl.len(), reads=pl.col("n_reads").cast(pl.Int64).sum(), usage=pl.col("usage_m3").sum(),
            complete=(pl.col("n_reads") == expected).sum(), partial=(pl.col("n_reads") < expected).sum(),
        ).collect().row(0, named=True)
        assert f["reads"] == total_reads, f"{r}: file lost or gained readings"
        assert math.isclose(f["usage"], total_usage, rel_tol=1e-9, abs_tol=1e-9), f"{r}: total usage differs"
        print(f"{r}: {out.name}, {f['rows']:,} rows ({n_rows / f['rows']:.1f}x fewer), {f['complete']:,} complete "
              f"and {f['partial']:,} partial buckets, {dups[r]:,} duplicate readings. Checks passed.")


if __name__ == "__main__":
    main()
