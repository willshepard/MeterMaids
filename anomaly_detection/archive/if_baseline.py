"""
if_baseline.py - IF1, the original Isolation Forest model (ARCHIVED: replaced by IF3, if_model_3.py).

Copied step for step from if_combined_pipeline.ipynb (cells 6-12, in this folder) so evaluate.py can
score it the same way as the newer models (DETECTOR = "IF1").
This is the model that builds the clean meter list (it flags its top 0.1% of meter-days and every
meter with a flag is removed). Run it on its own to write that list:

    python if_baseline.py     (from this folder; about the same time and memory as one evaluate.py run)

    Input:   data/final_trimmed.parquet (data/ at the top of the repository)
    Outputs: data/combined_accepted.parquet   clean meters: meter_id, flag_days (0), rejected_by ("accepted")
             data/combined_rejected.parquet   removed meters: meter_id, flag_days, rejected_by
                                              ("windows only", "summary only" or "both")
    Same files and columns as the save step of if_combined_pipeline.ipynb.

HOW IT SCORES A METER-DAY
    1. Four 6-hour local windows (night 00-06, morning 06-12, midday 12-18, evening 18-24); only
       (nearly) complete windows (20-28 fifteen-minute reads) and days with all four windows.
    2. Each meter's normal = median of each window and of the day total over its occupied days
       (day total > 0.05 m3). Meters with no occupied day are dropped.
    3. Features: asinh(window / max(normal, 0.02 m3)) for each window, the largest of those, and the
       same ratio for the day total.
    4. Two Isolation Forests (200 trees, 256 samples per tree, seed 42):
           windows = the four window ratios        summary = [largest window ratio, day-total ratio]
    5. combined = the higher of the two forests' percentiles (evaluate.py ranks it again).

On the full data at the top 0.1% it caught 11 (seed 7) and 16 (seed 42) of about 1,500 injected anomalies,
no better than chance (about 16), mostly because a few very high-use meters took most of its flags.

AI disclosure: this script was written with help from Claude (Anthropic).
"""
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest

TZ = "America/Chicago"
WINDOWS = ["night", "morning", "midday", "evening"]
RCOLS = [f"r_{w}" for w in WINDOWS]
MODELS = {"windows": RCOLS, "summary": ["max_total", "r_daily"]}
FLOOR = 0.02            # m3: smallest "normal" a window can have
OCCUPIED = 0.05         # m3/day: days above this build each meter's normal
N_TREES, MAX_SAMPLES, SEED = 200, 256, 42
TOP_FRAC = 0.001        # clean list: flag the top 0.1% of meter-days
MIN_FLAG_DAYS = 1       # clean list: a meter with this many flagged days is removed
DATA_DIR = Path(__file__).resolve().parents[2] / "data"     # data/ at the top of the repository


def score_days(hourly_lf):
    """meter_id, date, combined (plus each forest's percentile), as in the notebook."""
    ts = pl.col("timestamp_utc")
    if hourly_lf.collect_schema()["timestamp_utc"].time_zone is None:
        ts = ts.dt.replace_time_zone("UTC")
    hourly = (hourly_lf.with_columns(local=ts.dt.convert_time_zone(TZ))
              .with_columns(date=pl.col("local").dt.date(), hour=pl.col("local").dt.hour()))

    # 1. complete 6-hour windows, one row per meter-day
    six = (hourly.with_columns(window=pl.col("hour") // 6)
           .group_by("meter_id", "date", "window")
           .agg(usage_m3=pl.col("usage_m3").sum(), n_reads=pl.col("n_reads").sum())
           .filter(pl.col("n_reads").is_between(20, 28))
           .collect(engine="streaming"))
    day = (six.with_columns(window=pl.col("window").replace_strict(dict(enumerate(WINDOWS)), return_dtype=pl.Utf8))
           .pivot(on="window", index=["meter_id", "date"], values="usage_m3")
           .drop_nulls(WINDOWS)
           .sort("meter_id", "date"))

    # 2. each meter's normal from its occupied days
    base = (day.with_columns(total=pl.sum_horizontal(WINDOWS))
            .filter(pl.col("total") > OCCUPIED)
            .group_by("meter_id")
            .agg([pl.col(w).median().alias(f"med_{w}") for w in WINDOWS]
                 + [pl.col("total").median().alias("med_total")]))
    day = day.join(base, on="meter_id", how="inner")

    # 3. features
    def ratio(num, med):
        return num / pl.max_horizontal(pl.col(med), pl.lit(FLOOR))

    day = (day.with_columns(
               [ratio(pl.col(w), f"med_{w}").arcsinh().alias(f"r_{w}") for w in WINDOWS]
               + [ratio(pl.sum_horizontal(WINDOWS), "med_total").arcsinh().alias("r_daily")])
           .with_columns(max_total=pl.max_horizontal(RCOLS))
           .sort("meter_id", "date"))

    # 4. two forests, 5. combined = higher percentile
    for name, cols in MODELS.items():
        X = day.select(cols).to_numpy().astype(np.float32)
        forest = IsolationForest(n_estimators=N_TREES, max_samples=MAX_SAMPLES, random_state=SEED,
                                 n_jobs=-1).fit(X)
        day = day.with_columns(pl.Series(f"score_{name}", -forest.score_samples(X)))
    day = day.with_columns(pct_windows=pl.col("score_windows").rank() / pl.len(),
                           pct_summary=pl.col("score_summary").rank() / pl.len())
    day = day.with_columns(combined=pl.max_horizontal("pct_windows", "pct_summary"))
    return day.select("meter_id", "date", "combined", "pct_windows", "pct_summary")


def write_clean_list(data_dir=DATA_DIR):
    """Score every meter-day, flag the top TOP_FRAC, and write the accepted / rejected meter lists
    (the save step of if_combined_pipeline.ipynb)."""
    day = score_days(pl.scan_parquet(data_dir / "final_trimmed.parquet"))
    cutoff = float(day["combined"].quantile(1 - TOP_FRAC))
    day = day.with_columns(flag=pl.col("combined") > cutoff,
                           driver=pl.when(pl.col("pct_windows") >= pl.col("pct_summary"))
                                    .then(pl.lit("windows")).otherwise(pl.lit("summary")))
    comb = (day.group_by("meter_id")
               .agg(flag_days=pl.col("flag").sum(),
                    by_w=(pl.col("flag") & (pl.col("driver") == "windows")).any(),
                    by_s=(pl.col("flag") & (pl.col("driver") == "summary")).any())
               .with_columns(rejected_by=pl.when(pl.col("by_w") & pl.col("by_s")).then(pl.lit("both"))
                                           .when(pl.col("by_w")).then(pl.lit("windows only"))
                                           .when(pl.col("by_s")).then(pl.lit("summary only"))
                                           .otherwise(pl.lit("accepted")))
               .select("meter_id", "flag_days", "rejected_by"))
    rejected = comb.filter(pl.col("flag_days") >= MIN_FLAG_DAYS).sort("flag_days", descending=True)
    accepted = comb.filter(pl.col("flag_days") < MIN_FLAG_DAYS).sort("meter_id")
    rejected.write_parquet(data_dir / "combined_rejected.parquet")
    accepted.write_parquet(data_dir / "combined_accepted.parquet")
    print(f"{day.height:,} meter-days scored, {day['flag'].sum():,} flagged (top {TOP_FRAC:.1%})")
    print(f"{comb.height:,} meters: {rejected.height:,} removed ({rejected.height / comb.height:.1%}), "
          f"{accepted.height:,} clean")
    print(rejected.group_by("rejected_by").len().sort("len", descending=True))
    print(f"Wrote {data_dir / 'combined_accepted.parquet'} and combined_rejected.parquet")


if __name__ == "__main__":
    write_clean_list()
