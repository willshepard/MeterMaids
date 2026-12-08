"""
if_model_2.py - IF2, the second Isolation Forest version (ARCHIVED: replaced by IF3, if_model_3.py).

Kept for the record; evaluate.py can still score it (DETECTOR = "IF2"). Same interface as IF1
(if_baseline.py): score_days(hourly LazyFrame) -> one row per meter-day.

Input: a polars LazyFrame of hourly rows with columns
    meter_id, timestamp_utc, usage_m3, n_reads   (n_reads = 15-minute reads in the hour, complete = 4)

Output: one row per meter-day with
    score_windows, score_summary, score_leak   Isolation Forest anomaly scores (higher = more anomalous)
    pct_windows, pct_summary, pct_leak         the same scores as percentiles (share of meter-days they beat)
    combined                                   the combined score, as a percentile (see 6 below)
    flag_windows, flag_summary, flag_leak, flag_combined   top TOP_FRAC (0.1%) of each score

WHAT CHANGED FROM IF1 (if_baseline.py / if_combined_pipeline.ipynb)
Unchanged: the 6-hour local windows (night, morning, midday, evening), complete windows only
(n_reads 20-28), negatives kept, meters with no occupied day dropped, normals from occupied days
(total > OCCUPIED), 200 trees, max_samples 256, seed 42, flag the top 0.1% of meter-days.
Changed:
  1. z-scores: each value is compared with the meter's own usual value AND usual variation:
         z = (v - median of v) / max(1.4826 x MAD of v, MIN_SPREAD),  v = asinh(value / FLOOR)
     (IF1's ratio: asinh(value / max(median, FLOOR)) only uses the usual value.)
  2. one-sided: z below 0 is set to 0, so only MORE water than usual can look anomalous
     (empty and low-use days no longer compete with anomalies for the flags).
  3. weekday/weekend normals: medians and MADs are computed separately for weekdays and weekends
     (falling back to the meter's overall normal when a group has fewer than MIN_GROUP_DAYS days).
  4. windows model uses window SHARES: each window's share of the day, z-scored against the meter's
     usual share, so the model sees WHEN water was used separately from HOW MUCH.
  5. a third LEAK model: minimum night hour (z), plus 7-day trailing averages of the daily z and of the
     night-minimum z, so a small rise that lasts many days adds up.
  6. combining: the three models' percentiles are AVERAGED (IF1 takes the highest), so a day has to look
     unusual to several models, which screens out ordinary high days that only one model reacts to. Because a
     burst shows up in the summary model alone, the summary model's most extreme days (its top
     OVERRIDE_FRAC = a quarter of the flag budget) are always flagged ("burst override").
  Models:  windows = [z share of each window]
           summary = [max z of the 4 window volumes, z of the daily total]
           leak    = [z of night minimum, 7-day mean of daily z, 7-day mean of night-minimum z]

Chosen from about 20 variants on one injection run. On the full data at the top 0.1% it caught 30 (seed 7)
and 34 (seed 42) of about 1,500 anomalies, against 11 and 16 for IF1 (chance about 16), so it was replaced
by IF3, which compares each meter only with its own past.

AI disclosure: this script was written with help from Claude (Anthropic).
"""
import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest

# ---- settings kept from IF1 ----
TZ = "America/Chicago"
WINDOWS = ["night", "morning", "midday", "evening"]
FLOOR = 0.02            # m³: asinh scale for volumes
OCCUPIED = 0.05         # m³/day: days above this build each meter's normal
TOP_FRAC = 0.001        # flag the top 0.1% of meter-days
N_TREES, MAX_SAMPLES, SEED = 200, 256, 42

# ---- new settings ----
MIN_SPREAD = 0.10       # smallest spread a meter can have (asinh scale), so very steady meters don't explode
SHARE_MIN_SPREAD = 0.03 # same, for window shares (0.03 = 3 percentage points)
MIN_GROUP_DAYS = 8      # weekday/weekend normals need this many occupied days, else the meter's overall normal
ROLL_DAYS = 7           # trailing window for the leak features
OVERRIDE_FRAC = TOP_FRAC / 4   # share of days the summary model alone always flags (burst override)

MODEL_NAMES = ["windows", "summary", "leak"]


def _meter_days(hourly_lf):
    """One row per meter-day: the four window sums, the day total and the minimum night hour."""
    ts = pl.col("timestamp_utc")
    if hourly_lf.collect_schema()["timestamp_utc"].time_zone is None:
        ts = ts.dt.replace_time_zone("UTC")
    hourly = (hourly_lf.with_columns(local=ts.dt.convert_time_zone(TZ))
              .with_columns(date=pl.col("local").dt.date(), hour=pl.col("local").dt.hour()))

    six = (hourly.with_columns(window=pl.col("hour") // 6)
           .group_by("meter_id", "date", "window")
           .agg(usage_m3=pl.col("usage_m3").sum(), n_reads=pl.col("n_reads").sum())
           .filter(pl.col("n_reads").is_between(20, 28))          # (nearly) complete windows only
           .collect(engine="streaming"))
    day = (six.with_columns(window=pl.col("window").replace_strict(dict(enumerate(WINDOWS)), return_dtype=pl.Utf8))
           .pivot(on="window", index=["meter_id", "date"], values="usage_m3")
           .drop_nulls(WINDOWS))
    night_min = (hourly.filter((pl.col("hour") < 6) & pl.col("usage_m3").is_not_null())
                 .group_by("meter_id", "date").agg(min_night=pl.col("usage_m3").min())
                 .collect(engine="streaming"))
    day = (day.join(night_min, on=["meter_id", "date"], how="left")
           .with_columns(total=pl.sum_horizontal(WINDOWS),
                         weekend=pl.col("date").dt.weekday() >= 6,
                         min_night=pl.col("min_night").fill_null(0.0)))
    occupied_meters = day.filter(pl.col("total") > OCCUPIED).select("meter_id").unique()
    return day.join(occupied_meters, on="meter_id", how="semi").sort("meter_id", "date")


def _one_sided_z(day, cols, min_spread, log_scale):
    """z_<col> = (v - normal) / spread, clipped at 0. Normal and spread come from the meter's occupied
    days, per weekday/weekend when there are enough days, otherwise from all its occupied days."""
    occ = day.filter(pl.col("total") > OCCUPIED)
    for c in cols:
        v = (pl.col(c) / FLOOR).arcsinh() if log_scale else pl.col(c)
        day = day.with_columns(v.alias("_v"))
        occ = occ.with_columns(v.alias("_v"))
        med, mad = None, None
        for keys, min_n in [(["meter_id", "weekend"], MIN_GROUP_DAYS), (["meter_id"], 1)]:
            k = len(keys)
            st = (occ.group_by(keys).agg(**{f"_m{k}": pl.col("_v").median(),
                                           f"_d{k}": (pl.col("_v") - pl.col("_v").median()).abs().median(),
                                           f"_n{k}": pl.len()})
                  .filter(pl.col(f"_n{k}") >= min_n))
            day = day.join(st, on=keys, how="left")
            med = pl.col(f"_m{k}") if med is None else pl.coalesce(med, pl.col(f"_m{k}"))
            mad = pl.col(f"_d{k}") if mad is None else pl.coalesce(mad, pl.col(f"_d{k}"))
        z = ((pl.col("_v") - med) / pl.max_horizontal(1.4826 * mad, pl.lit(min_spread))).clip(lower_bound=0)
        day = day.with_columns(z.fill_null(0.0).alias(f"z_{c}"))
        day = day.drop([x for x in day.columns if x.startswith(("_m", "_d", "_n", "_v"))])
    return day


def _trailing_mean(c, n):
    """Mean of column c over this day and the n-1 days before it (per meter, by row; rows are sorted)."""
    cs = pl.col(c).cum_sum().over("meter_id")
    prev = pl.col(c).cum_sum().shift(n).over("meter_id").fill_null(0.0)
    count = (pl.int_range(pl.len()).over("meter_id") + 1).clip(upper_bound=n)
    return (cs - prev) / count


def build_features(hourly_lf):
    """Meter-day table with every model's features. Returns (day, {model name: feature columns})."""
    day = _meter_days(hourly_lf)

    # volumes: four windows, day total, night minimum
    day = _one_sided_z(day, WINDOWS + ["total", "min_night"], MIN_SPREAD, log_scale=True)
    # window shares of the day (negatives counted as 0)
    pos = pl.max_horizontal(pl.sum_horizontal([pl.col(w).clip(lower_bound=0) for w in WINDOWS]), pl.lit(FLOOR))
    day = day.with_columns([(pl.col(w).clip(lower_bound=0) / pos).alias(f"s_{w}") for w in WINDOWS])
    day = _one_sided_z(day, [f"s_{w}" for w in WINDOWS], SHARE_MIN_SPREAD, log_scale=False)

    day = day.with_columns(
        max_z=pl.max_horizontal([f"z_{w}" for w in WINDOWS]),
        roll_daily=_trailing_mean("z_total", ROLL_DAYS),
        roll_night=_trailing_mean("z_min_night", ROLL_DAYS),
    )
    models = {
        "windows": [f"z_s_{w}" for w in WINDOWS],
        "summary": ["max_z", "z_total"],
        "leak": ["z_min_night", "roll_daily", "roll_night"],
    }
    return day, models


def score_days(hourly_lf: pl.LazyFrame, top_frac: float = TOP_FRAC) -> pl.DataFrame:
    day, models = build_features(hourly_lf)
    n = day.height
    for name, cols in models.items():
        X = np.nan_to_num(day.select(cols).to_numpy().astype(np.float32))
        forest = IsolationForest(n_estimators=N_TREES, max_samples=min(MAX_SAMPLES, n),
                                 random_state=SEED, n_jobs=-1).fit(X)
        s = -forest.score_samples(X)
        day = day.with_columns(pl.Series(f"score_{name}", s),
                               pl.Series(f"pct_{name}", rankdata(s) / n))

    # average of the three percentiles; the summary model's most extreme days rank above every average
    avg = day.select(pl.mean_horizontal([f"pct_{m}" for m in MODEL_NAMES])).to_series().to_numpy()
    summ = day["pct_summary"].to_numpy()
    raw = np.where(summ > 1 - OVERRIDE_FRAC, 1 + summ, avg)
    day = day.with_columns(combined=pl.Series(rankdata(raw) / n))
    for name in MODEL_NAMES + ["combined"]:
        col = "combined" if name == "combined" else f"pct_{name}"
        cut = day[col].quantile(1 - top_frac)
        day = day.with_columns((pl.col(col) > cut).alias(f"flag_{name}"))

    return day.select("meter_id", "date",
                      *[f"score_{m}" for m in MODEL_NAMES], *[f"pct_{m}" for m in MODEL_NAMES],
                      "combined", *[f"flag_{m}" for m in MODEL_NAMES], "flag_combined")