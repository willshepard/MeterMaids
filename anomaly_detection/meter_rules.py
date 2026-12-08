"""
meter_rules.py - the per-meter record features used by IF3, and the custom rules model built on them.

Not run on its own: evaluate.py uses score_days() (DETECTOR = "custom_rules") and if_model_3.py uses
record_ratios() as its features.

THE IDEA
    A leak shows up as a meter breaking its OWN record: more nights in a row without a zero-flow hour, or
    more hours of nonstop flow, than anything in its recent past. A burst shows up as an hour bigger than
    the meter's recent biggest hour. Comparing a meter only with itself keeps the few very high-use meters
    from taking the whole flag budget (they rarely beat their own records).

THREE RECORD RATIOS (> 1 = a new record for that meter)
    nozero   current run of nights (00-06 local) without a zero-flow hour
             / longest such run in the PAST_DAYS before this run started
             (only for meters that hit zero on at least ZERO_SHARE of their past nights; others get 0)
    nonstop  hours of nonstop flow (every hour > 0) at the end of the day
             / longest nonstop run in the PAST_DAYS before this run started (at least MIN_RUN_HOURS)
    burst    biggest hour of the day / biggest hour in the PAST_DAYS before it (at least MIN_HOUR_M3)
    "Before this run started" matters: a leak that has run for a week must not become its own past.
    A meter-day needs MIN_HISTORY_DAYS of past days before it is scored; earlier days get 0, so anomalies
    in the first month of the data cannot be caught.

CUSTOM RULES MODEL (score_days)
    Consecutive record days of one rule on one meter are one episode; only its strongest day keeps its
    ratio (the others get 1), so a long leak uses one flag, not twenty. Each rule's score becomes a
    percentile over all meter-days, and the day's score is the highest of the three.

AI disclosure: this script was written with help from Claude (Anthropic).
"""
import polars as pl

TZ = "America/Chicago"
PAST_DAYS = 60            # how far back "the meter's own past" goes
MIN_HISTORY_DAYS = 30     # days of past needed before a day is scored
ZERO_SHARE = 0.5          # nozero rule only for meters that hit zero on >= half their past nights
MIN_NIGHTS = 2            # nozero: past record counted as at least this many nights
MIN_RUN_HOURS = 6         # nonstop: past record counted as at least this many hours
MIN_HOUR_M3 = 0.001       # burst: past biggest hour counted as at least 1 litre
RULES = ["nozero", "nonstop", "burst"]
CHUNK_METERS = 1000        # meters loaded at a time (keeps memory low on the full data; results are identical)


def _past_max(col):
    """Largest value of col over the PAST_DAYS rows before this one (per meter; rows = days, sorted)."""
    return (pl.col(col).shift(1)
            .rolling_max(PAST_DAYS, min_samples=MIN_HISTORY_DAYS).over("meter_id"))


def daily_features(hourly_lf):
    """One row per meter-day: zero-flow night, biggest hour, nonstop run at the end of the day, run start.
    Every feature looks only at one meter's own hours, so the meters are processed CHUNK_METERS at a
    time and the daily rows stacked (the hourly data is never all in memory at once)."""
    meters = hourly_lf.select("meter_id").unique().collect(engine="streaming")["meter_id"].sort()
    parts = [_daily_features_chunk(hourly_lf.filter(pl.col("meter_id").is_in(meters[i:i + CHUNK_METERS].implode())))
             for i in range(0, meters.len(), CHUNK_METERS)]
    return pl.concat(parts).sort("meter_id", "date")


def _daily_features_chunk(hourly_lf):
    """daily_features for one chunk of meters."""
    ts = pl.col("timestamp_utc")
    if hourly_lf.collect_schema()["timestamp_utc"].time_zone is None:
        ts = ts.dt.replace_time_zone("UTC")
    h = (hourly_lf.select("meter_id", ts.alias("timestamp_utc"), "usage_m3")
         .sort("meter_id", "timestamp_utc")
         .with_columns(local=pl.col("timestamp_utc").dt.convert_time_zone(TZ))
         .with_columns(date=pl.col("local").dt.date(), hour=pl.col("local").dt.hour())
         .collect())
    # nonstop runs: a missing hour or an hour with flow <= 0 ends a run
    gap = (pl.col("timestamp_utc").diff().over("meter_id") != pl.duration(hours=1)).fill_null(True)
    pos = (pl.col("usage_m3") > 0).fill_null(False)
    h = (h.with_columns(pos=pos, run_id=(gap | (pos != pos.shift(1).over("meter_id")).fill_null(True))
                        .cum_sum().over("meter_id"))
         .with_columns(run_hours=pl.when("pos").then(pl.int_range(pl.len()).over("meter_id", "run_id") + 1)
                                   .otherwise(0),
                       run_start=pl.col("date").min().over("meter_id", "run_id")))
    night = (pl.col("hour") < 6) & pl.col("usage_m3").is_not_null()
    return (h.group_by("meter_id", "date").agg(
                has_night=night.any(),
                zero_night=(night & (pl.col("usage_m3") <= 0)).any(),
                max_hour=pl.col("usage_m3").max(),
                day_max_run=pl.col("run_hours").max(),
                run_end=pl.col("run_hours").last(),          # nonstop hours still running at day's end
                run_start=pl.col("run_start").last())
            .sort("meter_id", "date"))


def _episode_peaks(d, r):
    """Within each run of consecutive record days (ratio > 1), keep the ratio only on the strongest day."""
    ratio = pl.col(f"r_{r}")
    rec = ratio > 1
    d = d.with_columns(_ep=(rec != rec.shift(1).over("meter_id")).fill_null(True).cum_sum().over("meter_id"))
    d = d.with_columns(_peak=ratio == ratio.max().over("meter_id", "_ep"))
    d = d.with_columns(_first=pl.col("_peak") & (pl.col("_peak").cast(pl.Int32).cum_sum().over("meter_id", "_ep") == 1))
    return (d.with_columns(pl.when(rec & ~pl.col("_first")).then(1.0).otherwise(ratio).alias(f"s_{r}"))
            .drop("_ep", "_peak", "_first"))


def record_ratios(hourly_lf):
    """One row per meter-day with the three record ratios r_nozero, r_nonstop, r_burst
    (also the features of if_model_3.py)."""
    d = daily_features(hourly_lf)

    # nights-without-zero streak: resets on every zero night
    block = pl.col("zero_night").cast(pl.Int32).cum_sum().over("meter_id")
    d = d.with_columns(block=block).with_columns(
        streak=(pl.col("has_night") & ~pl.col("zero_night")).cast(pl.Int32).cum_sum().over("meter_id", "block"))
    d = d.with_columns(
        streak_start=pl.col("date").filter(pl.col("streak") >= 1).min().over("meter_id", "block"),
        past_streak=_past_max("streak"),
        past_zero_share=(pl.col("zero_night").cast(pl.Float64).shift(1)
                         .rolling_mean(PAST_DAYS, min_samples=MIN_HISTORY_DAYS).over("meter_id")),
        past_run=_past_max("day_max_run"),
        past_hour=_past_max("max_hour"))

    # the past as it was on the day the current streak / run STARTED
    at = d.select("meter_id", "date", "past_streak", "past_zero_share", "past_run")
    d = (d.join(at.rename({"date": "streak_start", "past_streak": "base_streak",
                           "past_zero_share": "base_zero_share"}).drop("past_run"),
                on=["meter_id", "streak_start"], how="left")
         .join(at.select("meter_id", pl.col("date").alias("run_start"), pl.col("past_run").alias("base_run")),
               on=["meter_id", "run_start"], how="left"))

    return d.with_columns(
        r_nozero=pl.when((pl.col("streak") >= 1) & (pl.col("base_zero_share") >= ZERO_SHARE))
                   .then(pl.col("streak") / pl.max_horizontal("base_streak", pl.lit(MIN_NIGHTS))).otherwise(0.0),
        r_nonstop=pl.when(pl.col("run_end") > 0)
                    .then(pl.col("run_end") / pl.max_horizontal("base_run", pl.lit(MIN_RUN_HOURS))).otherwise(0.0),
        r_burst=pl.when(pl.col("past_hour").is_not_null())
                  .then(pl.col("max_hour") / pl.max_horizontal("past_hour", pl.lit(MIN_HOUR_M3))).otherwise(0.0),
    ).with_columns([pl.col(f"r_{r}").fill_null(0.0).fill_nan(0.0) for r in RULES])


def score_days(hourly_lf):
    """Custom rules score: meter_id, date, score (the highest rule percentile), the rule behind it, and each
    rule's ratio and percentile (evaluate.py ranks the score and flags the top 0.1%)."""
    d = record_ratios(hourly_lf)
    for r in RULES:
        d = _episode_peaks(d, r)
    n = d.height
    d = d.with_columns([(pl.col(f"s_{r}").rank("average") / n).alias(f"pct_{r}") for r in RULES])
    d = d.with_columns(score=pl.max_horizontal([f"pct_{r}" for r in RULES]),
                       rule=pl.concat_list([f"pct_{r}" for r in RULES]).list.arg_max()
                            .replace_strict(dict(enumerate(RULES)), return_dtype=pl.Utf8))
    return d.select("meter_id", "date", "score", "rule",
                    *[f"r_{r}" for r in RULES], *[f"pct_{r}" for r in RULES])
