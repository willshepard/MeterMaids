"""
if_model_3.py - IF3, the final model: an Isolation Forest on per-meter, past-only features.

Not run on its own: evaluate.py uses score_days() (DETECTOR = "IF3"). Needs meter_rules.py in the same
folder (it builds the features).

WHY
    The earlier models (IF1, IF2 in archive/) gave the forest features that a few very high-use meters
    dominate, so those meters took most of the flag budget. Here every feature says how unusual a day is
    FOR ITS OWN METER, compared only with that meter's past, and only on the "more than usual" side.

FEATURES (from meter_rules.record_ratios; 0 for days with less than 30 days of history)
    f_nozero   log(1 + nights without a zero-flow hour / the meter's past record)
    f_nonstop  log(1 + hours of nonstop flow / the meter's past record)
    f_burst    log(1 + biggest hour / the meter's past biggest hour)
    Past = the 60 days before the current run started. Within a run of record days (ratio > 1) only the
    strongest day keeps its ratio and the others get 1, so a weeks-long run on one meter does not fill
    the top of a feature with near-copies.

MODEL
    One Isolation Forest on the three features: 200 trees, 256 days per tree, seed 42. A day's score is the
    percentile of its anomaly score.

EPISODES
    Consecutive days of one meter in the top 1% (EPISODE_PCT) form one episode; only its strongest day
    keeps its score, the others drop just below the cut, so one long leak uses one flag.
    Both this step and the feature step above look at the whole run, so the flagged day is chosen
    after the fact (usually in the last days of a leak): IF3 reviews a period, it does not raise
    real-time alarms.

TRIED AND NOT USED (details in the final report)
    - every day keeping its ratio (no strongest-day step): far fewer anomalies caught
    - a time-of-day burst feature (biggest hour per 6-hour window vs the same window in the past), alone
      or in a separate burst forest: fewer anomalies caught and bursts still missed, because an injected
      burst is usually no bigger than the meter's own biggest hour of the past 60 days

AI disclosure: this script was written with help from Claude (Anthropic).
"""
import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest

import meter_rules

FEATURES = ["nozero", "nonstop", "burst"]
N_TREES, MAX_SAMPLES, SEED = 200, 256, 42
EPISODE_PCT = 0.99


def build_features(hourly_lf):
    """One row per meter-day with f_nozero, f_nonstop, f_burst."""
    d = meter_rules.record_ratios(hourly_lf)
    for r in FEATURES:
        d = meter_rules._episode_peaks(d, r)                 # adds s_<r>: only the strongest day of a run
    return d.with_columns([pl.col(f"s_{r}").log1p().alias(f"f_{r}") for r in FEATURES])


def _episode_peaks(d, col):
    """Within each run of consecutive days above EPISODE_PCT, keep col only on the strongest day."""
    high = pl.col(col) > EPISODE_PCT
    d = d.sort("meter_id", "date").with_columns(
        _ep=(high != high.shift(1).over("meter_id")).fill_null(True).cum_sum().over("meter_id"))
    d = d.with_columns(_peak=pl.col(col) == pl.col(col).max().over("meter_id", "_ep"))
    d = d.with_columns(_first=pl.col("_peak") & (pl.col("_peak").cast(pl.Int32).cum_sum().over("meter_id", "_ep") == 1))
    # other days drop just below the cut, keeping their order (no block of tied scores)
    return (d.with_columns(pl.when(high & ~pl.col("_first")).then(pl.col(col) * EPISODE_PCT).otherwise(pl.col(col)).alias(col))
            .drop("_ep", "_peak", "_first"))


def score_days(hourly_lf):
    """meter_id, date, score (higher = more anomalous)."""
    d = build_features(hourly_lf)
    X = np.nan_to_num(d.select([f"f_{r}" for r in FEATURES]).to_numpy().astype(np.float32))
    forest = IsolationForest(n_estimators=N_TREES, max_samples=min(MAX_SAMPLES, d.height),
                             random_state=SEED, n_jobs=-1).fit(X)
    d = d.with_columns(pl.Series("if_score", -forest.score_samples(X)))
    d = d.with_columns(score=pl.col("if_score").rank("average") / d.height)
    return _episode_peaks(d, "score").select("meter_id", "date", "score")
