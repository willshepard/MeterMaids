"""
evaluate.py - step 3: score one model on one data set, the same way for every model.

A model returns one score per meter-day (higher = more anomalous). This script flags the top 0.1% of
meter-days (the same budget for every model) and reports which injected anomalies were caught.

CONFIRMED CHECK
    The model also runs on the ORIGINAL data (usage_m3 - injected_m3: the same meters with the anomalies
    taken out). An anomaly counts as "confirmed" (caught_twin_*) only if one of its days is flagged with
    the anomaly and NOT flagged without it, so a meter's own real oddities do not count as catches.

COMPLETE DAYS
    Only complete days are scored (each local 6-hour window has 20-28 fifteen-minute reads), so every
    model is scored on the same days. This also drops the partial last day of the data.

Inputs (in this folder, from make_sample.py)
    sample_hourly[_full]_seed<SEED>.parquet and sample_labels[_full]_seed<SEED>.csv
Outputs (in eval_results/; <run> = <model>_sample[_full]_seed<SEED>, e.g. IF3_sample_full_seed7)
    caught_<run>.csv           one row per anomaly: caught at each threshold, confirmed, chance
    metrics_by_type_<run>.csv  caught vs chance per anomaly type x size
    scores_<run>.parquet       every scored meter-day: score, percentile, flags, anomaly id
    experiments.csv            one row added per run with the headline numbers (see the summary printed)

Columns in experiments.csv
    caught_top_X / chance_top_X   anomalies with at least one day in the top X / expected by chance
    caught_twin_top_X             the same, confirmed only
    fpr_days, clean_fpr_days      flagged normal days / all normal days (all meters / clean meters only)
    alerts_per_meter_year         alerts on clean meters per meter per year (flagged days in a row = 1)
    precision                     share of flagged days that are injected anomaly days
    (clean meters may hold real, un-injected leaks, so the false-alarm numbers are upper bounds)

Usage: python evaluate.py     (run_full.py runs it for every seed)

AI disclosure: this script was written with help from Claude (Anthropic).
"""
from datetime import date, datetime
from pathlib import Path
import importlib
import sys
import time

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
DETECTOR = "IF3"           # "IF3" (final), "custom_rules", or the earlier "IF1" / "IF2" (archive/)
SEED = 7                   # injection run: 7 or 42
FULL = True                # True = full data, False = the small development sample

HERE = Path(__file__).resolve().parent     # data files sit next to this script
OUT_DIR = HERE / "eval_results"            # results go here (created if missing)
MODULES = {"IF3": "if_model_3", "custom_rules": "meter_rules",       # model file behind each name
           "IF1": "archive.if_baseline", "IF2": "archive.if_model_2"}

TZ = "America/Chicago"
TOP_FRAC = 0.001                               # flag budget: top 0.1% of meter-days
EVAL_FRACS = [TOP_FRAC, 0.005, 0.01, 0.05]
EVENT_DATES = [date(2024, 1, 16), date(2024, 1, 17), date(2024, 1, 18),   # January freeze
               date(2024, 7, 8), date(2024, 7, 9)]                        # Hurricane Beryl


def run_model(name, hourly_lf):
    """meter_id, date, score from the model called <name>."""
    scores = importlib.import_module(MODULES[name]).score_days(hourly_lf)
    return scores.select("meter_id", "date", pl.col("combined" if name in ("IF1", "IF2") else "score").alias("score"))


def sample_files(seed, full):
    part = "_full" if full else ""
    return f"sample_hourly{part}_seed{seed}.parquet", f"sample_labels{part}_seed{seed}.csv"


def flag(scores):
    """Percentile of each meter-day's score (ties share a rank) and flags at each EVAL_FRAC."""
    n = scores.height
    out = scores.with_columns(pct=pl.col("score").rank("average") / n)
    return out.with_columns([(pl.col("pct") > 1 - f).alias(f"flag_{f:g}") for f in EVAL_FRACS])


def fp_metrics(day, clean_meters, frac=None):
    """False-positive numbers at one threshold. day = scored meter-days with flag_<frac> and is_anomaly.

    Clean meters may hold real, un-injected leaks, so these are upper bounds on the true false-alarm rate.
    """
    frac = TOP_FRAC if frac is None else frac
    fl = pl.col(f"flag_{frac:g}")
    normal = day.filter(~pl.col("is_anomaly"))
    clean = day.filter(pl.col("meter_id").is_in(pl.Series(clean_meters).implode())).sort("meter_id", "date")
    # an alert = a run of flagged days in a row on one meter
    alerts = (clean.filter(fl)
              .with_columns(gap=(pl.col("date").diff().over("meter_id").dt.total_days() != 1).fill_null(True))
              ["gap"].sum())
    flagged = day.filter(fl)
    return {
        "fpr_days": round(normal.filter(fl).height / max(normal.height, 1), 5),
        "clean_fpr_days": round(clean.filter(fl).height / max(clean.height, 1), 5),
        "alerts_per_meter_year": round(alerts / max(clean.height, 1) * 365, 3),
        "precision": round(flagged.filter("is_anomaly").height / max(flagged.height, 1), 3),
    }


def paa(hourly_lf, hours):
    """PAA compression: segments of `hours` starting at local (Galveston) midnight; every hour that has
    data gets its segment's average usage (hours with no data stay empty)."""
    seg = (pl.col("timestamp_utc").dt.convert_time_zone(TZ).dt.replace_time_zone(None)
           .dt.truncate(f"{hours}h"))
    return (hourly_lf.with_columns(seg.alias("_seg"))
            .with_columns(pl.when(pl.col("usage_m3").is_not_null())
                            .then(pl.col("usage_m3").mean().over("meter_id", "_seg")).alias("usage_m3"))
            .drop("_seg"))


def evaluate(detector=DETECTOR, seed=SEED, full=FULL, compress_hours=None):
    """Run one model on one data set, write its result files, log it in experiments.csv.
    compress_hours: None = hourly data as it is; 6, 12 or 24 = PAA-compress it first (the data with and
    without the anomalies alike). Returns the run name, e.g. "IF3_sample_full_seed7"."""
    # ---------------------------------------------------------------------------
    # DATA: the data set, the same data without the anomalies, and the truth per meter-day
    # ---------------------------------------------------------------------------
    sample_hourly, sample_labels = sample_files(seed, full)
    for name in (sample_hourly, sample_labels):
        if not (HERE / name).exists():
            sys.exit(f"Missing {HERE / name} (run make_sample.py with SEED = {seed}, FULL = {full})")
    if detector not in MODULES:
        sys.exit(f"detector must be one of {list(MODULES)}")
    sample_name = Path(sample_hourly).stem.replace("sample_hourly", "sample")
    OUT_DIR.mkdir(exist_ok=True)

    raw = pl.scan_parquet(HERE / sample_hourly)
    if "injected_m3" not in raw.collect_schema().names():
        sys.exit(f"{sample_hourly} has no injected_m3 column, so the twin run is not possible.")
    ts = pl.col("timestamp_utc")
    if raw.collect_schema()["timestamp_utc"].time_zone is None:
        ts = ts.dt.replace_time_zone("UTC")
    hourly = raw.with_columns(ts.alias("timestamp_utc")).select(
        "meter_id", "timestamp_utc", "usage_m3", "n_reads", "injected_m3",
        pl.col("anomaly_id").cast(pl.Int64))
    injected_lf = hourly.select("meter_id", "timestamp_utc", "usage_m3", "n_reads")
    original_lf = hourly.select("meter_id", "timestamp_utc",
                                (pl.col("usage_m3") - pl.col("injected_m3").fill_null(0.0)).alias("usage_m3"), "n_reads")
    if compress_hours:
        injected_lf, original_lf = paa(injected_lf, compress_hours), paa(original_lf, compress_hours)

    labels = pl.read_csv(HERE / sample_labels).with_columns(pl.col("anomaly_id").cast(pl.Int64)).select(
        "anomaly_id", "meter_id", "anomaly_type", "size", "duration_hours")
    truth = (hourly.filter(pl.col("anomaly_id").is_not_null())
             .with_columns(date=pl.col("timestamp_utc").dt.convert_time_zone(TZ).dt.date())
             .group_by("meter_id", "date").agg(anomaly_id=pl.col("anomaly_id").first())
             .collect())
    clean_meters = (hourly.select("meter_id").unique().collect()
                    .filter(~pl.col("meter_id").is_in(labels["meter_id"].implode()))["meter_id"])


    # ---------------------------------------------------------------------------
    # RUN THE MODEL (with the anomalies, then without them) and flag its top TOP_FRAC
    # ---------------------------------------------------------------------------
    # complete days only (each local 6-hour window has 20-28 fifteen-minute reads); see COMPLETE DAYS above
    loc = pl.col("timestamp_utc").dt.convert_time_zone(TZ)
    complete = (hourly.select("meter_id", "timestamp_utc", "n_reads")
                .with_columns(date=loc.dt.date(), win=loc.dt.hour() // 6)
                .group_by("meter_id", "date", "win").agg(reads=pl.col("n_reads").sum())
                .group_by("meter_id", "date").agg(ok=pl.col("reads").is_between(20, 28).all() & (pl.len() == 4))
                .filter("ok").select("meter_id", "date")
                .collect(engine="streaming"))

    t0 = time.time()
    print(f"Detector {detector} on {sample_hourly}" + (f", PAA {compress_hours} h" if compress_hours else ""))
    print(" - injected data ...", flush=True)
    day = flag(run_model(detector, injected_lf).join(complete, on=["meter_id", "date"], how="semi"))
    print(" - original data (anomalies removed) ...", flush=True)
    twin = (flag(run_model(detector, original_lf).join(complete, on=["meter_id", "date"], how="semi"))
            .select("meter_id", "date", *[pl.col(f"flag_{f:g}").alias(f"twin_{f:g}") for f in EVAL_FRACS]))
    runtime = time.time() - t0
    compression = f"paa{compress_hours}h" if compress_hours else ""
    run_name = "_".join(x for x in (detector, compression, sample_name) if x)

    day = (day.join(truth, on=["meter_id", "date"], how="left")
           .join(twin, on=["meter_id", "date"], how="left")
           .with_columns(is_anomaly=pl.col("anomaly_id").is_not_null(),
                         **{f"twin_{f:g}": pl.col(f"twin_{f:g}").fill_null(False) for f in EVAL_FRACS})
           .with_columns(**{f"new_{f:g}": pl.col(f"flag_{f:g}") & ~pl.col(f"twin_{f:g}") for f in EVAL_FRACS}))
    day.write_parquet(OUT_DIR / f"scores_{run_name}.parquet")
    n_days, y = day.height, day["is_anomaly"].to_numpy()


    # ---------------------------------------------------------------------------
    # PER ANOMALY: was it caught, and what would chance give
    # ---------------------------------------------------------------------------
    per_anom = (day.filter("is_anomaly").group_by("anomaly_id").agg(
                    scored_days=pl.len(), best_pct=pl.col("pct").max(),
                    *[pl.col(f"flag_{f:g}").any().alias(f"caught_top_{f:g}") for f in EVAL_FRACS],
                    *[pl.col(f"new_{f:g}").any().alias(f"caught_twin_top_{f:g}") for f in EVAL_FRACS]))
    caught = (labels.join(per_anom, on="anomaly_id", how="left")
              .with_columns(pl.col("scored_days").fill_null(0), pl.col("best_pct").fill_null(0.0),
                            pl.col("^caught_.*$").fill_null(False))
              .with_columns([(1 - (1 - f) ** pl.col("scored_days")).alias(f"chance_top_{f:g}") for f in EVAL_FRACS])
              .sort("anomaly_id"))
    caught.write_csv(OUT_DIR / f"caught_{run_name}.csv")

    SIZE_ORDER = {"small": 0, "medium": 1, "large": 2}
    by_type = (caught.group_by("anomaly_type", "size").agg(
                   anomalies=pl.len(), unscored=(pl.col("scored_days") == 0).sum(),
                   *[pl.col(f"caught_top_{f:g}").sum() for f in EVAL_FRACS],
                   *[pl.col(f"chance_top_{f:g}").sum().round(1) for f in EVAL_FRACS],
                   *[pl.col(f"caught_twin_top_{f:g}").sum() for f in EVAL_FRACS])
               .sort("anomaly_type", pl.col("size").replace_strict(SIZE_ORDER, default=9)))
    by_type.write_csv(OUT_DIR / f"metrics_by_type_{run_name}.csv")


    # ---------------------------------------------------------------------------
    # HEADLINE NUMBERS, clean-meter checks, experiment log
    # ---------------------------------------------------------------------------
    score = day["score"].to_numpy()
    fm = float(y.mean())
    flag_m = day["pct"].to_numpy() > 1 - fm
    clean_flags = day.filter(pl.col("meter_id").is_in(clean_meters.implode()) & pl.col(f"flag_{TOP_FRAC:g}"))
    per_meter = clean_flags.group_by("meter_id").len().sort("len", descending=True)
    all_flags = day.filter(pl.col(f"flag_{TOP_FRAC:g}"))

    row = {
        "when": datetime.now().strftime("%Y-%m-%d %H:%M"), "detector": detector,
        "compression": compression or "none",
        "sample": sample_hourly,
        "anomalies": caught.height, "meter_days": n_days, "anomalous_days": int(y.sum()),
        "auc": round(roc_auc_score(y, score), 3) if 0 < y.sum() < n_days else None,
        **{k: v for f in EVAL_FRACS for k, v in [
            (f"caught_top_{f:g}", int(caught[f"caught_top_{f:g}"].sum())),
            (f"chance_top_{f:g}", round(float(caught[f"chance_top_{f:g}"].sum()), 1)),
            (f"caught_twin_top_{f:g}", int(caught[f"caught_twin_top_{f:g}"].sum()))]},
        "matched_frac": round(fm, 4),
        "caught_matched": int((caught["best_pct"] > 1 - fm).sum()),
        "chance_matched": round(float((1 - (1 - fm) ** caught["scored_days"]).sum()), 1),
        "precision_matched": round(int((flag_m & y).sum()) / max(int(flag_m.sum()), 1), 3),
        "flagged_days": all_flags.height,
        "clean_flagged_days": clean_flags.height,
        "clean_meters_flagged_share": round(per_meter.height / max(clean_meters.len(), 1), 4),
        "clean_flags_top5_meters_share": round(per_meter["len"].head(5).sum() / max(clean_flags.height, 1), 3),
        "flags_on_event_dates": all_flags.filter(pl.col("date").is_in(EVENT_DATES)).height,
        **fp_metrics(day, clean_meters),
        "runtime_s": round(runtime),
    }
    log_path = OUT_DIR / "experiments.csv"
    log = pl.DataFrame([row])
    if log_path.exists():
        log = pl.concat([pl.read_csv(log_path, infer_schema_length=0), log.cast(pl.Utf8)], how="diagonal")
    log.write_csv(log_path)


    # ---------------------------------------------------------------------------
    # READABLE SUMMARY
    # ---------------------------------------------------------------------------
    pl.Config.set_tbl_rows(50)
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_width_chars(220)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    print(f"\n=== {run_name}: {caught.height} anomalies, {n_days:,} meter-days, "
          f"{int(y.sum()):,} anomalous days, AUC {row['auc']} ({runtime:.0f} s) ===")
    print("caught (chance) [confirmed] at each threshold:")
    for f in EVAL_FRACS:
        print(f"   top {100 * f:g}%: {row[f'caught_top_{f:g}']:>4} ({row[f'chance_top_{f:g}']:>6}) "
              f"[{row[f'caught_twin_top_{f:g}']:>4}]")
    print(f"   matched {100 * fm:.2f}%: {row['caught_matched']} ({row['chance_matched']}), "
          f"precision {row['precision_matched']}")
    print(f"\nclean meters at the top {100 * TOP_FRAC:g}%: {row['clean_flagged_days']} of {row['flagged_days']} flagged days, "
          f"{per_meter.height} of {clean_meters.len()} clean meters flagged, top 5 meters hold "
          f"{100 * row['clean_flags_top5_meters_share']:.0f}% of those flags; "
          f"{row['flags_on_event_dates']} flags on freeze/Beryl dates")
    print(f"false positives at the top {100 * TOP_FRAC:g}%: {100 * row['fpr_days']:.3f}% of normal days flagged "
          f"(clean meters {100 * row['clean_fpr_days']:.3f}%), {row['alerts_per_meter_year']} alerts per clean meter "
          f"per year, precision {row['precision']}")
    f1 = f"{TOP_FRAC:g}"
    print(f"\nby type x size, top {100 * TOP_FRAC:g}%:")
    print(by_type.select("anomaly_type", "size", "anomalies",
                         pl.format("{} ({})", f"caught_top_{f1}", f"chance_top_{f1}").alias("caught (chance)"),
                         pl.col(f"caught_twin_top_{f1}").alias("confirmed"),
                         pl.format("{} ({})", "caught_top_0.01", "chance_top_0.01").alias("top 1%: caught (chance)")))
    print(f"\nDone. Results in {OUT_DIR} (run logged in experiments.csv)")
    return run_name


if __name__ == "__main__":
    evaluate()
