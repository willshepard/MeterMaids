"""
false_positives.py - one false-alarm table for every saved run, without rerunning any model.

Reads every eval_results/scores_<run>.parquet written by evaluate.py and, at the top 0.1% of meter-days,
works out:
    fpr_days               flagged normal days / all normal (non-anomaly) meter-days
    clean_fpr_days         the same, on clean meters only (meters with no injected anomaly)
    alerts_per_meter_year  alerts on clean meters per meter per year (flagged days in a row = 1 alert)
    clean_meters_flagged   share of clean meters with at least one flag
    precision              share of flagged days that are injected anomaly days

Read with care:
  - Clean meters may hold real, un-injected leaks, so every number here is an upper bound on the true
    false-alarm rate.
  - fpr_days is about 0.1% for every model by design (the budget is fixed); what changes between models
    is precision and how the alerts spread across meters.
  - Precision depends on how common anomalies are: about 40% of development-sample meters have one,
    against 15% in the full data, so sample precision is higher.

Writes eval_results/false_positives.csv (overwritten each time).
Usage: python false_positives.py     (run_full.py also runs it)

AI disclosure: this script was written with help from Claude (Anthropic).
"""
import polars as pl

import evaluate


def main():
    rows = []
    for path in sorted(evaluate.OUT_DIR.glob("scores_*.parquet")):
        run = path.stem.removeprefix("scores_")                    # e.g. IF3_sample_full_seed7
        sample = run[run.index("sample"):]                         # e.g. sample_full_seed7
        labels_path = evaluate.HERE / (sample.replace("sample", "sample_labels", 1) + ".csv")
        if not labels_path.exists():
            print(f"skip {run}: {labels_path.name} not found")
            continue
        anomalous = pl.read_csv(labels_path)["meter_id"].unique()
        day = pl.read_parquet(path)
        meters = day["meter_id"].unique()
        clean = meters.filter(~meters.is_in(anomalous.implode()))
        flagged_clean = day.filter(pl.col("meter_id").is_in(clean.implode()) & pl.col(f"flag_{evaluate.TOP_FRAC:g}"))
        rows.append({"sample": sample, "run": run.removesuffix(f"_{sample}"),
                     **evaluate.fp_metrics(day, clean),
                     "clean_meters_flagged": round(flagged_clean["meter_id"].n_unique() / max(clean.len(), 1), 3)})
    if not rows:
        print("No scores files found in eval_results/.")
        return
    table = pl.DataFrame(rows)
    table.write_csv(evaluate.OUT_DIR / "false_positives.csv")
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    print(f"False positives at the top {100 * evaluate.TOP_FRAC:g}% of meter-days (upper bounds; see notes at top):")
    print(table)
    print(f"Saved to {evaluate.OUT_DIR / 'false_positives.csv'}")


if __name__ == "__main__":
    main()
