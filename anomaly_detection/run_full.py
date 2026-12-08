"""
run_full.py - step 4: score the models on the full data for every injection run, then build the
false-alarm table.

Before running: for each seed, run inject.py and make_sample.py (FULL = True) with that SEED, so this folder
holds sample_hourly_full_seed<SEED>.parquet and sample_labels_full_seed<SEED>.csv.
A seed whose files are missing is skipped.

Writes: everything evaluate.py writes, for every model and seed, plus eval_results/false_positives.csv.
Time and memory: about 5 minutes per model and seed on a laptop, at most ~5 GB of memory.

Usage: python run_full.py

AI disclosure: this script was written with help from Claude (Anthropic).
"""
import time

import evaluate
import false_positives

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
SEEDS = [7, 42]
DETECTORS = ["IF3"]        # add "custom_rules", "IF1", "IF2" to repeat the model comparison if interested 

if __name__ == "__main__":
    t0 = time.time()
    for seed in SEEDS:
        hourly, labels = evaluate.sample_files(seed, full=True)
        if not (evaluate.HERE / hourly).exists():
            print(f"Skipping seed {seed}: {hourly} not found in {evaluate.HERE}")
            continue
        for detector in DETECTORS:
            print(f"\n######## seed {seed}: {detector} ########")
            evaluate.evaluate(detector, seed, full=True)
    false_positives.main()
    print(f"\nFinished in {(time.time() - t0) / 60:.0f} min. Results in {evaluate.OUT_DIR}")
