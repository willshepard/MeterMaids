"""
run_compression.py - what does PAA compression cost IF3?

For each development sample (seed 7 and seed 42) scores the model on the hourly data as it is and on 6-,
12- and 24-hour PAA versions of it (segments start at local midnight; every hour gets its segment's
average). Each run goes through evaluate.py (top 0.1% flagged, confirmed check, experiments.csv), so the
numbers compare directly with the hourly results.

Before running: make_sample.py with FULL = False for each seed (sample_hourly_seed<SEED>.parquet).
Writes (to eval_results/compression_sample_seed<SEED>/):
    compression_caught.csv   anomalies caught at the top 0.1% per model x compression x anomaly type
    compression.png          caught vs compression, overall and per anomaly type
Usage: python run_compression.py      (4 runs per sample; a few minutes)

AI disclosure: this script was written with help from Claude (Anthropic).
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

import evaluate

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
SEEDS = [7, 42]                               # development samples (make_sample.py with FULL = False)
DETECTORS = ["IF3"]                           # add "IF1", "IF2" or "custom_rules" to compare
COMPRESSIONS = [None, 6, 12, 24]              # None = hourly data, no compression
CAUGHT_COL = "caught_top_0.001"

NAVY, MID, LIGHT, SAND, CREAM, FLAG = "#1f4e79", "#3d7ea6", "#a9d6e5", "#f8e6ce", "#fff7ea", "#d1495b"
COLORS = {"IF3": NAVY, "IF2": MID, "IF1": "#c9b79c"}
TYPE_NAMES = {"slow_leak": "Slow leaks", "growing_leak": "Growing leaks", "burst": "Bursts"}
plt.rcParams.update({
    "figure.facecolor": CREAM, "axes.facecolor": CREAM, "savefig.facecolor": CREAM,
    "axes.edgecolor": MID, "axes.labelcolor": NAVY, "text.color": NAVY, "xtick.color": NAVY,
    "ytick.color": NAVY, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "font.size": 11,
})

def comp_label(c):
    return "hourly (none)" if c is None else f"PAA {c} h"


def draw_chart(sample):
    """Draw compression.png from the saved compression_caught.csv (can be rerun on its own)."""
    out_dir = evaluate.OUT_DIR / f"compression_{sample}"
    order = {comp_label(c): i for i, c in enumerate(COMPRESSIONS)}
    table = (pl.read_csv(out_dir / "compression_caught.csv")
             .with_columns(order=pl.col("compression").replace_strict(order)))

    # ---- chart: overall + one panel per anomaly type ----
    totals = table.group_by("detector", "compression", "order").agg(pl.col("caught").sum(), pl.col("anomalies").sum())
    n_all = int(totals["anomalies"].max())
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.3, 1, 1, 1]})
    xs = list(range(len(COMPRESSIONS)))
    for ax, (title, frame, n) in zip(axes, [("All anomalies", totals, n_all)] + [
            (TYPE_NAMES[t], table.filter(pl.col("anomaly_type") == t),
             int(table.filter(pl.col("anomaly_type") == t)["anomalies"].max())) for t in TYPE_NAMES]):
        for label in DETECTORS:
            sub = frame.filter(pl.col("detector") == label).sort("order")
            ax.plot(sub["order"].to_list(), sub["caught"].to_list(), marker="o", lw=2.4 if label == "IF3" else 1.6,
                    color=COLORS.get(label, MID), label=label)
            if label == "IF3":
                for xo, v in zip(sub["order"].to_list(), sub["caught"].to_list()):
                    ax.annotate(str(v), (xo, v), textcoords="offset points", xytext=(0, 7), ha="center",
                                fontsize=9, color=NAVY)
        ax.set_xticks(xs, ["hourly" if c is None else f"{c} h" for c in COMPRESSIONS])
        ax.set_title(f"{title} (of {n})", loc="left", fontsize=11, fontweight="bold", color=NAVY)
        ax.set_ylim(0, max(frame["caught"].max(), 1) * 1.2)       # headroom for the value labels
        ax.grid(axis="y", color=LIGHT, lw=0.5)
        ax.set_xlabel("PAA segment length")
    axes[0].set_ylabel("anomalies caught at the top 0.1%")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.94),
               ncol=len(DETECTORS), fontsize=9.5)
    if3 = totals.filter(pl.col("detector") == "IF3").sort("order")["caught"].to_list()
    fig.suptitle(f"What compression costs: IF3 catches {if3[0]} on hourly data, "
                 f"{', '.join(f'{v} at {c} h' for v, c in zip(if3[1:], COMPRESSIONS[1:]))}",
                 x=0.01, ha="left", fontweight="bold", fontsize=13, color=NAVY)
    fig.text(0.01, 0.01, f"{sample}; flags at the top 0.1% of meter-days; PAA segments start at local midnight",
             fontsize=9, color=MID)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(out_dir / "compression.png", dpi=200)
    plt.close(fig)

    return totals


def run_sample(seed):
    sample = f"sample_seed{seed}"
    rows = []
    for label in DETECTORS:
        for comp in COMPRESSIONS:
            print(f"\n######## {sample}: {label}, {comp_label(comp)} ########")
            run_name = evaluate.evaluate(label, seed, full=False, compress_hours=comp)
            caught = pl.read_csv(evaluate.OUT_DIR / f"caught_{run_name}.csv")
            for t, g in caught.group_by("anomaly_type"):
                rows.append({"detector": label, "compression": comp_label(comp), "order": COMPRESSIONS.index(comp),
                             "anomaly_type": t[0], "anomalies": g.height, "caught": int(g[CAUGHT_COL].sum())})
    table = pl.DataFrame(rows).sort("detector", "order", "anomaly_type")
    out_dir = evaluate.OUT_DIR / f"compression_{sample}"
    out_dir.mkdir(exist_ok=True)
    table.drop("order").write_csv(out_dir / "compression_caught.csv")
    totals = draw_chart(sample)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    print(f"\n=== {sample}: anomalies caught at the top 0.1% ===")
    print(totals.sort("detector", "order").pivot(on="compression", index="detector", values="caught"))
    print(f"Results in {out_dir}")


if __name__ == "__main__":
    t0 = time.time()
    for seed in SEEDS:
        if not (evaluate.HERE / evaluate.sample_files(seed, full=False)[0]).exists():
            print(f"\nSkipping seed {seed}: no development sample in {evaluate.HERE}")
            continue
        run_sample(seed)
    print(f"\nAll done in {time.time() - t0:.0f} s.")
