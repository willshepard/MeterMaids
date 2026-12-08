"""
anomaly_detection_final_plots.py - final report figures for IF3.

Step 5 of the pipeline: makes four figures from saved results (no model is rerun):
    fig_detection_by_duration.png  share of anomalies caught by how long they last, per type
    fig_flow_strip.png             one dot per anomaly by its average extra flow, caught or missed
                                   (single seed only; pooled it would have thousands of dots)
    fig_heatmap.png                share of leaks caught by type, size and duration
    fig_time_to_detection.png      how far into each caught leak its flagged day was
plus detection_by_duration.csv and heatmap.csv with the numbers behind the two summary figures.

Settings: set SEED to the full-data run to plot, or POOLED = True to combine both runs (each bar or
cell is then total caught / total injected).

Inputs (from evaluate.py and make_sample.py), for each seed used:
    eval_results/caught_IF3_sample_full_seed<SEED>.csv      one row per injected anomaly, caught yes/no
    eval_results/scores_IF3_sample_full_seed<SEED>.parquet  every scored meter-day with its flags
    sample_labels_full_seed<SEED>.csv                       injection answer key (this folder)
Output: eval_results/final_plots_seed<SEED>/ or eval_results/final_plots_pooled/

Notes:
    - Caught = at least one flagged day inside the anomaly, flags at the top 0.1% of meter-days.
    - IF3 needs 30 days of history, so anomalies starting in January are left out of every figure
      except the strip plot.
    - IF3 scores the whole year at once and keeps only the strongest day of each run of high days, so
      the flagged day is chosen after the fact (usually the leak's last days). The time-to-detection
      figure shows where that day falls, not when a real-time alarm would go off.

Usage: python anomaly_detection_final_plots.py

AI disclosure: this script was written with help from Claude (Anthropic).
"""
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
SEED = 7                   # full-data run to plot: 7 or 42
POOLED = False             # True: combine seeds 7 and 42 instead (strip plot is skipped)
POOLED_SEEDS = [7, 42]

HERE = Path(__file__).resolve().parent     # label files sit next to this script
RESULTS_DIR = HERE / "eval_results"        # evaluate.py's results; figures are written here too
TZ = "America/Chicago"
HISTORY_DAYS = 30          # IF3 scores nothing in the first 30 days of 2024
TOO_EARLY = date(2024, 1, 1) + timedelta(days=HISTORY_DAYS)

NAVY, MID, LIGHT, CREAM, NIGHT = "#1f4e79", "#3d7ea6", "#a9d6e5", "#fff7ea", "#1d3156"
TYPES = ["slow_leak", "growing_leak", "burst"]
LEAKS = ["slow_leak", "growing_leak"]
SIZES = ["small", "medium", "large"]
NAMES = {"slow_leak": "Slow leak", "growing_leak": "Growing leak", "burst": "Burst"}
# duration bands (lower, upper exclusive, label): leaks in days, bursts in hours
BANDS = {"slow_leak": [(3, 5, "3–4"), (5, 7, "5–6"), (7, 10, "7–9"), (10, 14, "10–13"), (14, 18, "14–17"),
                       (18, 22, "18–21")],
         "growing_leak": [(7, 10, "7–9"), (10, 14, "10–13"), (14, 18, "14–17"), (18, 22, "18–21"),
                          (22, 29, "22–28")],
         "burst": [(h, h + 1, str(h)) for h in range(1, 7)]}
HEAT_COLS = ["3–4", "5–6", "7–9", "10–13", "14–17", "18–21", "22–28", "all"]

plt.rcParams.update({
    "figure.facecolor": CREAM, "axes.facecolor": CREAM, "savefig.facecolor": CREAM,
    "axes.edgecolor": MID, "axes.labelcolor": NAVY, "text.color": NAVY, "xtick.color": NAVY,
    "ytick.color": NAVY, "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "font.size": 13.5, "axes.labelsize": 15,
    "axes.titlesize": 15, "xtick.labelsize": 13.5, "ytick.labelsize": 13.5, "legend.fontsize": 13.5,
})
PCT_TICKS = ([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])


# ---------------------------------------------------------------------------
# data: one row per injected anomaly
# ---------------------------------------------------------------------------
def load(seed):
    name = f"sample_full_seed{seed}"
    labels_file = HERE / f"sample_labels_full_seed{seed}.csv"
    local = lambda c: pl.col(c).str.to_datetime(time_zone="UTC").dt.convert_time_zone(TZ).dt.date()
    labels = pl.read_csv(labels_file).select("anomaly_id", "magnitude_m3_per_hour",
                                             start=local("start_utc"), end=local("end_utc"))
    first_flag = (pl.scan_parquet(RESULTS_DIR / f"scores_IF3_{name}.parquet")
                  .filter(pl.col("flag_0.001") & pl.col("anomaly_id").is_not_null())
                  .group_by("anomaly_id").agg(flagged=pl.col("date").min()).collect())
    return (pl.read_csv(RESULTS_DIR / f"caught_IF3_{name}.csv")
            .select("anomaly_id", "anomaly_type", "size", "duration_hours",
                    caught=pl.col("caught_top_0.001").cast(pl.Boolean))
            .join(labels, on="anomaly_id")
            .join(first_flag, on="anomaly_id", how="left")
            .with_columns(
                days=pl.col("duration_hours") / 24,
                early=pl.col("start") < TOO_EARLY,
                # average extra flow in litres per hour (growing leaks ramp up from zero: half the peak)
                flow_lph=1000 * pl.when(pl.col("anomaly_type") == "growing_leak")
                .then(pl.col("magnitude_m3_per_hour") / 2).otherwise(pl.col("magnitude_m3_per_hour")),
                # flagged on day k of an n-day leak -> k/n of the leak had passed (last day = 100%)
                share_passed=(((pl.col("flagged") - pl.col("start")).dt.total_days() + 1)
                              / ((pl.col("end") - pl.col("start")).dt.total_days() + 1)).clip(0, 1)))


def wilson(k, n, z=1.96):
    """95% Wilson interval for k caught out of n."""
    p, den = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(mid - half, 0.0), min(mid + half, 1.0)


def finish(fig, title, note, out_dir, filename):
    fig.suptitle(f"IF3: {title}", x=0.01, ha="left", fontweight="bold", fontsize=17)
    fig.text(0.01, -0.02, f"{DESC}, flags at the top 0.1% of meter-days. {note}", fontsize=11.5,
             color=MID, ha="left", va="top")
    fig.savefig(out_dir / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"   wrote {filename}")


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def detection_by_duration(d, out_dir):
    d = d.filter(~pl.col("early"))
    rows = []
    for t in TYPES:
        length = pl.col("duration_hours") if t == "burst" else pl.col("days")
        for lo, hi, label in BANDS[t]:
            band = d.filter((pl.col("anomaly_type") == t) & (length >= lo) & (length < hi))
            k, n = int(band["caught"].sum()), band.height
            rows.append({"anomaly_type": t, "duration": label, "anomalies": n, "caught": k,
                         "share": k / n if n else 0.0, "ci": wilson(k, n) if n else (0.0, 0.0)})
    table = pl.DataFrame(rows)
    table.drop("ci").with_columns(pl.col("share").round(3)).write_csv(out_dir / "detection_by_duration.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": [6, 5, 4.2]})
    for ax, t in zip(axes, TYPES):
        sub = table.filter(pl.col("anomaly_type") == t)
        xs, share = np.arange(sub.height), sub["share"].to_numpy()
        ci = np.array(sub["ci"].to_list())
        err = [np.maximum(share - ci[:, 0], 0), np.maximum(ci[:, 1] - share, 0)]
        ax.bar(xs, share, 0.7, color=NAVY)
        ax.errorbar(xs, share, yerr=err, fmt="none", color=NIGHT, capsize=3, lw=1.2)
        if t == "burst":                                 # bars too short to read: print the share
            for x, p, top in zip(xs, share, share + err[1]):
                ax.text(x, top + 0.03, f"{100 * p:.0f}%", ha="center", fontsize=11.5)
        ax.set_xticks(xs, sub["duration"].to_list())
        ax.set_xlabel("duration (hours)" if t == "burst" else "duration (days)")
        ax.set_title(NAMES[t], loc="left")
        ax.set_ylim(0, 1.05)
        ax.set_yticks(*PCT_TICKS)
        ax.grid(axis="y", color=LIGHT, lw=0.6)
    axes[0].set_ylabel("share caught")
    finish(fig, "share of anomalies caught by how long they last",
           f"Anomalies starting in the first {HISTORY_DAYS} days left out. Error bars: 95% interval.",
           out_dir, "fig_detection_by_duration.png")


def flow_strip(d, out_dir):
    rows = [(t, s) for t in TYPES for s in SIZES]
    fig, ax = plt.subplots(figsize=(12, 6.4), layout="constrained")
    rng = np.random.default_rng(1)
    for i, (t, s) in enumerate(rows):
        sub = d.filter((pl.col("anomaly_type") == t) & (pl.col("size") == s))
        y = len(rows) - 1 - i
        c, x = sub["caught"].to_numpy(), sub["flow_lph"].to_numpy()
        jitter = y + rng.uniform(-0.22, 0.22, sub.height)
        ax.scatter(x[~c], jitter[~c], s=26, facecolors="none", edgecolors=MID, linewidths=0.9)
        ax.scatter(x[c], jitter[c], s=26, color=NAVY)
        ax.text(1.01, (y + 0.5) / len(rows), f"{c.sum()}/{len(c)}", transform=ax.transAxes,
                va="center", fontweight="bold")
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)), [f"{NAMES[t]}, {s}" for t, s in reversed(rows)])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1,000", "10,000"])
    ax.set_xlabel("average extra flow (litres per hour, log scale)")
    ax.grid(axis="x", color=LIGHT, lw=0.6)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=NAVY, markersize=9, label="caught"),
                       Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=MID,
                              markersize=9, label="missed")],
              loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    finish(fig, "how big was each anomaly, and was it caught?",
           "All injected anomalies. Right: caught / injected.", out_dir, "fig_flow_strip.png")


def heatmap(d, out_dir):
    d = d.filter(~pl.col("early"))
    rows = [(t, s) for t in LEAKS for s in SIZES]
    cells = []
    for t, s in rows:
        sub = d.filter((pl.col("anomaly_type") == t) & (pl.col("size") == s))
        for lo, hi, label in BANDS[t] + [(0, 999, "all")]:
            part = sub.filter((pl.col("days") >= lo) & (pl.col("days") < hi))
            cells.append({"type": t, "size": s, "duration_days": label, "anomalies": part.height,
                          "caught": int(part["caught"].sum()),
                          "pct": 100 * part["caught"].mean() if part.height else None})
    h = pl.DataFrame(cells)
    h.with_columns(pl.col("pct").round(1)).write_csv(out_dir / "heatmap.csv")

    grid = np.full((len(rows), len(HEAT_COLS)), np.nan)
    fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
    for r in h.iter_rows(named=True):
        i, j = rows.index((r["type"], r["size"])), HEAT_COLS.index(r["duration_days"])
        if r["pct"] is not None:
            grid[i, j] = r["pct"]
            ax.text(j, i, f"{r['caught']}/{r['anomalies']}\n{r['pct']:.0f}%", ha="center", va="center",
                    fontsize=13, color="white" if r["pct"] > 55 else NAVY,
                    fontweight="bold" if r["duration_days"] == "all" else "normal")
    ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("deck", [CREAM, LIGHT, MID, NAVY]),
              vmin=0, vmax=100, aspect="auto")
    for i, j in zip(*np.where(np.isnan(grid))):          # durations never injected for this type
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#ece6dc", edgecolor="#d9d0c2",
                                   hatch="//", lw=0))
        ax.text(j, i, "none\ninjected", ha="center", va="center", fontsize=11, color=MID)
    ax.set_xticks(range(len(HEAT_COLS)), [c if c == "all" else f"{c}\ndays" for c in HEAT_COLS])
    ax.set_yticks(range(len(rows)), [f"{NAMES[t]}, {s}" for t, s in rows])
    ax.axvline(len(HEAT_COLS) - 1.5, color=CREAM, lw=5)
    ax.axhline(2.5, color=CREAM, lw=5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    finish(fig, "share of leaks caught by type, size and duration",
           f"Leaks starting in the first {HISTORY_DAYS} days left out. Each cell: caught / injected.",
           out_dir, "fig_heatmap.png")


def time_to_detection(d, out_dir):
    caught = d.filter(~pl.col("early") & pl.col("flagged").is_not_null())
    edges = np.linspace(0, 1, 11)                          # 0-10%, ..., 90-100% of the leak passed
    centers = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.08)
    for ax, t in zip(axes, LEAKS):
        x = caught.filter(pl.col("anomaly_type") == t)["share_passed"].to_numpy()
        share = np.histogram(np.clip(x, 1e-9, 1), bins=edges)[0] / max(len(x), 1)
        ax.bar(centers, share, width=0.085, color=NAVY)
        for c, v in zip(centers, share):
            if v >= 0.005:
                ax.text(c, v + 0.015, f"{100 * v:.0f}%", ha="center", fontsize=11.5)
        ax.set_xticks(edges[::2], [f"{100 * e:.0f}%" for e in edges[::2]])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_yticks(*PCT_TICKS)
        ax.set_xlabel("share of the leak passed when flagged")
        ax.set_title(f"{NAMES[t]} ({len(x):,} caught)", loc="left")
        ax.grid(axis="y", color=LIGHT, lw=0.6)
    axes[0].set_ylabel("share of caught leaks")
    finish(fig, "how far into each leak was it flagged?",
           f"Leaks starting in the first {HISTORY_DAYS} days left out. 100% = flagged on the leak's last day.",
           out_dir, "fig_time_to_detection.png")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if POOLED:
        data = pl.concat([load(s) for s in POOLED_SEEDS])
        DESC = "Full data, seeds " + " and ".join(map(str, POOLED_SEEDS)) + " injections pooled"
        out_dir = RESULTS_DIR / "final_plots_pooled"
    else:
        data = load(SEED)
        DESC = f"Full data, seed-{SEED} injection"
        out_dir = RESULTS_DIR / f"final_plots_seed{SEED}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{DESC}: {data.height:,} anomalies, {int(data['caught'].sum()):,} caught -> {out_dir}")

    detection_by_duration(data, out_dir)
    if not POOLED:
        flow_strip(data, out_dir)
    heatmap(data, out_dir)
    time_to_detection(data, out_dir)
