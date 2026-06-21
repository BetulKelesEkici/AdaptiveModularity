"""Generate publication-quality figures from the experiment CSVs.

Addresses reviewer 5.4 (figures need larger scale, clearer annotation, variance,
and a clear analytical message). Each figure makes one point and shows seed
variance as shaded bands / error bars.

Usage: MPLBACKEND=Agg PYTHONPATH=. .venv/bin/python experiments/make_figures.py
"""

import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join("experiments", "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

ORDER = ["md_penalty", "disc_penalty", "disc_none", "disc_mask"]
LABELS = {
    "md_penalty": "MultiDiscrete + penalty (Setting II)",
    "disc_penalty": "Discrete + penalty",
    "disc_none": "Discrete + no penalty",
    "disc_mask": "Discrete + masking",
    "random": "Random agent",
    "greedy": "Greedy heuristic",
}
COLORS = {
    "md_penalty": "#888888",
    "disc_penalty": "#1f77b4",
    "disc_none": "#d62728",
    "disc_mask": "#2ca02c",
    "random": "#9467bd",
    "greedy": "#ff7f0e",
}


def _style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200,
        "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
        "legend.fontsize": 10, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _footnote(fig, note):
    if note:
        fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8, color="#555", style="italic")


def _agg_curve(df, ycol):
    df = df.sort_values(["condition", "seed", "timesteps"]).copy()
    df["eval_index"] = df.groupby(["condition", "seed"]).cumcount()
    g = (df.groupby(["condition", "eval_index"])
           .agg(x=("timesteps", "mean"), m=(ycol, "mean"), s=(ycol, "std"))
           .reset_index())
    g["s"] = g["s"].fillna(0.0)
    return g


def fig_curve(df, ycol, ylabel, title, fname, ylim=None, baselines=None, note=""):
    _style()
    fig, ax = plt.subplots(figsize=(8, 5))
    g = _agg_curve(df, ycol)
    for cond in ORDER:
        sub = g[g["condition"] == cond]
        if sub.empty:
            continue
        ax.plot(sub["x"], sub["m"], label=LABELS.get(cond, cond), color=COLORS.get(cond), linewidth=2)
        ax.fill_between(sub["x"], sub["m"] - sub["s"], sub["m"] + sub["s"],
                        color=COLORS.get(cond), alpha=0.15)
    # Non-learning baselines as horizontal reference lines (they don't train).
    if baselines is not None:
        std_col = ycol.replace("_mean", "_std")
        xmax = g["x"].max() if not g.empty else 1
        for name in ["random"]:
            row = baselines[baselines["condition"] == name]
            if row.empty:
                continue
            m = float(row[ycol].iloc[0])
            s = float(row[std_col].iloc[0]) if std_col in row else 0.0
            ax.axhline(m, color=COLORS.get(name), linestyle="--", linewidth=1.6,
                       label=f"{LABELS.get(name, name)} (no training)")
            if s > 0:
                ax.fill_between([0, xmax], m - s, m + s, color=COLORS.get(name), alpha=0.10)
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(loc="best")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _footnote(fig, note)
    out = os.path.join(FIG_DIR, fname)
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


def fig_final_bars(df, baselines, fname, note=""):
    """Grouped bars of final-state geometry metrics with seed error bars."""
    _style()
    metrics = [
        ("builtup_pct_mean", "Built-up %", (50, 80)),
        ("corridor_pct_mean", "Hall %", (10, 20)),
        ("mean_compactness_mean", "Compactness (IoU)", None),
        ("single_unit_frac_mean", "Isolated single-cell units %", None),
    ]
    final = df.sort_values("timesteps").groupby(["condition", "seed"]).tail(1)

    conds = [c for c in ORDER if c in final["condition"].unique()]
    base_conds = [] if baselines is None else [c for c in ["random"] if c in baselines["condition"].unique()]
    all_conds = conds + base_conds

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, (col, label, target) in zip(axes.ravel(), metrics):
        means, stds = [], []
        for c in all_conds:
            if c in conds:
                sub = final[final["condition"] == c][col]
                means.append(sub.mean())
                stds.append(sub.std() if len(sub) > 1 else 0.0)
            else:
                row = baselines[baselines["condition"] == c]
                means.append(float(row[col].iloc[0]))
                stds.append(float(row.get(col.replace("_mean", "_std"), pd.Series([0.0])).iloc[0]))
        x = np.arange(len(all_conds))
        ax.bar(x, means, yerr=stds, capsize=4,
               color=[COLORS.get(c, "#333") for c in all_conds])
        if target:
            ax.axhspan(target[0], target[1], color="green", alpha=0.10,
                       label=f"target {target[0]}-{target[1]}%")
            ax.legend(fontsize=9, loc="upper right")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(c, c) for c in all_conds], rotation=20, ha="right", fontsize=9)
        ax.set_title(label)
    fig.suptitle("Final-state architecture metrics (mean ± std over seeds)", fontsize=15)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    _footnote(fig, note)
    out = os.path.join(FIG_DIR, fname)
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


def fig_core(core_df, fname, note=""):
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    metrics = [("hamming", "Layout diversity\n(mean pairwise Hamming)"),
               ("entropy", "Cell-type entropy"),
               ("builtup_pct", "Built-up %")]
    cores = ["fixed", "random"]
    colors = {"fixed": "#1f77b4", "random": "#d62728"}
    for ax, (col, label) in zip(axes, metrics):
        means = [core_df[core_df["core"] == c][col].mean() for c in cores]
        stds = [core_df[core_df["core"] == c][col].std() if (core_df["core"] == c).sum() > 1 else 0.0
                for c in cores]
        ax.bar(cores, means, yerr=stds, capsize=5, color=[colors[c] for c in cores])
        ax.set_title(label)
    fig.suptitle("Fixed vs. randomized core (evaluated under a fixed core)", fontsize=14)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    _footnote(fig, note)
    out = os.path.join(FIG_DIR, fname)
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


def main():
    global RESULTS_DIR, FIG_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--resultsdir", type=str, default=RESULTS_DIR)
    parser.add_argument("--env_note", type=str, default="single-floor 10x10, MAX_STEPS=400, tuned PPO",
                        help="env/training description shown as a footnote on each figure")
    parser.add_argument("--no_baseline", action="store_true",
                        help="omit the random baseline (e.g. for the focused 8-floor figures)")
    args = parser.parse_args()
    RESULTS_DIR = args.resultsdir
    FIG_DIR = os.path.join(RESULTS_DIR, "figures")
    os.makedirs(FIG_DIR, exist_ok=True)

    def make_note(d):
        n = int(d.groupby("condition").seed.nunique().max())
        ts = int(round(d.timesteps.max() / 10000.0)) * 10  # nearest 10k (avoids "501k")
        return f"{args.env_note} · {n} seeds · {ts}k timesteps · mean ± std"
    lc_path = os.path.join(RESULTS_DIR, "learning_curves.csv")
    bl_path = os.path.join(RESULTS_DIR, "baselines.csv")
    core_path = os.path.join(RESULTS_DIR, "core_diversity.csv")

    baselines = None if args.no_baseline else (pd.read_csv(bl_path) if os.path.exists(bl_path) else None)
    if os.path.exists(lc_path):
        df = pd.read_csv(lc_path)
        note = make_note(df)
        fig_curve(df, "valid_pct_mean", "Valid action rate (%)",
                  "Masking guarantees valid actions; penalties never learn them",
                  "fig1_valid_actions.png", ylim=(0, 100), baselines=baselines, note=note)
        fig_curve(df, "builtup_pct_mean", "Built-up ratio (%)",
                  "Learning to occupy the buildable area (vs. random baseline)",
                  "fig2_builtup_progress.png", baselines=baselines, note=note)
        fig_final_bars(df, baselines, "fig3_final_metrics.png", note=note)
    if os.path.exists(core_path):
        cdf = pd.read_csv(core_path)
        cn = int(cdf.groupby("core").seed.nunique().max())
        fig_core(cdf, "fig4_core_diversity.png",
                 note=f"masking model · single-floor 10x10, MAX_STEPS=400, tuned PPO · {cn} seeds · "
                      f"20 layouts/seed evaluated under a fixed core")
    print("Figures done.")


if __name__ == "__main__":
    main()
