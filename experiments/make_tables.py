"""Build publication-ready markdown tables from the result CSVs.

Writes experiments/results/tables.md (results summary + core study), to sit
alongside setup_table.md.
"""

import os
import argparse

import numpy as np
import pandas as pd

RESULTS_DIR = os.path.join("experiments", "results")

LABELS = {
    "md_penalty": "MultiDiscrete + penalty (Setting II)",
    "disc_penalty": "Discrete + penalty",
    "disc_none": "Discrete + no penalty",
    "disc_mask": "Discrete + masking",
    "random": "Random agent (no training)",
}
ORDER = ["md_penalty", "disc_penalty", "disc_none", "disc_mask"]


def ms(series, d=1):
    return f"{series.mean():.{d}f} ± {series.std():.{d}f}" if len(series) > 1 else f"{series.mean():.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultsdir", default=RESULTS_DIR)
    args = ap.parse_args()
    rd = args.resultsdir

    df = pd.read_csv(os.path.join(rd, "learning_curves.csv"))
    bl = pd.read_csv(os.path.join(rd, "baselines.csv"))
    core_path = os.path.join(rd, "core_diversity.csv")
    core = pd.read_csv(core_path) if os.path.exists(core_path) else None
    final = df.sort_values("timesteps").groupby(["condition", "seed"]).tail(1)

    lines = ["# Results Tables\n"]

    # --- Table: action-space / invalid-action ablation ---
    lines.append("## Table 2. Final-state performance by condition (single-floor, mean ± std over 5 seeds)\n")
    lines.append("| Condition | Valid action % | Built-up % (target 50–80) | Hall % (target 10–20) | Compactness (IoU) | Single-cell units % |")
    lines.append("|---|---|---|---|---|---|")
    for c in ORDER:
        s = final[final.condition == c]
        if s.empty:
            continue
        lines.append(f"| {LABELS[c]} | {ms(s['valid_pct_mean'])} | {ms(s['builtup_pct_mean'])} | "
                     f"{ms(s['corridor_pct_mean'])} | {ms(s['mean_compactness_mean'], 3)} | {ms(s['single_unit_frac_mean'])} |")
    r = bl[bl.condition == "random"]
    if not r.empty:
        lines.append(f"| {LABELS['random']} | {r['valid_pct_mean'].iloc[0]:.1f} | {r['builtup_pct_mean'].iloc[0]:.1f} | "
                     f"{r['corridor_pct_mean'].iloc[0]:.1f} | {r['mean_compactness_mean'].iloc[0]:.3f} | {r['single_unit_frac_mean'].iloc[0]:.1f} |")
    lines.append("")

    # --- Table: fixed vs random core ---
    if core is None:
        with open(os.path.join(rd, "tables.md"), "w") as f:
            f.write("\n".join(lines))
        print(f"Wrote {os.path.join(rd, 'tables.md')} (no core table — core_diversity.csv absent)")
        return
    lines.append("## Table 3. Fixed vs. randomized core (masking model, mean ± std over 5 seeds; evaluated under a fixed core)\n")
    lines.append("| Core mode | Diversity — pairwise Hamming | Diversity — cell-type entropy | Built-up % | Compactness (IoU) |")
    lines.append("|---|---|---|---|---|")
    for cm in ["fixed", "random"]:
        s = core[core.core == cm]
        if s.empty:
            continue
        lines.append(f"| {cm.capitalize()} core | {s['hamming'].mean():.3f} ± {s['hamming'].std():.3f} | "
                     f"{s['entropy'].mean():.3f} ± {s['entropy'].std():.3f} | {s['builtup_pct'].mean():.1f} | "
                     f"{s['mean_compactness'].mean():.3f} |")
    lines.append("")

    out = os.path.join(rd, "tables.md")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
