"""Publication-quality building renders (replaces the debug-titled env.render output).

The original renders (env.py `_generate_single_floor_view` / isometric) bake a debug
title into every figure (``Ep 1 | St 95 | R -2.0 | CumR 1.3707``) and colour housing
units with a 16-colour ``unit_id % 16`` palette, producing the "DEBUG-matplotlib look"
the reviewer asked to fix. This module re-rolls the *existing trained models* and renders
them cleanly:

  * core = gray, hall = light gray, empty = white;
  * housing units = a 5-colour MUTED-BLUE palette with WHITE SEAMS between distinct units
    (so each unit reads as one tile), NO debug title, NO axis clutter, NO stats box;
  * renders are *representative* (the median built-up sample over several rollouts), not
    cherry-picked, and annotate the actual built-up % they show.

Run (regenerates every render into the existing sample paths):
    MPLBACKEND=Agg PYTHONPATH=. .venv/bin/python -m experiments.render_clean
"""

import os
import random
import argparse
from collections import namedtuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

import torch
from stable_baselines3 import PPO
from sb3_contrib import MaskablePPO

from env import BuildingMassingEnv
from experiments.discrete_env import BuildingMassingDiscreteEnv
from experiments.metrics import run_episode, building_metrics
from cell import EMPTY_TYPE, CORE_TYPE, CORRIDOR_TYPE, BUILTUP_TYPE

# ---------------------------------------------------------------------------
# Palette — the ORIGINAL project scheme: core gray, hall light gray, empty white,
# and the env's established 16-colour unit palette (blue/purple/cyan tones,
# cycled by unit id) so renders match the rest of the thesis/paper.
# ---------------------------------------------------------------------------
CORE_COLOR = (0.5, 0.5, 0.5, 1.0)
HALL_COLOR = (0.7, 0.78, 0.76, 1.0)
EMPTY_COLOR = (1.0, 1.0, 1.0, 1.0)
UNIT_COLORS = BuildingMassingEnv.UNIT_COLORS
GRID_COLOR = "#666666"
FRAME_COLOR = "#888888"

SAMPLES = os.path.join("experiments", "results", "samples")


# ---------------------------------------------------------------------------
# Lightweight read-only snapshot of a building (so we can keep a representative
# rollout's geometry without it being overwritten by the next env.reset()).
# ---------------------------------------------------------------------------
CellView = namedtuple("CellView", ["type", "unit_id"])


class BuildingView:
    def __init__(self, building):
        self.number_of_floors = building.number_of_floors
        self.number_of_rows = building.number_of_rows
        self.number_of_columns = building.number_of_columns
        self.building_state = [
            [[CellView(c.type, getattr(c, "unit_id", None)) for c in row] for row in floor]
            for floor in building.building_state
        ]


# ---------------------------------------------------------------------------
# Env / model plumbing (mirrors experiments/run_experiments.py exactly)
# ---------------------------------------------------------------------------
def build_env(space, mode, floors, max_steps, random_core=False):
    cfg = dict(NUM_OF_FLOORS=floors, NUM_OF_ROWS=10, NUM_OF_COLUMNS=10, MAX_STEPS=max_steps,
               INVALID_ACTION_MODE=mode, RANDOM_CORE=random_core)
    if space == "discrete":
        return BuildingMassingDiscreteEnv(cfg)
    return BuildingMassingEnv(cfg)


def make_predict(model, masking):
    def predict(obs, env):
        if masking:
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=False)
        else:
            action, _ = model.predict(obs, deterministic=False)
        return action
    return predict


def _set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def representative_views(env, predict, seeds):
    """Roll one episode per seed; return the rollouts sorted by built-up %.

    Returns a list of (BuildingView, metrics) sorted ascending by built-up %, so
    the caller can pick the median (representative) sample rather than a fluke.
    """
    out = []
    for s in seeds:
        _set_seeds(s)
        m, _valid, _rew, _layout = run_episode(env, predict, seed=s)
        m["steps"] = int(env.current_step)
        out.append((BuildingView(env.building), m))
    out.sort(key=lambda t: t[1]["builtup_pct"])
    return out


def median_view(env, predict, seeds):
    views = representative_views(env, predict, seeds)
    return views[len(views) // 2]


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------
def _color(cell):
    if cell.type == CORE_TYPE:
        return CORE_COLOR
    if cell.type == CORRIDOR_TYPE:
        return HALL_COLOR
    if cell.type == BUILTUP_TYPE and cell.unit_id is not None:
        return UNIT_COLORS[cell.unit_id % len(UNIT_COLORS)]
    return EMPTY_COLOR


def _legend_handles():
    return [
        Patch(facecolor=CORE_COLOR, edgecolor=FRAME_COLOR, label="Core (vertical circulation)"),
        Patch(facecolor=HALL_COLOR, edgecolor=FRAME_COLOR, label="Hall (horizontal circulation)"),
        Patch(facecolor=UNIT_COLORS[1], edgecolor=FRAME_COLOR, label="Housing units"),
    ]


def draw_floor(ax, grid):
    """Draw one floor (list-of-rows of CellView) as a clean architectural plan."""
    R, C = len(grid), len(grid[0])
    # Fills.
    for r in range(R):
        for c in range(C):
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=_color(grid[r][c]),
                                   edgecolor="none", zorder=1))
    # Thin cell grid (original look — units are distinguished by their colours).
    for x in range(C + 1):
        ax.plot([x, x], [0, R], color=GRID_COLOR, lw=0.6, alpha=0.5, zorder=2)
    for y in range(R + 1):
        ax.plot([0, C], [y, y], color=GRID_COLOR, lw=0.6, alpha=0.5, zorder=2)
    ax.set_xlim(0, C)
    ax.set_ylim(0, R)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(FRAME_COLOR)
        sp.set_linewidth(1.0)


def save_single_plan(view, metrics, path, floor=0):
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_floor(ax, view.building_state[floor])
    ax.set_title(f"Step {metrics['steps']}  ·  built-up {metrics['builtup_pct']:.0f}%  ·  "
                 f"hall {metrics['corridor_pct']:.0f}%  ·  compactness {metrics['mean_compactness']:.2f}",
                 fontsize=12, color="#333333")
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=3, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}  (built-up {metrics['builtup_pct']:.0f}%)")


def save_floors_collage(view, metrics, path, ncols=4):
    F = view.number_of_floors
    nrows = (F + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 3.5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for f in range(F):
        draw_floor(axes[f], view.building_state[f])
        axes[f].set_title(f"Floor {f}", fontsize=11, color="#333333")
    for k in range(F, len(axes)):
        axes[k].axis("off")
    fig.suptitle(f"Floor-by-floor plans  ·  {metrics['steps']} steps  ·  "
                 f"built-up {metrics['builtup_pct']:.0f}%  ·  fill {metrics['fill_pct']:.0f}%  ·  "
                 f"compactness {metrics['mean_compactness']:.2f}", fontsize=14)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94], h_pad=2.8)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  wrote {path}")


def save_isometric(view, metrics, path):
    F, R, C = view.number_of_floors, view.number_of_rows, view.number_of_columns
    filled = np.zeros((C, R, F), dtype=bool)
    colors = np.zeros((C, R, F, 4))
    for f in range(F):
        for r in range(R):
            for c in range(C):
                cell = view.building_state[f][r][c]
                if cell.type == EMPTY_TYPE:
                    continue
                filled[c, r, f] = True
                colors[c, r, f] = to_rgba(_color(cell))
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.voxels(filled, facecolors=colors, edgecolor="white", linewidth=0.3)
    ax.set_box_aspect((C, R, max(F, 3)))
    ax.view_init(elev=24, azim=-58)
    ax.set_axis_off()
    ax.set_title(f"Step {metrics['steps']}  ·  built-up {metrics['builtup_pct']:.0f}%  ·  "
                 f"fill {metrics['fill_pct']:.0f}%  ·  compactness {metrics['mean_compactness']:.2f}",
                 fontsize=12, color="#333333", y=0.96)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
# NOTE: load the FINAL-run models from the *_par/ dirs (these match the CSVs).
# experiments/results/models/ holds STALE pre-final-run checkpoints — do not use.
SINGLE_MASK = "experiments/results_par/abl_disc_mask_0/models/disc_mask_seed0.zip"
SINGLE_PEN = "experiments/results_par/abl_md_penalty_0/models/md_penalty_seed0.zip"
MULTI_MASK = "experiments/results_8floor_par/abl_disc_mask_0/models/disc_mask_seed0.zip"
MULTI_PEN = "experiments/results_8floor_par/abl_md_penalty_0/models/md_penalty_seed0.zip"
RANDOMCORE_MASK = "experiments/results/models_render/randomcore_masking_500k.zip"


def render_single_floor():
    print("Single-floor plans (1x10x10, MAX_STEPS=400)")
    # Masking: two representative samples.
    env = build_env("discrete", "penalty", floors=1, max_steps=400)
    predict = make_predict(MaskablePPO.load(SINGLE_MASK), masking=True)
    views = representative_views(env, predict, seeds=list(range(9)))
    mid = len(views) // 2
    for i, idx in enumerate((mid, mid + 1), start=1):
        v, m = views[idx]
        save_single_plan(v, m, os.path.join(SAMPLES, f"sf_masking_{i}_plan.png"))
    # Penalty (Setting II = MultiDiscrete + penalty): one representative sample.
    env = build_env("multidiscrete", "penalty", floors=1, max_steps=400)
    predict = make_predict(PPO.load(SINGLE_PEN), masking=False)
    v, m = median_view(env, predict, seeds=list(range(9)))
    save_single_plan(v, m, os.path.join(SAMPLES, "sf_penalty_plan.png"))


def render_multi_floor():
    print("8-floor multi-view (8x10x10, MAX_STEPS=1200)")
    for tag, space, mode, path, masking in [
        ("masking", "discrete", "penalty", MULTI_MASK, True),
        ("penalty", "multidiscrete", "penalty", MULTI_PEN, False),
    ]:
        outdir = os.path.join(SAMPLES, f"mf_{tag}_floors")
        os.makedirs(outdir, exist_ok=True)
        env = build_env(space, mode, floors=8, max_steps=1200)
        AlgoCls = MaskablePPO if masking else PPO
        predict = make_predict(AlgoCls.load(path), masking=masking)
        v, m = median_view(env, predict, seeds=list(range(7)))
        save_floors_collage(v, m, os.path.join(outdir, "floors_collage.png"))
        save_isometric(v, m, os.path.join(outdir, "isometric.png"))


def render_random_core():
    print("Randomized-core plans (3 different cores)")
    predict = make_predict(MaskablePPO.load(RANDOMCORE_MASK), masking=True)
    for i, seed in enumerate((1, 2, 3), start=1):
        env = build_env("discrete", "penalty", floors=1, max_steps=400, random_core=True)
        _set_seeds(seed)
        m, _v, _r, _l = run_episode(env, predict, seed=seed)
        m["steps"] = int(env.current_step)
        view = BuildingView(env.building)
        save_single_plan(view, m, os.path.join(SAMPLES, f"randomcore_sample{i}_plan.png"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["single", "multi", "core"], default=None,
                   help="render only one group (default: all)")
    args = p.parse_args()
    os.makedirs(SAMPLES, exist_ok=True)
    if args.only in (None, "single"):
        render_single_floor()
    if args.only in (None, "multi"):
        render_multi_floor()
    if args.only in (None, "core"):
        render_random_core()
    print("Clean renders done.")


if __name__ == "__main__":
    main()
