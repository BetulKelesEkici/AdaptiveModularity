"""Architecture-level (reward-scale-independent) metrics and episode rollouts.

These metrics describe the *building*, not the reward, so they are comparable
across conditions whose reward scales differ (penalty vs. masking vs. none).
"""

import numpy as np

from cell import EMPTY_TYPE, CORE_TYPE, CORRIDOR_TYPE, BUILTUP_TYPE, CELL_TYPES


def building_metrics(env):
    """Compute geometry metrics from a finished episode's building state."""
    b = env.building
    F, R, C = b.number_of_floors, b.number_of_rows, b.number_of_columns

    builtup = corridor = core = 0
    layout = np.zeros(F * R * C, dtype=np.int8)
    idx = 0
    for fl in b.building_state:
        for row in fl:
            for cell in row:
                layout[idx] = CELL_TYPES.index(cell.type)
                idx += 1
                if cell.type == BUILTUP_TYPE:
                    builtup += 1
                elif cell.type == CORRIDOR_TYPE:
                    corridor += 1
                elif cell.type == CORE_TYPE:
                    core += 1

    placeable = F * R * C - core

    # Per-floor average ratios (this is how the reward bonuses are defined).
    brs, crs = [], []
    for fi in range(F):
        br, cr = b.calculate_floor_rates(fi)
        brs.append(br)
        crs.append(cr)

    units = list(b.housing_units.values())
    multi = [u for u in units if len(u.cells) > 1]
    comps = [b.calculate_housing_unit_cuboid_rate_2(u.cells) for u in multi]
    singles = [u for u in units if len(u.cells) == 1]

    return {
        "builtup_pct": float(np.mean(brs)),
        "corridor_pct": float(np.mean(crs)),
        "fill_pct": 100.0 * (builtup + corridor) / placeable if placeable else 0.0,
        "n_units": len(units),
        "mean_unit_size": float(np.mean([len(u.cells) for u in units])) if units else 0.0,
        "single_unit_frac": 100.0 * len(singles) / len(units) if units else 0.0,
        "mean_compactness": float(np.mean(comps)) if comps else 0.0,
        "placements": builtup + corridor,
        "layout": layout,
    }


def run_episode(env, predict_fn, seed=None):
    """Roll one episode. ``predict_fn(obs, env) -> action``.

    Returns (metrics_dict, valid_pct, cumulative_reward, layout).
    """
    obs, _ = env.reset(seed=seed)
    terminated = truncated = False
    steps = 0
    ep_reward = 0.0
    while not (terminated or truncated):
        action = predict_fn(obs, env)
        obs, reward, terminated, truncated, _ = env.step(action)
        ep_reward += reward
        steps += 1

    m = building_metrics(env)
    valid_pct = 100.0 * m["placements"] / steps if steps else 0.0
    return m, valid_pct, ep_reward, m["layout"]


def evaluate_policy_metrics(env, predict_fn, n_episodes=5, seed0=0):
    """Average geometry + valid% + reward over several episodes (mean & std)."""
    keys = [
        "builtup_pct", "corridor_pct", "fill_pct", "n_units",
        "mean_unit_size", "single_unit_frac", "mean_compactness",
    ]
    acc = {k: [] for k in keys}
    valids, rewards = [], []
    for i in range(n_episodes):
        m, valid_pct, ep_reward, _ = run_episode(env, predict_fn, seed=seed0 + i)
        for k in keys:
            acc[k].append(m[k])
        valids.append(valid_pct)
        rewards.append(ep_reward)
    out = {f"{k}_mean": float(np.mean(v)) for k, v in acc.items()}
    out.update({f"{k}_std": float(np.std(v)) for k, v in acc.items()})
    out["valid_pct_mean"] = float(np.mean(valids))
    out["valid_pct_std"] = float(np.std(valids))
    out["reward_mean"] = float(np.mean(rewards))
    out["reward_std"] = float(np.std(rewards))
    return out


def diversity(layouts):
    """Diversity of a set of generated layouts.

    - hamming: mean pairwise normalized Hamming distance (fraction of cells that
      differ between two layouts), averaged over all pairs. 0 == identical.
    - entropy: mean per-cell Shannon entropy (nats) of the cell-type
      distribution across layouts. 0 == every layout identical at every cell.
    """
    L = np.asarray(layouts)
    if L.ndim != 2 or L.shape[0] < 2:
        return {"hamming": 0.0, "entropy": 0.0, "n_layouts": int(L.shape[0]) if L.ndim == 2 else 0}

    n, d = L.shape
    # Mean pairwise normalized Hamming distance.
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(np.mean(L[i] != L[j]))
    hamming = float(np.mean(dists)) if dists else 0.0

    # Mean per-cell entropy over the cell-type categories.
    n_types = len(CELL_TYPES)
    ent_per_cell = np.zeros(d)
    for t in range(n_types):
        p = np.mean(L == t, axis=0)  # prob of type t per cell
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(p > 0, -p * np.log(p), 0.0)
        ent_per_cell += term
    entropy = float(np.mean(ent_per_cell))

    return {"hamming": hamming, "entropy": entropy, "n_layouts": n}
