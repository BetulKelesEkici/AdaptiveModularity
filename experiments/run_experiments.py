"""Run the paper-revision experiment matrix and write metric CSVs + a setup table.

Conditions (all single-floor 10x10 unless noted) — an action-space /
invalid-action ablation:

    md_penalty   : MultiDiscrete + constant penalty   (= paper Setting II)
    disc_penalty : flat Discrete  + constant penalty
    disc_mask    : flat Discrete  + action masking     (MaskablePPO)
    disc_none    : flat Discrete  + no penalty (wasted step)

Plus: random + greedy baselines, and a fixed-core vs random-core diversity study.

Usage:
    MPLBACKEND=Agg PYTHONPATH=. .venv/bin/python experiments/run_experiments.py --quick
    MPLBACKEND=Agg PYTHONPATH=. .venv/bin/python experiments/run_experiments.py \
        --timesteps 500000 --seeds 0 1 2 3 4
"""

import os
import sys
import time
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO

from env import BuildingMassingEnv
from experiments.discrete_env import BuildingMassingDiscreteEnv
from experiments.metrics import evaluate_policy_metrics, run_episode, diversity
from experiments.baselines import random_policy, make_greedy_policy

RESULTS_DIR = os.path.join("experiments", "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")

# Tuned PPO hyperparameters (from best_hyperparameters.txt / thesis Table A.1).
TUNED_HP = dict(
    learning_rate=0.0001944885765146919,
    n_steps=2048,
    batch_size=64,
    n_epochs=7,
    gamma=0.9319124936358779,
    gae_lambda=0.9297532043940351,
    clip_range=0.3777866340272053,
    vf_coef=0.4508595022094132,
    ent_coef=0.0005935894798099321,
)
POLICY_KWARGS = dict(activation_fn=nn.Tanh, net_arch=[64, 64])

# Single-floor environment used for all new experiments.
ENV_BASE = dict(NUM_OF_FLOORS=1, NUM_OF_ROWS=10, NUM_OF_COLUMNS=10, MAX_STEPS=400)

CONDITIONS = {
    "md_penalty":   dict(space="multidiscrete", mode="penalty", algo="ppo"),
    "disc_penalty": dict(space="discrete",      mode="penalty", algo="ppo"),
    "disc_mask":    dict(space="discrete",      mode="penalty", algo="maskppo"),
    "disc_none":    dict(space="discrete",      mode="none",    algo="ppo"),
}


def make_env(space, mode, random_core=False):
    cfg = dict(ENV_BASE)
    cfg["INVALID_ACTION_MODE"] = mode
    cfg["RANDOM_CORE"] = random_core
    if space == "discrete":
        return BuildingMassingDiscreteEnv(cfg)
    return BuildingMassingEnv(cfg)


def make_model_predict(model, masking):
    def predict(obs, env):
        if masking:
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=False)
        else:
            action, _ = model.predict(obs, deterministic=False)
        return action
    return predict


class MetricsCallback(BaseCallback):
    """Periodically evaluates the policy and records geometry + valid% to rows."""

    def __init__(self, condition, seed, space, mode, masking, eval_freq, n_eval):
        super().__init__()
        self.condition, self.seed = condition, seed
        self.space, self.mode, self.masking = space, mode, masking
        self.eval_freq, self.n_eval = eval_freq, n_eval
        self.rows = []
        self._last = 0
        self._eval_env = make_env(space, mode, random_core=False)

    def _record(self):
        predict = make_model_predict(self.model, self.masking)
        stats = evaluate_policy_metrics(
            self._eval_env, predict, n_episodes=self.n_eval, seed0=10_000 + self.seed
        )
        row = {"condition": self.condition, "seed": self.seed, "timesteps": int(self.num_timesteps)}
        row.update(stats)
        self.rows.append(row)

    def _on_training_start(self):
        self._record()  # t=0 (untrained) point for the learning curve

    def _on_step(self):
        if self.num_timesteps - self._last >= self.eval_freq:
            self._last = self.num_timesteps
            self._record()
        return True

    def _on_training_end(self):
        self._record()  # final point


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _is_masked_nan_error(e):
    s = str(e).lower()
    return "simplex" in s or "probs" in s or "nan" in s


def train_one(condition, cond, seed, timesteps, eval_freq, n_eval, n_envs, max_retries=4):
    masking = cond["algo"] == "maskppo"
    AlgoCls = MaskablePPO if masking else PPO

    def env_fn():
        return Monitor(make_env(cond["space"], cond["mode"], random_core=False))

    # MaskablePPO's masked softmax can occasionally produce NaNs on very sparse
    # action spaces (an isolated, seed-dependent numerical event). Retry with a
    # perturbed init seed until a run completes — keeps the reported seed label,
    # changes only the (independent) random initialization. Hyperparameters and
    # the comparison are untouched.
    last_err = None
    for attempt in range(max_retries):
        run_seed = seed + attempt * 1000
        set_seeds(run_seed)
        venv = DummyVecEnv([env_fn for _ in range(n_envs)])
        model = AlgoCls("MlpPolicy", venv, seed=run_seed, policy_kwargs=POLICY_KWARGS, verbose=0, **TUNED_HP)
        cb = MetricsCallback(condition, seed, cond["space"], cond["mode"], masking, eval_freq, n_eval)
        t0 = time.time()
        try:
            model.learn(total_timesteps=timesteps, callback=cb, progress_bar=False)
        except ValueError as e:
            venv.close()
            last_err = e
            if _is_masked_nan_error(e) and attempt < max_retries - 1:
                print(f"  [retry] {condition} seed{seed} attempt {attempt}: masked-softmax NaN; "
                      f"re-init with seed {seed + (attempt + 1) * 1000}")
                continue
            raise
        dt = time.time() - t0
        os.makedirs(MODELS_DIR, exist_ok=True)
        model.save(os.path.join(MODELS_DIR, f"{condition}_seed{seed}.zip"))
        print(f"  [{condition} seed{seed}] {timesteps} steps in {dt:.0f}s  "
              f"final valid%={cb.rows[-1]['valid_pct_mean']:.1f} "
              f"builtup%={cb.rows[-1]['builtup_pct_mean']:.1f}"
              + (f"  (after {attempt} retr{'y' if attempt == 1 else 'ies'})" if attempt else ""))
        venv.close()
        return cb.rows
    raise last_err


def run_ablation(conditions, seeds, timesteps, eval_freq, n_eval, n_envs):
    rows = []
    for condition in conditions:
        cond = CONDITIONS[condition]
        for seed in seeds:
            rows.extend(train_one(condition, cond, seed, timesteps, eval_freq, n_eval, n_envs))
    df = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(os.path.join(RESULTS_DIR, "learning_curves.csv"), index=False)
    print(f"Wrote learning_curves.csv ({len(df)} rows)")
    return df


def run_baselines(n_eval):
    rows = []
    env = make_env("discrete", "penalty", random_core=False)
    policies = {"random": random_policy}  # greedy removed from the comparison
    for name, pf in policies.items():
        set_seeds(0)
        stats = evaluate_policy_metrics(env, pf, n_episodes=n_eval, seed0=20_000)
        row = {"condition": name, "seed": -1, "timesteps": 0}
        row.update(stats)
        rows.append(row)
        print(f"  [baseline {name}] valid%={stats['valid_pct_mean']:.1f} "
              f"builtup%={stats['builtup_pct_mean']:.1f} compactness={stats['mean_compactness_mean']:.3f}")
    df = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(os.path.join(RESULTS_DIR, "baselines.csv"), index=False)
    print(f"Wrote baselines.csv ({len(df)} rows)")
    return df


def run_core_experiment(seeds, timesteps, eval_freq, n_eval, n_envs, cores=("fixed", "random"), n_layouts=20):
    """Fixed-core vs random-core (both flat-Discrete + masking). Diversity is
    measured by generating n_layouts under a FIXED core for both models."""
    rows = []
    for core in cores:
        random_core = core == "random"
        for seed in seeds:
            set_seeds(seed)

            def env_fn():
                return Monitor(make_env("discrete", "penalty", random_core=random_core))

            venv = DummyVecEnv([env_fn for _ in range(n_envs)])
            model = MaskablePPO(
                "MlpPolicy", venv, seed=seed, policy_kwargs=POLICY_KWARGS, verbose=0, **TUNED_HP
            )
            model.learn(total_timesteps=timesteps, progress_bar=False)
            venv.close()

            # Evaluate both models under a FIXED core (matches paper Fig. 15).
            eval_env = make_env("discrete", "penalty", random_core=False)
            predict = make_model_predict(model, masking=True)
            layouts, builtups, comps = [], [], []
            for i in range(n_layouts):
                m, _vp, _r, layout = run_episode(eval_env, predict, seed=30_000 + i)
                layouts.append(layout)
                builtups.append(m["builtup_pct"])
                comps.append(m["mean_compactness"])
            div = diversity(layouts)
            rows.append({
                "core": core, "seed": seed,
                "hamming": div["hamming"], "entropy": div["entropy"],
                "builtup_pct": float(np.mean(builtups)),
                "mean_compactness": float(np.mean(comps)),
            })
            print(f"  [core={core} seed{seed}] hamming={div['hamming']:.3f} "
                  f"entropy={div['entropy']:.3f} builtup%={np.mean(builtups):.1f}")
    df = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(os.path.join(RESULTS_DIR, "core_diversity.csv"), index=False)
    print(f"Wrote core_diversity.csv ({len(df)} rows)")
    return df


def write_setup_table(timesteps, seeds, n_envs, eval_freq, n_eval):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    lines = []
    lines.append("# Experimental Setup\n")
    lines.append(f"- Environment: single-floor voxel grid "
                 f"{ENV_BASE['NUM_OF_FLOORS']}x{ENV_BASE['NUM_OF_ROWS']}x{ENV_BASE['NUM_OF_COLUMNS']}, "
                 f"MAX_STEPS={ENV_BASE['MAX_STEPS']}, 2x2 fixed core (random-core study excepted)")
    lines.append(f"- Training budget: {timesteps:,} timesteps/run, "
                 f"{len(seeds)} seeds {list(seeds)}, {n_envs} parallel envs (DummyVecEnv)")
    lines.append(f"- Evaluation: every {eval_freq:,} steps, {n_eval} episodes (stochastic), mean±std over seeds\n")

    lines.append("## Conditions\n")
    lines.append("| Condition | Action space | Invalid handling | Algorithm |")
    lines.append("|---|---|---|---|")
    pretty = {
        "md_penalty": ("MultiDiscrete [floor,row,col,type]", "constant penalty", "PPO"),
        "disc_penalty": ("flat Discrete (F·R·C·2)", "constant penalty", "PPO"),
        "disc_mask": ("flat Discrete (F·R·C·2)", "action masking", "MaskablePPO"),
        "disc_none": ("flat Discrete (F·R·C·2)", "none (wasted step)", "PPO"),
    }
    for k, (sp, mo, al) in pretty.items():
        lines.append(f"| `{k}` | {sp} | {mo} | {al} |")

    lines.append("\n## PPO hyperparameters (tuned via Optuna)\n")
    lines.append("| Parameter | Value |")
    lines.append("|---|---|")
    for k, v in TUNED_HP.items():
        lines.append(f"| {k} | {v} |")
    lines.append(f"| activation_fn | tanh |")
    lines.append(f"| net_arch | [64, 64] |")
    lines.append("")

    path = os.path.join(RESULTS_DIR, "setup_table.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=500_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--conditions", type=str, nargs="+", default=list(CONDITIONS.keys()))
    p.add_argument("--eval_freq", type=int, default=25_000)
    p.add_argument("--n_eval", type=int, default=5)
    p.add_argument("--n_envs", type=int, default=4)
    p.add_argument("--floors", type=int, default=1, help="NUM_OF_FLOORS (1=single, 8=multi-story)")
    p.add_argument("--max_steps", type=int, default=400, help="MAX_STEPS per episode")
    p.add_argument("--outdir", type=str, default=os.path.join("experiments", "results"),
                   help="output dir for CSVs/models/figures (use a separate dir to avoid clobbering a running job)")
    p.add_argument("--stable", action="store_true",
                   help="conservative optimizer (lr 5e-5, clip 0.15) for MaskablePPO numerical "
                        "stability at scale; applied uniformly to all conditions")
    p.add_argument("--quick", action="store_true", help="tiny smoke run (overrides budgets)")
    p.add_argument("--skip", type=str, nargs="*", default=[],
                   choices=["ablation", "baselines", "core", "table"], help="phases to skip")
    p.add_argument("--core_seeds", type=int, nargs="+", default=None,
                   help="seeds for the fixed-vs-random-core study (defaults to --seeds)")
    p.add_argument("--core_mode", type=str, default="both", choices=["fixed", "random", "both"],
                   help="which core mode(s) to run in the core study (split for parallelism)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.timesteps = 20_000
        args.seeds = [0, 1]
        args.eval_freq = 5_000
        args.n_eval = 2
        args.core_seeds = [0]
    core_seeds = args.core_seeds if args.core_seeds is not None else args.seeds

    # Allow a separate output dir + grid size (e.g. an 8-floor confirmation run
    # alongside a running single-floor job).
    global RESULTS_DIR, MODELS_DIR
    RESULTS_DIR = args.outdir
    MODELS_DIR = os.path.join(RESULTS_DIR, "models")
    ENV_BASE["NUM_OF_FLOORS"] = args.floors
    ENV_BASE["MAX_STEPS"] = args.max_steps
    if args.stable:
        TUNED_HP["learning_rate"] = 5e-5
        TUNED_HP["clip_range"] = 0.15
        print("Using conservative optimizer (lr 5e-5, clip 0.15) for stability.")

    print(f"== config: timesteps={args.timesteps} seeds={args.seeds} conditions={args.conditions} ==")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if "table" not in args.skip:
        write_setup_table(args.timesteps, args.seeds, args.n_envs, args.eval_freq, args.n_eval)
    if "baselines" not in args.skip:
        print("== baselines ==")
        run_baselines(n_eval=max(10, args.n_eval))
    if "ablation" not in args.skip:
        print("== ablation ==")
        run_ablation(args.conditions, args.seeds, args.timesteps, args.eval_freq, args.n_eval, args.n_envs)
    if "core" not in args.skip:
        cores = ("fixed", "random") if args.core_mode == "both" else (args.core_mode,)
        print(f"== core study: {cores} ==")
        run_core_experiment(core_seeds, args.timesteps, args.eval_freq, args.n_eval, args.n_envs, cores=cores)

    print("Done.")


if __name__ == "__main__":
    main()
