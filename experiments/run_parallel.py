"""Parallel driver: run the experiment matrix as many INDEPENDENT OS processes
(one per (condition, seed) and (core_mode, seed)), each writing to its own dir,
then merge + make figures.

Safety: separate OS processes share no Python/class state (the only place a bug
could hide was multiple envs in ONE process, now fixed and unit-tested), and
each writes to a distinct --outdir, so there are no data races. Concurrency is
capped so we don't oversubscribe RAM/CPU.

Usage:
    MPLBACKEND=Agg PYTHONPATH=. .venv/bin/python experiments/run_parallel.py \
        --timesteps 500000 --seeds 0 1 2 3 4 --max_workers 10
"""

import os
import sys
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

PY = os.path.join(".venv", "bin", "python")
RUN = os.path.join("experiments", "run_experiments.py")
PREFIX = os.path.join("experiments", "results_par")
FINAL = os.path.join("experiments", "results")
CONDITIONS = ["md_penalty", "disc_penalty", "disc_mask", "disc_none"]
CORES = ["fixed", "random"]


def env():
    e = dict(os.environ)
    e["MPLBACKEND"] = "Agg"
    e["PYTHONPATH"] = "."
    e["OMP_NUM_THREADS"] = "2"  # keep each process from grabbing all cores
    return e


def run_task(task):
    cmd, log = task
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env()).returncode
    tag = cmd[cmd.index("--outdir") + 1]
    print(f"  [{'ok' if rc == 0 else 'FAIL(%d)' % rc}] {os.path.basename(tag)}")
    return rc, log


def base_cmd(ts, eval_freq, n_eval, floors, max_steps, stable=False):
    cmd = [PY, RUN, "--timesteps", str(ts), "--n_envs", "1",
           "--eval_freq", str(eval_freq), "--n_eval", str(n_eval),
           "--floors", str(floors), "--max_steps", str(max_steps)]
    if stable:
        cmd.append("--stable")
    return cmd


def build_tasks(ts, seeds, eval_freq, n_eval, conditions, do_core, prefix, floors, max_steps, stable=False):
    tasks, outdirs = [], []
    for c in conditions:
        for s in seeds:
            out = os.path.join(prefix, f"abl_{c}_{s}")
            cmd = base_cmd(ts, eval_freq, n_eval, floors, max_steps, stable) + [
                "--conditions", c, "--seeds", str(s),
                "--skip", "baselines", "core", "table", "--outdir", out]
            tasks.append((cmd, out + ".log")); outdirs.append(out)
    if do_core:
        for m in CORES:
            for s in seeds:
                out = os.path.join(prefix, f"core_{m}_{s}")
                cmd = base_cmd(ts, eval_freq, n_eval, floors, max_steps, stable) + [
                    "--core_mode", m, "--core_seeds", str(s), "--seeds", str(s),
                    "--skip", "ablation", "baselines", "table", "--outdir", out]
                tasks.append((cmd, out + ".log")); outdirs.append(out)
    # baselines + setup table once (cheap, single process)
    out = os.path.join(prefix, "base")
    cmd = base_cmd(ts, eval_freq, n_eval, floors, max_steps, stable) + [
        "--seeds"] + [str(s) for s in seeds] + ["--skip", "ablation", "core", "--outdir", out]
    tasks.append((cmd, out + ".log")); outdirs.append(out)
    return tasks, outdirs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=500_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--eval_freq", type=int, default=25_000)
    p.add_argument("--n_eval", type=int, default=5)
    p.add_argument("--max_workers", type=int, default=10)
    p.add_argument("--floors", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=400)
    p.add_argument("--conditions", type=str, nargs="+", default=CONDITIONS)
    p.add_argument("--no_core", action="store_true", help="skip the fixed/random-core study")
    p.add_argument("--prefix", type=str, default=PREFIX, help="scratch dir for per-task outputs")
    p.add_argument("--final", type=str, default=FINAL, help="merged output dir")
    p.add_argument("--stable", action="store_true", help="conservative optimizer for MaskablePPO stability")
    args = p.parse_args()

    os.makedirs(args.prefix, exist_ok=True)
    tasks, outdirs = build_tasks(args.timesteps, args.seeds, args.eval_freq, args.n_eval,
                                 args.conditions, not args.no_core, args.prefix,
                                 args.floors, args.max_steps, args.stable)
    print(f"Launching {len(tasks)} tasks, max {args.max_workers} concurrent "
          f"(floors={args.floors}, timesteps={args.timesteps}, seeds={args.seeds}, conditions={args.conditions})")

    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        results = list(ex.map(run_task, tasks))
    failures = [log for rc, log in results if rc != 0]
    print(f"Completed. failures={len(failures)}")
    for log in failures:
        print(f"  FAILED: {log}")

    print("Merging...")
    subprocess.run([PY, os.path.join("experiments", "merge_results.py"), args.final] + outdirs, env=env())
    subprocess.run([PY, os.path.join("experiments", "make_figures.py"), "--resultsdir", args.final], env=env())
    print("PARALLEL RUN COMPLETE")


if __name__ == "__main__":
    main()
