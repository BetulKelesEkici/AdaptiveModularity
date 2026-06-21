"""Merge per-process result CSVs (from parallel runs writing to separate dirs)
into one canonical results dir.

Usage: python experiments/merge_results.py <dest_dir> <src_dir> [<src_dir> ...]
"""

import os
import sys
import shutil

import pandas as pd


def _concat(srcs, fname, dest):
    frames = []
    for s in srcs:
        p = os.path.join(s, fname)
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    if frames:
        out = pd.concat(frames, ignore_index=True)
        out.to_csv(os.path.join(dest, fname), index=False)
        print(f"  merged {fname}: {len(out)} rows from {len(frames)} files")


def _copy_first(srcs, fname, dest):
    for s in srcs:
        p = os.path.join(s, fname)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(dest, fname))
            print(f"  copied {fname} from {s}")
            return


def main():
    dest = sys.argv[1]
    srcs = sys.argv[2:]
    os.makedirs(dest, exist_ok=True)
    _concat(srcs, "learning_curves.csv", dest)
    _concat(srcs, "core_diversity.csv", dest)
    _copy_first(srcs, "baselines.csv", dest)
    _copy_first(srcs, "setup_table.md", dest)
    print(f"Merged into {dest}")


if __name__ == "__main__":
    main()
