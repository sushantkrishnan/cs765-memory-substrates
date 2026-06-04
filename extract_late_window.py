#!/usr/bin/env python3
"""
extract_late_window.py

Reconstruct the "late-window champions" that form the corrected headline of the
final report (§4.4) from the population snapshots saved during a sweep.

Why this exists
---------------
`evolution_gym.py` saves each run's champion as the *best-fitness-ever* genome
(argmax of fitness over all 200 generations). In co-evolution fitness is
relative to the *current* opponent, so for the PREY this reaches back and
selects a near-random gen-0 genome — prey score highest when predators are
still random and cannot catch anything. Evaluating that "champion" measures an
evolved predator hunting an unevolved prey, not "best versus best."

The unbiased alternative is the **late-window champion**: the best individual of
the *final* generation, where both populations are fully evolved. This script
reads each run's last population snapshot
(`<run>/populations/gen_<last>.npz`, always written by
`evolution_gym.py --snapshot-every N` for the final generation) and writes the
argmax-fitness individual of that final-generation population as
`<out-root>/<run>/{pred,prey}_champion.npy`, plus a copy of `config.txt`.

The output is byte-for-byte the dataset analysed as `results_v4_latewin/` in the
report (verified to match all 80 headline runs, predator and prey).

Usage
-----
    python3 extract_late_window.py \
        --results-root ./results_v4_headline \
        --out-root     ./results_v4_latewin

Then analyse exactly like the headline sweep — SAME env vars + --max-steps, or
ESN champions are scored against the wrong reservoir (README "analysis gotcha"):

    PP_RANDOMIZE_OBSTACLES=1 PP_STAT_BUDGET=2.5 \
    PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 \
    python3 analysis.py --observability partial \
        --results-root ./results_v4_latewin --max-steps 600
"""
import argparse
import glob
import os
import re
import shutil

import numpy as np


def last_snapshot(pop_dir: str):
    """Path to the highest-numbered gen_*.npz in pop_dir, or None."""
    snaps = glob.glob(os.path.join(pop_dir, "gen_*.npz"))
    if not snaps:
        return None

    def gen_of(path: str) -> int:
        m = re.search(r"gen_(\d+)\.npz$", path)
        return int(m.group(1)) if m else -1

    return max(snaps, key=gen_of)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="./results_v4_headline",
                    help="sweep dir containing <run>/populations/gen_*.npz")
    ap.add_argument("--out-root", default="./results_v4_latewin",
                    help="where to write the late-window champions")
    ap.add_argument("--glob", default="*_rep*",
                    help="run-dir glob under --results-root (default '*_rep*')")
    args = ap.parse_args()

    runs = sorted(d for d in glob.glob(os.path.join(args.results_root, args.glob))
                  if os.path.isdir(d))
    if not runs:
        raise SystemExit(f"No run dirs matching {args.glob!r} under {args.results_root}")

    n_ok = 0
    for run in runs:
        name = os.path.basename(run)
        snap = last_snapshot(os.path.join(run, "populations"))
        if snap is None:
            print(f"  SKIP {name}: no populations/ snapshots "
                  f"(re-run training with --snapshot-every N)")
            continue

        z = np.load(snap)
        gen = int(z["gen"]) if "gen" in z else -1
        pred = z["pred_pop"][int(np.argmax(z["pred_fit"]))].astype(np.float32)
        prey = z["prey_pop"][int(np.argmax(z["prey_fit"]))].astype(np.float32)

        out_dir = os.path.join(args.out_root, name)
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, "pred_champion.npy"), pred)
        np.save(os.path.join(out_dir, "prey_champion.npy"), prey)

        cfg = os.path.join(run, "config.txt")
        if os.path.isfile(cfg):
            shutil.copy(cfg, os.path.join(out_dir, "config.txt"))

        n_ok += 1
        print(f"  {name}: final gen {gen}  ->  late-window champions")

    print(f"\nWrote late-window champions for {n_ok}/{len(runs)} runs to {args.out_root}")


if __name__ == "__main__":
    main()
