#!/usr/bin/env python3
"""
late_window_robustness.py

Robustness check behind report §4.4. Two questions:

  1. Is the PREY-morphology separation an artifact of selecting champions at
     *exactly* the final generation, or does it hold across nearby late-window
     generations? (Report claim: it stays significant — the signal is real.)

  2. Is the PREDATOR-morphology signal — significant at the exact final
     generation — robustly *absent* at neighbouring windows, so that we
     correctly decline to claim predator-morphology divergence?

For each late-window generation G, per run, we take the argmax-fitness
individual of the population snapshot at G, build the 5-trait morphology matrix
per role, and run the SAME z-scored PERMANOVA used by the main pipeline
(reusing `analysis.permanova` / `analysis.trait_vector` — identical math, so the
gen-199 row reproduces the `results_v4_latewin/` summary).

No retraining: reads `<results-root>/<run>/populations/gen_*.npz` written by
`evolution_gym.py --snapshot-every N`.

Note: p-values are per-window permutation p-values, NOT multiplicity-corrected
across windows (this is a robustness sweep, not a confirmatory family). The
single confirmatory number in the report is the gen-199 prey value, BH-adjusted
across the three morphology/behaviour tests in analysis.py.

Usage:
    python3 late_window_robustness.py --results-root ./results_v4_headline
    python3 late_window_robustness.py --windows 199,175,150,125
"""
import argparse
import glob
import os
import re

import numpy as np

from analysis import trait_vector, permanova


def champions_at(root: str, gen: int, role: str):
    """Return (labels, X) where X is the 5-trait matrix of the argmax-fitness
    individual of each run's population snapshot at generation `gen`."""
    fit_key = "pred_fit" if role == "predator" else "prey_fit"
    pop_key = "pred_pop" if role == "predator" else "prey_pop"
    labels, X = [], []
    for run in sorted(glob.glob(os.path.join(root, "*_rep*"))):
        if not os.path.isdir(run):
            continue
        name = os.path.basename(run)
        # Match the controller name without assuming a fixed charset — mod_hebbian
        # has an underscore (cf. analysis.py Bug G/H: a naive [a-z0-9]+ drops it).
        m = re.match(r"(.+)_partial_rep\d+$", name) or re.match(r"(.+)_rep\d+$", name)
        if not m:
            continue
        ctrl = m.group(1)
        snap = os.path.join(run, "populations", f"gen_{gen:04d}.npz")
        if not os.path.isfile(snap):
            continue
        z = np.load(snap)
        if pop_key not in z or fit_key not in z:
            continue
        champ = z[pop_key][int(np.argmax(z[fit_key]))]
        labels.append(ctrl)
        X.append(trait_vector(champ))
    return np.array(labels), np.array(X, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="./results_v4_headline")
    ap.add_argument("--windows", default="199,175,150,125",
                    help="comma-separated snapshot generations to test "
                         "(must exist as gen_<G>.npz)")
    args = ap.parse_args()
    windows = [int(g) for g in args.windows.split(",")]

    print(f"Late-window morphology PERMANOVA robustness  (root={args.results_root})")
    print(f"{'gen':>5} {'role':>10} {'n':>4} {'pseudo_F':>9} {'p':>7} {'VR':>7}")
    print("-" * 50)
    for gen in windows:
        for role in ("prey", "predator"):
            labels, X = champions_at(args.results_root, gen, role)
            if len(labels) == 0:
                print(f"{gen:5d} {role:>10}   (no gen_{gen:04d}.npz snapshots)")
                continue
            r = permanova(X, labels)
            star = " *" if r["p_value"] < 0.05 else ""
            print(f"{gen:5d} {role:>10} {len(labels):4d} "
                  f"{r['pseudo_F']:9.3f} {r['p_value']:7.3f} "
                  f"{r['variance_ratio']:7.3f}{star}")
    print("\n* p < 0.05 (per-window permutation p, uncorrected). Expectation: prey "
          "separates at every late window; predator only at the exact final gen.")


if __name__ == "__main__":
    main()
