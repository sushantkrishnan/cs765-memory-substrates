"""
Quick check: was PP_RANDOMIZE_OBSTACLES actually on during training?

Logic: take a champion pair and evaluate it under both arena regimes.

  - If trained with randomization ON: the champion should be roughly arena-
    invariant — similar catch rates whether obstacles are fixed (v2 default)
    or freshly sampled per trial.
  - If trained with randomization OFF: the champion was overfit to the v2
    fixed layout. Catch rate should be higher on the fixed arena than on
    randomized ones.

So we compare per-champion catch rate on (fixed) vs (random per trial). A
big drop under randomization → trained without randomization.
"""

import os
import sys
import numpy as np

# Force PP_RANDOMIZE_OBSTACLES OFF at import time. We'll override per-trial below.
os.environ['PP_RANDOMIZE_OBSTACLES'] = '0'

import simulation as sim
from simulation import run_trial

ROOT = "./results_v3_full_n20"
N_TRIALS = 40
CONTROLLERS = ['mlp', 'esn', 'hebbian']
REPLICATES = [0, 5, 10, 15]


def eval_pair(pred_g, prey_g, ctrl, randomize: bool, n_trials: int):
    """Evaluate one champion pair across n_trials; toggle randomization via
    the module flag (workers reimport, but we're single-process here)."""
    sim.PP_RANDOMIZE_OBSTACLES = 1 if randomize else 0
    catches = 0
    for t in range(n_trials):
        res = run_trial(
            pred_g, prey_g, n_steps=600,
            pred_controller=ctrl, prey_controller=ctrl,
            observability='partial',
            trial_seed=10_000 + t,
        )
        if res['caught']:
            catches += 1
    return catches / n_trials


def main():
    print(f"Evaluating {len(CONTROLLERS) * len(REPLICATES)} champion pairs, "
          f"{N_TRIALS} trials per arena regime")
    print()
    print(f"{'controller':>10} {'rep':>4}  {'fixed':>7}  {'random':>7}  "
          f"{'Δ (random - fixed)':>20}")
    print("-" * 64)

    fixed_all, rand_all = [], []
    for ctrl in CONTROLLERS:
        for rep in REPLICATES:
            run_dir = os.path.join(ROOT, f"{ctrl}_partial_rep{rep}")
            pred_g = np.load(os.path.join(run_dir, "pred_champion.npy"))
            prey_g = np.load(os.path.join(run_dir, "prey_champion.npy"))

            fixed_cr  = eval_pair(pred_g, prey_g, ctrl, randomize=False, n_trials=N_TRIALS)
            rand_cr   = eval_pair(pred_g, prey_g, ctrl, randomize=True,  n_trials=N_TRIALS)
            delta = rand_cr - fixed_cr
            fixed_all.append(fixed_cr); rand_all.append(rand_cr)
            print(f"{ctrl:>10} {rep:>4}  {fixed_cr:>7.3f}  {rand_cr:>7.3f}  {delta:>+20.3f}")

    print("-" * 64)
    mean_fixed = np.mean(fixed_all); mean_rand = np.mean(rand_all)
    mean_delta = mean_rand - mean_fixed
    print(f"{'MEAN':>10} {'':>4}  {mean_fixed:>7.3f}  {mean_rand:>7.3f}  {mean_delta:>+20.3f}")
    print()
    print("Interpretation:")
    if abs(mean_delta) < 0.05:
        print(f"  Δ ≈ 0  →  Champions are arena-invariant. Consistent with training")
        print(f"          having seen randomized obstacles. Or the task is just")
        print(f"          insensitive to layout (less likely with partial obs).")
    elif mean_delta < -0.05:
        print(f"  Random arenas hurt by {-mean_delta:.3f} catch rate on average.")
        print(f"  → Champions were OVERFIT to the v2 fixed layout. Training was")
        print(f"    almost certainly run with PP_RANDOMIZE_OBSTACLES=0 (off).")
    else:
        print(f"  Δ > 0  →  Random arenas are *easier*. Unusual; check setup.")


if __name__ == "__main__":
    main()
