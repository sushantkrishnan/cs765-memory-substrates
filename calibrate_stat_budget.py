"""
calibrate_stat_budget.py

Principled stat-budget (PP_STAT_BUDGET) calibration (v3 critique #7).

In v2 the stat-budget value T=2.5 was chosen anecdotally — "T=2.0 over-handicaps,
T=2.5 looks good" — from three replicates each. v3 sweeps T across a range and
picks the value that maximizes a measurable criterion:

    The fraction of trials whose minimum predator-prey distance lands in the
    "real chase-evasion window" (1× < min_dist ≤ 3× catch_radius).

That window is the empty zone in the baseline arena (P(catch | min_dist ≤ 1×
catch_r) = 100%). Maximizing trials in it is exactly the dynamic the stat
budget was added to recover.

We use *random* (untrained) genomes for calibration, because the goal is to
characterize the *arena*, not the policies. With random predators and prey we
get a clean signal of which T-values produce contestable encounters before we
spend a single CMA-ES generation on the question.

Usage:
    python3 calibrate_stat_budget.py                          # default sweep
    python3 calibrate_stat_budget.py --t-values 2.0,2.3,2.5,2.7,3.0
    python3 calibrate_stat_budget.py --n-trials 200 --output calib.png
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# Genome size for sampling — we use the largest controller (ESN) so a single
# random genome can be unpacked by any controller in the registry.
def _sample_random_genomes(rng, n, size, scale=0.5):
    return rng.standard_normal(size=(n, size)).astype(np.float32) * scale


def _run_eval(t_value, n_trials, controller, observability, base_seed):
    """Run n_trials random-vs-random episodes at the given stat budget; report
    min-dist distribution and effective catch radii."""
    # Module-level env var is read at import time inside simulation, so set it
    # before importing/using anything that depends on it.
    os.environ['PP_STAT_BUDGET'] = str(t_value)
    # Force a fresh import so PP_STAT_BUDGET is re-read
    import importlib, simulation
    importlib.reload(simulation)
    from simulation import (run_trial, get_full_genome_size,
                            Agent, N_BODY_GENES)

    size = get_full_genome_size(controller)
    rng  = np.random.default_rng(base_seed)
    preds = _sample_random_genomes(rng, n_trials, size)
    preys = _sample_random_genomes(rng, n_trials, size)

    min_dists      = []
    catch_radii    = []
    caught         = []
    for i in range(n_trials):
        # We need min_dist tracking → enable diagnostics
        res = run_trial(preds[i], preys[i], n_steps=300,
                        pred_controller=controller,
                        prey_controller=controller,
                        observability=observability,
                        record_diagnostics=True,
                        trial_seed=base_seed + i)
        dist_series = res['diag']['dist']
        min_dists.append(float(np.min(dist_series)) if dist_series else float('nan'))
        caught.append(1 if res['caught'] else 0)
        # Catch radius reflects the predator-side body genes after the budget
        pred = Agent(preds[i], 'predator', controller, observability=observability)
        catch_radii.append(pred.effective_catch_dist)

    min_dists   = np.array(min_dists,   dtype=np.float32)
    catch_radii = np.array(catch_radii, dtype=np.float32)
    caught      = np.array(caught,      dtype=np.int32)

    # Fraction of trials in the chase-evasion window
    in_window = ((min_dists > catch_radii) &
                 (min_dists <= 3.0 * catch_radii))
    # Fraction within near-miss escape (1× < min_dist ≤ 2×)
    near_miss = ((min_dists > catch_radii) &
                 (min_dists <= 2.0 * catch_radii))
    # Trivial-engagement (predator never closer than 5× catch_r — likely never engaged)
    never_engaged = min_dists > 5.0 * catch_radii

    return {
        'T':              t_value,
        'n_trials':       n_trials,
        'catch_rate':     float(caught.mean()),
        'window_frac':    float(in_window.mean()),
        'near_miss_frac': float(near_miss.mean()),
        'never_eng_frac': float(never_engaged.mean()),
        'min_dist_med':   float(np.median(min_dists)),
        'mean_catch_r':   float(catch_radii.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--t-values', default='0.0,2.0,2.2,2.4,2.5,2.6,2.8,3.0,3.5,4.0',
                    help='comma-separated PP_STAT_BUDGET values to sweep')
    ap.add_argument('--n-trials', type=int, default=100,
                    help='random-genome trials per T value')
    ap.add_argument('--controller', default='mlp',
                    help='controller to use for the random-genome eval')
    ap.add_argument('--observability', default='partial', choices=['full', 'partial'])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--output', default='./calibration.png')
    args = ap.parse_args()

    ts = [float(x) for x in args.t_values.split(',')]
    rows = []
    print(f"\nCalibration sweep — {len(ts)} T-values × {args.n_trials} trials\n")
    print(f"{'T':>6} {'catch':>7} {'window':>8} {'near':>7} {'never':>7} {'med_md':>8} {'catch_r':>8}")
    print("-" * 60)
    for t in ts:
        row = _run_eval(t, args.n_trials, args.controller,
                        args.observability, args.seed)
        rows.append(row)
        print(f"{row['T']:>6.2f} {row['catch_rate']:>7.2f} "
              f"{row['window_frac']:>8.3f} {row['near_miss_frac']:>7.3f} "
              f"{row['never_eng_frac']:>7.3f} {row['min_dist_med']:>8.1f} "
              f"{row['mean_catch_r']:>8.1f}")

    # Pick the T that maximizes the chase-evasion window fraction
    best = max(rows, key=lambda r: r['window_frac'])
    print(f"\nRecommended PP_STAT_BUDGET = {best['T']:.2f}  "
          f"(window_frac={best['window_frac']:.3f}, "
          f"catch_rate={best['catch_rate']:.2f})")

    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
    ts_a       = [r['T'] for r in rows]
    ax.plot(ts_a, [r['window_frac']    for r in rows], '-o', label='chase-evasion window (1<md≤3)')
    ax.plot(ts_a, [r['near_miss_frac'] for r in rows], '-s', label='near-miss (1<md≤2)')
    ax.plot(ts_a, [r['catch_rate']     for r in rows], '-^', label='catch rate', alpha=0.6)
    ax.plot(ts_a, [r['never_eng_frac'] for r in rows], '-x', label='never-engaged (md>5)', alpha=0.6)
    ax.axvline(best['T'], color='red', ls='--', lw=0.8, alpha=0.6,
               label=f'pick T={best["T"]}')
    ax.set_xlabel('PP_STAT_BUDGET (T)')
    ax.set_ylabel('Fraction of trials / catch rate')
    ax.set_title(f'Stat-budget calibration ({args.controller}/{args.observability}, '
                 f'random genomes, n={args.n_trials})')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
