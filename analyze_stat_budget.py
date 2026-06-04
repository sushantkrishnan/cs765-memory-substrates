"""
analyze_stat_budget.py

Compare the stat-budget smoke run (results_budget/) against the n=20 partial
baseline (results/). Asks three questions:

  1. Do champions specialise?  (raw stat distributions; PCA spread)
  2. Did the catch-saturation regime change?  (catch rate per replicate)
  3. Is there a real chase-evasion window?  (min-dist distribution for
     caught vs escaped trials)

Sets PP_STAT_BUDGET={BUDGET_VALUE} in this process before importing simulation so that
the budget champions are interpreted correctly (the saved genomes are raw
floats; the budget is applied during trait evaluation).

Run with:
  PP_STAT_BUDGET={BUDGET_VALUE} python3 analyze_stat_budget.py
"""

import os
import argparse

# Parse args BEFORE importing simulation so we can set PP_STAT_BUDGET
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--budget-value", type=float, default=2.0)
_pre.add_argument("--budget-root",  type=str, default="./results_budget")
_args_pre, _ = _pre.parse_known_args()
os.environ["PP_STAT_BUDGET"] = str(_args_pre.budget_value)

import glob
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import simulation as S
from simulation import (
    Agent, run_trial, parse_body_genes, apply_body_constraints,
    N_BODY_GENES, CATCH_DIST, TRAIT_RANGES, STAT_BUDGET_KEYS,
)

BUDGET_ROOT   = _args_pre.budget_root
BASELINE_ROOT = "./results"
OUT_DIR       = os.path.join(BUDGET_ROOT, "analysis")
BUDGET_VALUE  = _args_pre.budget_value

N_PROBE_TRIALS = 25
TRIAL_STEPS    = 300

PALETTE = {'hebbian': '#e24b4a', 'esn': '#3b82f6', 'mlp': '#555555'}


def discover_runs(root: str):
    runs = []
    rex = re.compile(r"^(?P<ctrl>[a-z]+)_partial_rep(?P<rep>\d+)$")
    for path in sorted(glob.glob(os.path.join(root, "*_partial_rep*"))):
        m = rex.match(os.path.basename(path))
        if not m: continue
        if not (os.path.exists(os.path.join(path, "pred_champion.npy")) and
                os.path.exists(os.path.join(path, "prey_champion.npy"))):
            continue
        runs.append((m.group('ctrl'), int(m.group('rep')), path))
    return runs


def effective_traits(genome):
    """Return body-constrained (and budget-scaled if env is set) traits."""
    return apply_body_constraints(parse_body_genes(genome[:N_BODY_GENES]))


def probe_pair(pred_g, prey_g, controller, observability='partial'):
    """Run N trials, return list of {caught, min_dist, catch_r}."""
    pred_t = effective_traits(pred_g)
    catch_r = CATCH_DIST * pred_t['catch_radius']

    trials = []
    for k in range(N_PROBE_TRIALS):
        np.random.seed(200 + k)
        res = run_trial(pred_g, prey_g, n_steps=TRIAL_STEPS,
                        pred_controller=controller,
                        prey_controller=controller,
                        observability=observability,
                        record_diagnostics=True)
        dists = np.asarray(res['diag']['dist'])
        min_d = float(dists[10:].min()) if len(dists) > 10 else float('inf')
        trials.append({'caught': res['caught'],
                       'min_dist': min_d,
                       'catch_r':  catch_r})
    return trials


def collect(root, label):
    """Load all (ctrl, rep) champions from root, run probe trials."""
    print(f"\n=== {label} ({root}) ===")
    runs = discover_runs(root)
    if not runs:
        print(f"  No runs found.")
        return None

    rows = []
    for ctrl, rep, path in runs:
        pred_g = np.load(os.path.join(path, "pred_champion.npy"))
        prey_g = np.load(os.path.join(path, "prey_champion.npy"))
        pred_t = effective_traits(pred_g)
        prey_t = effective_traits(prey_g)

        trials = probe_pair(pred_g, prey_g, ctrl)
        catch_rate = sum(t['caught'] for t in trials) / len(trials)
        print(f"  {ctrl:8s} rep{rep:>2d}  "
              f"pred(speed={pred_t['speed_mult']:.2f} turn={pred_t['turn_mult']:.2f} "
              f"sensor={pred_t['sensor_range']:.2f} catch_r={pred_t['catch_radius']:.2f})  "
              f"catch_rate={catch_rate:.2f}")

        rows.append({
            'controller': ctrl, 'replicate': rep, 'label': label,
            'pred_traits': pred_t, 'prey_traits': prey_t,
            'trials': trials, 'catch_rate': catch_rate,
        })
    return rows


def plot_stat_distributions(budget_rows, baseline_rows, out_path):
    """Per-controller bar chart of effective predator stats: budget vs baseline."""
    stats = ['speed_mult', 'turn_mult', 'sensor_range', 'catch_radius']
    fig, axes = plt.subplots(1, len(stats), figsize=(4 * len(stats), 4.5))

    ctrls = ('hebbian', 'esn', 'mlp')
    x = np.arange(len(ctrls))
    w = 0.35

    for ax, stat in zip(axes, stats):
        base_means = []
        bud_means  = []
        base_stds  = []
        bud_stds   = []
        for c in ctrls:
            base = [r['pred_traits'][stat] for r in baseline_rows
                    if r['controller'] == c]
            bud  = [r['pred_traits'][stat] for r in budget_rows
                    if r['controller'] == c]
            base_means.append(np.mean(base) if base else 0)
            bud_means.append(np.mean(bud) if bud else 0)
            base_stds.append(np.std(base) if base else 0)
            bud_stds.append(np.std(bud) if bud else 0)

        ax.bar(x - w/2, base_means, w, yerr=base_stds, capsize=3,
               label='baseline (no budget)',
               color=[PALETTE.get(c, '#888') for c in ctrls],
               alpha=0.5, edgecolor='black')
        ax.bar(x + w/2, bud_means, w, yerr=bud_stds, capsize=3,
               label=f'PP_STAT_BUDGET={BUDGET_VALUE}',
               color=[PALETTE.get(c, '#888') for c in ctrls],
               hatch='//', edgecolor='black')
        lo, hi = TRAIT_RANGES[stat]
        ax.axhline(hi, color='red', ls=':', lw=0.7, alpha=0.6, label='max')
        ax.set_xticks(x); ax.set_xticklabels(ctrls)
        ax.set_title(stat)
        ax.set_ylabel('effective stat')
        ax.grid(alpha=0.25, axis='y')

    axes[0].legend(fontsize=8, loc='upper left')
    fig.suptitle("Predator effective stats — baseline vs stat-budget",
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


def plot_min_dist_histogram(budget_rows, baseline_rows, out_path):
    """Min-dist of caught vs escaped trials — does budget open chase-evasion?"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)

    for ax, (rows, label) in zip(axes,
                                  [(baseline_rows, 'baseline (no budget)'),
                                   (budget_rows, f'PP_STAT_BUDGET={BUDGET_VALUE}')]):
        if rows is None:
            ax.set_title(f"{label}\n(no data)"); continue

        caught_mins = []; escape_mins = []
        for r in rows:
            for t in r['trials']:
                ratio = t['min_dist'] / t['catch_r']
                if t['caught']:
                    caught_mins.append(ratio)
                else:
                    escape_mins.append(ratio)

        bins = np.linspace(0, 20, 41)
        ax.hist(caught_mins, bins=bins, alpha=0.6, color='#b03030',
                label=f'caught (n={len(caught_mins)})', edgecolor='black')
        ax.hist(escape_mins, bins=bins, alpha=0.6, color='#2a7a3a',
                label=f'escaped (n={len(escape_mins)})', edgecolor='black')
        ax.axvline(1.0, color='red', ls='--', lw=1, alpha=0.7,
                   label='catch radius (1×)')
        ax.set_xlabel('trial min-dist  (× catch radius)')
        ax.set_ylabel('trials')
        ax.set_title(label)
        ax.legend(fontsize=9); ax.grid(alpha=0.25)
        ax.set_xlim(0, 20)

    fig.suptitle("Min-distance distribution: does the stat budget open a chase-evasion window?",
                 fontsize=12, fontweight='bold')
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


def plot_catch_rate_comparison(budget_rows, baseline_rows, out_path):
    ctrls = ('hebbian', 'esn', 'mlp')
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(ctrls)); w = 0.35

    base_means, base_stds, bud_means, bud_stds = [], [], [], []
    for c in ctrls:
        bcr = [r['catch_rate'] for r in baseline_rows if r['controller'] == c]
        ucr = [r['catch_rate'] for r in budget_rows if r['controller'] == c] if budget_rows else []
        base_means.append(np.mean(bcr) if bcr else 0)
        base_stds.append(np.std(bcr) if bcr else 0)
        bud_means.append(np.mean(ucr) if ucr else 0)
        bud_stds.append(np.std(ucr) if ucr else 0)

    ax.bar(x - w/2, base_means, w, yerr=base_stds, capsize=4,
           color=[PALETTE.get(c, '#888') for c in ctrls],
           alpha=0.5, label='baseline (no budget)')
    ax.bar(x + w/2, bud_means, w, yerr=bud_stds, capsize=4,
           color=[PALETTE.get(c, '#888') for c in ctrls],
           hatch='//', label=f'PP_STAT_BUDGET={BUDGET_VALUE}')
    ax.set_xticks(x); ax.set_xticklabels(ctrls)
    ax.set_ylabel('catch rate')
    ax.set_ylim(0, 1.05); ax.set_title("Catch rate — baseline vs stat budget")
    ax.legend(fontsize=9); ax.grid(alpha=0.25, axis='y')
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"PP_STAT_BUDGET = {S.PP_STAT_BUDGET}")

    # Probe the budget runs with the budget enabled (this process)
    budget_rows = collect(BUDGET_ROOT, f"PP_STAT_BUDGET={BUDGET_VALUE}")

    # For baseline, we want to read the existing rep0/1/2 partial champions
    # with PP_STAT_BUDGET=0 — but we already set it to 2.0 in this process.
    # Fix: temporarily disable for baseline by re-evaluating with budget off.
    print("\n[switching to baseline interpretation: PP_STAT_BUDGET=0]")
    S.PP_STAT_BUDGET = 0.0
    # We use baseline rep0/1/2 only — matching the budget smoke run scope.
    baseline_runs_all = discover_runs(BASELINE_ROOT)
    baseline_runs = [(c, r, p) for c, r, p in baseline_runs_all if r in (0, 1, 2)]
    print(f"\n=== baseline (no budget, reps 0/1/2 only) ===")
    baseline_rows = []
    for ctrl, rep, path in baseline_runs:
        pred_g = np.load(os.path.join(path, "pred_champion.npy"))
        prey_g = np.load(os.path.join(path, "prey_champion.npy"))
        pred_t = effective_traits(pred_g)
        prey_t = effective_traits(prey_g)
        trials = probe_pair(pred_g, prey_g, ctrl)
        cr = sum(t['caught'] for t in trials) / len(trials)
        print(f"  {ctrl:8s} rep{rep:>2d}  "
              f"pred(speed={pred_t['speed_mult']:.2f} turn={pred_t['turn_mult']:.2f} "
              f"sensor={pred_t['sensor_range']:.2f} catch_r={pred_t['catch_radius']:.2f})  "
              f"catch_rate={cr:.2f}")
        baseline_rows.append({'controller': ctrl, 'replicate': rep,
                              'label': 'baseline',
                              'pred_traits': pred_t, 'prey_traits': prey_t,
                              'trials': trials, 'catch_rate': cr})

    if not budget_rows or not baseline_rows:
        print("\nNeed both sets of runs to compare.")
        return

    print("\n=== plotting ===")
    plot_stat_distributions(budget_rows, baseline_rows,
                            os.path.join(OUT_DIR, "stat_distributions.png"))
    plot_min_dist_histogram(budget_rows, baseline_rows,
                            os.path.join(OUT_DIR, "min_dist_comparison.png"))
    plot_catch_rate_comparison(budget_rows, baseline_rows,
                               os.path.join(OUT_DIR, "catch_rate_comparison.png"))

    # Compact text summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for label, rows in [("baseline (no budget, n=3 each)", baseline_rows),
                        (f"PP_STAT_BUDGET={BUDGET_VALUE} (n=3 each)", budget_rows)]:
        print(f"\n{label}")
        for c in ('hebbian', 'esn', 'mlp'):
            crs = [r['catch_rate'] for r in rows if r['controller'] == c]
            if crs:
                print(f"  {c:8s}  catch_rate mean={np.mean(crs):.3f}  "
                      f"per-rep={[round(x,2) for x in crs]}")
        # Engagement → catch probability
        within_1x = 0; within_2x = 0; catches_1x = 0; catches_2x = 0
        for r in rows:
            for t in r['trials']:
                ratio = t['min_dist'] / t['catch_r']
                if ratio <= 1.0:
                    within_1x += 1
                    if t['caught']: catches_1x += 1
                if ratio <= 2.0:
                    within_2x += 1
                    if t['caught']: catches_2x += 1
        if within_1x:
            print(f"  P(catch | min_dist ≤ 1× catch_r) = "
                  f"{catches_1x}/{within_1x} = {catches_1x/within_1x:.3f}")
        if within_2x:
            print(f"  P(catch | min_dist ≤ 2× catch_r) = "
                  f"{catches_2x}/{within_2x} = {catches_2x/within_2x:.3f}")


if __name__ == "__main__":
    main()
