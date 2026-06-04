"""
analysis_trajectory.py

Intermediate-generation analysis pipeline (v3 critique #5).

In v2, analysis only ever ran on the *final-generation champion* per replicate,
discarding 99% of the evolutionary trajectory. v3 adds population snapshots
(evolution_gym.py --snapshot-every N) and this script reads them to answer:

    *When* does the behavioural divergence between substrates first appear?
    Is the morphology-null/behaviour-significant split visible at gen 50?
    Gen 100? Or only after near-convergence?

It walks results/<controller>_..._rep<N>/populations/ and runs the same
PERMANOVA pipeline at each saved generation, then plots variance ratios and
BH-corrected p-values vs generation. If the behavioural difference is already
significant at gen 50, the substrates diverge early; if only at gen 200,
it's a late-convergence effect that more compute might smooth away.

Usage:
    python3 analysis_trajectory.py --observability partial
    python3 analysis_trajectory.py --observability partial \
        --results-root ./results_v3 --output trajectory.png
"""

import os
import re
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from simulation import (
    CONTROLLER_REGISTRY, N_BODY_GENES, TRAIT_KEYS,
    parse_body_genes, apply_body_constraints,
)

# v4: build the controller-name alternation dynamically — a plain `[a-zA-Z0-9]+`
# regex silently dropped `mod_hebbian` (greedy match stopped at `mod`). Same bug
# as analysis.py:Bug G. Sort longest-first so `mod_hebbian` is tried before
# `hebbian`.
_CTRL_ALT = "|".join(sorted(map(re.escape, CONTROLLER_REGISTRY.keys()), key=len, reverse=True))
_RUN_DIR_RE = re.compile(
    rf"^(?P<ctrl>{_CTRL_ALT})(?:_(?P<obs>partial))?(?:_(?P<opt>openai-es))?_rep(?P<rep>\d+)$"
)


def _trait_vec(genome):
    """5-dim morphology vector from a full genome."""
    body = genome[:N_BODY_GENES]
    traits = apply_body_constraints(parse_body_genes(body))
    return np.array([traits[k] for k in TRAIT_KEYS], dtype=np.float32)


def _discover_snapshot_runs(root, observability):
    runs = {c: {} for c in CONTROLLER_REGISTRY}
    for path in sorted(glob.glob(os.path.join(root, "*_rep*"))):
        if not os.path.isdir(path):
            continue
        m = _RUN_DIR_RE.match(os.path.basename(path))
        if not m:
            continue
        ctrl = m.group('ctrl')
        obs  = m.group('obs') or 'full'
        if ctrl not in CONTROLLER_REGISTRY or obs != observability:
            continue
        pop_dir = os.path.join(path, "populations")
        if not os.path.isdir(pop_dir):
            continue
        rep = int(m.group('rep'))
        snaps = sorted(glob.glob(os.path.join(pop_dir, "gen_*.npz")))
        if snaps:
            runs[ctrl][rep] = snaps
    return runs


def _permanova(groups, n_perm=999, rng=None):
    """Lightweight PERMANOVA on squared-Euclidean distances.

    Returns (pseudo_F, p_value, variance_ratio). `groups` is a list of
    (n_i, d)-arrays — one per group.
    """
    rng = rng or np.random.default_rng(0)
    all_pts = np.vstack(groups)
    labels  = np.concatenate(
        [np.full(len(g), i) for i, g in enumerate(groups)])

    def stats(pts, labs):
        grand = pts.mean(axis=0)
        ss_t  = ((pts - grand) ** 2).sum()
        ss_w  = 0.0
        for k in np.unique(labs):
            g = pts[labs == k]
            ss_w += ((g - g.mean(axis=0)) ** 2).sum()
        ss_b = ss_t - ss_w
        a    = len(np.unique(labs))
        n    = len(pts)
        f    = (ss_b / (a - 1)) / (ss_w / (n - a) + 1e-12)
        vr   = ss_b / (ss_w + 1e-12)
        return f, vr

    f_obs, vr_obs = stats(all_pts, labels)
    n_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(labels)
        f_p, _ = stats(all_pts, perm)
        if f_p >= f_obs:
            n_ge += 1
    p = (n_ge + 1) / (n_perm + 1)
    return float(f_obs), float(p), float(vr_obs)


def _analyse_checkpoint(runs, role='predator', n_perm=999):
    """For each snapshot generation present in *all* controllers' runs,
    collect per-replicate champion trait vectors and run PERMANOVA across
    controllers. Returns: { gen: {'p': p, 'vr': vr, 'F': f} }."""
    gens_per_ctrl = {}
    for ctrl, reps in runs.items():
        gen_set = None
        for snaps in reps.values():
            g = {int(os.path.basename(s).split('_')[1].split('.')[0])
                 for s in snaps}
            gen_set = g if gen_set is None else gen_set & g
        gens_per_ctrl[ctrl] = gen_set or set()
    common = set.intersection(*gens_per_ctrl.values()) if gens_per_ctrl else set()
    if not common:
        return {}

    out = {}
    pop_key = 'pred_pop' if role == 'predator' else 'prey_pop'
    fit_key = 'pred_fit' if role == 'predator' else 'prey_fit'

    for gen in sorted(common):
        groups = []
        for ctrl in CONTROLLER_REGISTRY:
            vecs = []
            for snaps in runs[ctrl].values():
                snap_path = next((s for s in snaps if f"gen_{gen:04d}" in s), None)
                if snap_path is None:
                    continue
                data = np.load(snap_path)
                fits = data[fit_key]
                champ = data[pop_key][int(np.argmax(fits))]
                vecs.append(_trait_vec(champ))
            if vecs:
                groups.append(np.vstack(vecs))
        if len(groups) >= 2 and all(len(g) >= 2 for g in groups):
            f, p, vr = _permanova(groups, n_perm=n_perm)
            out[gen] = {'F': f, 'p': p, 'vr': vr,
                        'n_per_group': [len(g) for g in groups]}
    return out


def _plot_trajectory(traj_pred, traj_prey, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, traj, title in [(axes[0], traj_pred, 'Predator morphology'),
                            (axes[1], traj_prey, 'Prey morphology')]:
        if not traj:
            ax.text(0.5, 0.5, '(no common snapshots)',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title); continue
        gens = sorted(traj)
        vrs  = [traj[g]['vr'] for g in gens]
        ps   = [traj[g]['p']  for g in gens]
        ax.plot(gens, vrs, color='#3fb950', lw=2.0, marker='o',
                label='variance ratio')
        ax.set_xlabel('Generation'); ax.set_ylabel('Variance ratio (B/W)')
        ax.set_title(title); ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(gens, ps, color='#f85149', lw=1.4, ls='--',
                 marker='s', label='p-value')
        ax2.axhline(0.05, color='#888', lw=0.8, ls=':')
        ax2.set_ylabel('PERMANOVA p (lower better)')
        ax2.set_ylim(0, 1)
        lines, labels = ax.get_legend_handles_labels()
        l2, lab2 = ax2.get_legend_handles_labels()
        ax.legend(lines + l2, labels + lab2, loc='upper right', fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--observability', default='partial', choices=['full', 'partial'])
    ap.add_argument('--results-root', default='./results')
    ap.add_argument('--output', default=None)
    ap.add_argument('--n-perm', type=int, default=999)
    args = ap.parse_args()

    runs = _discover_snapshot_runs(args.results_root, args.observability)
    n_runs = {c: len(r) for c, r in runs.items()}
    print(f"Discovered snapshot runs per controller: {n_runs}")
    if not any(n_runs.values()):
        print("No populations/ snapshots found. Re-run training with"
              "  --snapshot-every 25  (or similar).")
        return

    traj_pred = _analyse_checkpoint(runs, role='predator', n_perm=args.n_perm)
    traj_prey = _analyse_checkpoint(runs, role='prey',     n_perm=args.n_perm)

    out_path = args.output or os.path.join(
        args.results_root, 'analysis', args.observability, 'trajectory.png')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    _plot_trajectory(traj_pred, traj_prey, out_path)
    print(f"Wrote {out_path}")

    summary = []
    for label, traj in [('predator', traj_pred), ('prey', traj_prey)]:
        for gen, r in sorted(traj.items()):
            summary.append(
                f"  gen {gen:>4}  {label:<8}  F={r['F']:.2f}  "
                f"p={r['p']:.3f}  VR={r['vr']:.3f}  n={r['n_per_group']}")
    if summary:
        print("\nTrajectory PERMANOVA summary:")
        print("\n".join(summary))


if __name__ == "__main__":
    main()
