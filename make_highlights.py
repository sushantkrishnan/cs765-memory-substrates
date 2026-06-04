"""
make_highlights.py

Picks top-10 predators, top-10 prey, top-10 drama chases from a sweep
and renders them as GIFs to <results-root>/analysis/<obs>/highlights/.

Top predators = highest catch rate against co-evolved prey.
Top prey      = lowest catch rate against co-evolved predator, EXCLUDING
                pairs that look like disengagement (mean_catch_step ≈ trial
                length AND catch_rate < 0.05). Those are non-chases.
Top drama     = catch happens but late — high mean_catch_step among pairs
                with catch_rate >= 0.4 (real catches, sustained chase).

Usage:
    python make_highlights.py --results-root ./results_v3_full_n20 \\
        --observability partial --steps 600
"""

import os
import csv
import argparse
import numpy as np

from simulation import CONTROLLER_REGISTRY
import make_chase_gif as mcg


def load_behaviour(csv_path):
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        # v4 renamed the column from `mean_catch_step` to
        # `mean_catch_step_caught` (the v4 PERMANOVA matrix change in 1.8).
        # Tolerate both so this script works on v3 and v4 sweeps.
        catch_step_col = ('mean_catch_step_caught'
                          if 'mean_catch_step_caught' in (reader.fieldnames or [])
                          else 'mean_catch_step')
        for r in reader:
            rows.append({
                'controller': r['controller'],
                'replicate': int(r['replicate']),
                'role': r['role'],
                'catch_rate': float(r['catch_rate']),
                'mean_catch_step': float(r[catch_step_col]),
            })
    pairs = {}
    for r in rows:
        key = (r['controller'], r['replicate'])
        pairs.setdefault(key, {})[r['role']] = r
    out = []
    for (ctrl, rep), d in pairs.items():
        if 'predator' not in d:
            continue
        out.append({
            'controller': ctrl,
            'replicate': rep,
            'catch_rate': d['predator']['catch_rate'],
            'mean_catch_step': d['predator']['mean_catch_step'],
        })
    return out


def pick_top(rows, key, n=10, reverse=True, filt=None):
    rs = [r for r in rows if (filt is None or filt(r))]
    rs.sort(key=key, reverse=reverse)
    return rs[:n]


def run_dir(root, ctrl, obs, rep):
    suffix = "" if obs == "full" else "_partial"
    return os.path.join(root, f"{ctrl}{suffix}_rep{rep}")


def render_pick(pick, root, obs, out_dir, label, idx, steps, fps):
    rd = run_dir(root, pick['controller'], obs, pick['replicate'])
    pred_g = np.load(os.path.join(rd, "pred_champion.npy"))
    prey_g = np.load(os.path.join(rd, "prey_champion.npy"))
    fname = (f"{idx:02d}_{label}_{pick['controller']}_rep{pick['replicate']}"
             f"_cr{pick['catch_rate']:.2f}_t{int(pick['mean_catch_step'])}.gif")
    out_path = os.path.join(out_dir, fname)
    print(f"  [{label} #{idx:02d}] {pick['controller']} rep{pick['replicate']:>2}  "
          f"catch={pick['catch_rate']:.2f} t={pick['mean_catch_step']:.0f}  → {fname}")
    trial_seed = (1000 + pick['replicate']) * 31 + idx * 7
    # v4: replicate_seed matches training (= 1000 + rep). Critical for ESN —
    # without it the gif renders against the v3 shared reservoir and the
    # champion looks broken. Bug A applies here too.
    mcg.render_gif(pred_g, prey_g, pick['controller'], obs, out_path,
                   n_steps=steps, fps=fps, trial_seed=trial_seed,
                   replicate_seed=1000 + pick['replicate'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", required=True)
    p.add_argument("--observability", default="partial",
                   choices=['full', 'partial'])
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--n", type=int, default=10)
    args = p.parse_args()

    obs_dir = os.path.join(args.results_root, "analysis", args.observability)
    csv_path = os.path.join(obs_dir, "behaviour.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(f"behaviour.csv not found at {csv_path} — run analysis.py first")

    rows = load_behaviour(csv_path)
    print(f"Loaded {len(rows)} (controller, replicate) pairs")

    top_pred = pick_top(rows, key=lambda r: r['catch_rate'], n=args.n, reverse=True)

    def is_real_chase(r):
        return not (r['catch_rate'] < 0.05 and r['mean_catch_step'] > args.steps * 0.95)
    top_prey = pick_top(rows, key=lambda r: r['catch_rate'], n=args.n,
                        reverse=False, filt=is_real_chase)

    def is_sustained_catch(r):
        return r['catch_rate'] >= 0.4
    top_drama = pick_top(rows, key=lambda r: r['mean_catch_step'], n=args.n,
                         reverse=True, filt=is_sustained_catch)

    out_root = os.path.join(obs_dir, "highlights")
    os.makedirs(out_root, exist_ok=True)
    pred_dir = os.path.join(out_root, "top_predators");   os.makedirs(pred_dir, exist_ok=True)
    prey_dir = os.path.join(out_root, "top_prey");        os.makedirs(prey_dir, exist_ok=True)
    drama_dir = os.path.join(out_root, "top_drama");      os.makedirs(drama_dir, exist_ok=True)

    print(f"\n=== Top {args.n} predators (highest catch rate) ===")
    for i, pick in enumerate(top_pred, 1):
        render_pick(pick, args.results_root, args.observability, pred_dir,
                    "pred", i, args.steps, args.fps)

    print(f"\n=== Top {args.n} prey (lowest catch rate, real chases only) ===")
    for i, pick in enumerate(top_prey, 1):
        render_pick(pick, args.results_root, args.observability, prey_dir,
                    "prey", i, args.steps, args.fps)

    print(f"\n=== Top {args.n} drama (sustained chases, latest catch) ===")
    for i, pick in enumerate(top_drama, 1):
        render_pick(pick, args.results_root, args.observability, drama_dir,
                    "drama", i, args.steps, args.fps)

    print(f"\nDone. {3 * args.n} GIFs in {out_root}")


if __name__ == "__main__":
    main()
