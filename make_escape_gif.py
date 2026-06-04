"""
make_escape_gif.py

Render a chase GIF specifically for trials where the *prey escapes* the
full episode (no catch). Useful for the talk — we want to *show* that the
arena is contestable, not just claim it.

Strategy: iterate over spawn seeds, run trials until we find one where
caught=False, render that trial as a GIF. Picks the replicate by lowest
catch-rate by default (so escapes are common).

Usage:
    # Auto-pick a low-catch Hebbian replicate (escapes most common there)
    python3 make_escape_gif.py

    # Pick a specific replicate
    python3 make_escape_gif.py --controller esn --replicate 0 --observability partial

    # Try many seeds and pick the most-dramatic escape (longest separation
    # at the end)
    python3 make_escape_gif.py --best-of 20
"""

import os
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, PillowWriter

from simulation import (
    ARENA, CATCH_DIST, CONTROLLER_REGISTRY, OBSTACLES,
    parse_body_genes, apply_body_constraints, N_BODY_GENES, run_trial,
)


RESULTS_ROOT = "./results"
OUT_ROOT     = os.path.join(RESULTS_ROOT, "analysis")

PRED_COLOR = '#e24b4a'
PREY_COLOR = '#3fb950'
BG_COLOR   = '#fafafa'
TRAIL_LEN  = 60


def find_lowest_catch_rep(observability: str = 'partial',
                          controller: str | None = None) -> tuple[str, int, float]:
    """
    Scan results/analysis/<obs>/behaviour.csv and pick the (ctrl, rep) with
    the lowest catch_rate — best chance of finding an escape quickly.
    """
    csv_path = os.path.join(OUT_ROOT, observability, "behaviour.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"No behaviour.csv at {csv_path} — run analysis.py first.")
    best = None
    for row in csv.DictReader(open(csv_path)):
        if row['role'] != 'predator': continue
        if controller and row['controller'] != controller: continue
        cr = float(row['catch_rate'])
        if best is None or cr < best[2]:
            best = (row['controller'], int(row['replicate']), cr)
    if best is None:
        raise RuntimeError("No matching rows in behaviour.csv")
    return best


def find_escape_trial(pred_g, prey_g, controller, observability,
                      n_steps: int, n_attempts: int,
                      best_of: int = 1, base_seed: int = 0,
                      catch_dist: float = 15.0,
                      near_miss_threshold_mult: float = 4.0):
    """
    Find a *dramatic* escape: prey survived, predator got within
    near_miss_threshold (catch_dist * mult) at some point, AND the chase
    didn't end with prey immediately escaping (the close call should be
    a real one, not a fluke at trial start).

    Scoring: among trials where (1) prey escapes AND (2) min-dist was below
    near_miss_threshold, prefer the LOWEST min-dist (closest call) with a
    secondary preference for larger end-separation.

    Returns (result_dict, seed_used, metrics) or (None, None, None) if no
    near-miss escape found.
    """
    near_miss_thresh = catch_dist * near_miss_threshold_mult
    candidates = []           # (seed, min_dist, min_dist_step, end_dist, res)
    all_escapes = 0

    for k in range(n_attempts):
        seed = base_seed + k
        np.random.seed(seed)
        res = run_trial(pred_g, prey_g, n_steps=n_steps, render=True,
                        pred_controller=controller,
                        prey_controller=controller,
                        observability=observability,
                        record_diagnostics=True)
        if res['caught']:
            continue
        all_escapes += 1

        dists = res.get('diag', {}).get('dist', [])
        if not dists:
            continue
        # Ignore the first ~15 steps (initial separation is set by spawn,
        # not by anything the predator did)
        warm = 15
        if len(dists) <= warm:
            continue
        d_post_warm = np.array(dists[warm:])
        min_dist = float(d_post_warm.min())
        min_step = int(d_post_warm.argmin()) + warm
        end_dist = float(np.mean(dists[-10:]))

        if min_dist <= near_miss_thresh:
            candidates.append((seed, min_dist, min_step, end_dist, res))

    if not candidates:
        return None, None, None

    # Drama score: we want
    #   1. a real near-miss (low min_dist)
    #   2. the close call MID-TRIAL, not at the buzzer (else it reads as
    #      "the predator was about to win when time ran out", not as an escape)
    #   3. the prey actually getting away afterward (large end_dist)
    #
    # We score = (end_dist - min_dist) * mid_trial_weight(min_step) and pick
    # the maximum. mid_trial_weight is a triangle that peaks at the middle of
    # the trial and tapers to 0 at the buzzer.
    def mid_trial_weight(step: int) -> float:
        # Penalise close calls in the last 20% of the trial; reward middle.
        frac = step / max(n_steps - 1, 1)
        if frac >= 0.85:
            return 0.05           # almost no credit — buzzer-beater
        # Triangle peaking at 0.45
        return max(0.0, 1.0 - abs(frac - 0.45) / 0.55)

    def drama(cand):
        seed, min_dist, min_step, end_dist, _ = cand
        gap = max(0.0, end_dist - min_dist)   # how much the prey pulled away
        return gap * mid_trial_weight(min_step)

    candidates.sort(key=drama, reverse=True)
    seed, min_dist, min_step, end_dist, res = candidates[0]
    score = drama(candidates[0])
    print(f"  Picked seed={seed}  "
          f"min_dist={min_dist:.1f} (step {min_step}/{n_steps})  "
          f"end_dist={end_dist:.1f}  drama-score={score:.1f}  "
          f"({len(candidates)} near-miss escapes of {all_escapes} total escapes "
          f"in {n_attempts} attempts)")
    return res, seed, {'min_dist': min_dist, 'min_step': min_step,
                       'end_dist': end_dist, 'drama_score': score}


def render_gif(frames, caught, controller, observability,
               catch_dist, out_path, fps=20):
    fig, ax = plt.subplots(figsize=(6, 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, ARENA); ax.set_ylim(0, ARENA)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#cccccc')

    # Obstacles
    for cx, cy, r in OBSTACLES:
        ax.add_patch(plt.Circle((cx, cy), r, color='#c9ccd1', ec='#9aa0a6',
                                lw=0.8, zorder=1))

    title = (f"{controller}  ·  observability={observability}  ·  "
             f"{'CAUGHT' if caught else 'PREY ESCAPED'}")
    ax.set_title(title, fontsize=12, fontweight='bold',
                 color='#2a7a3a' if not caught else '#b03030')

    pred_dot = plt.Circle((0, 0), 10, color=PRED_COLOR, zorder=5)
    prey_dot = plt.Circle((0, 0), 9,  color=PREY_COLOR, zorder=5)
    catch_ring = plt.Circle((0, 0), catch_dist, fill=False,
                            ec=PRED_COLOR, ls='--', lw=0.8, alpha=0.4, zorder=3)
    ax.add_patch(pred_dot); ax.add_patch(prey_dot); ax.add_patch(catch_ring)

    pred_trail, = ax.plot([], [], color=PRED_COLOR, lw=1.4, alpha=0.55, zorder=2)
    prey_trail, = ax.plot([], [], color=PREY_COLOR, lw=1.4, alpha=0.55, zorder=2)

    ax.legend(handles=[
        mpatches.Patch(color=PRED_COLOR, label='predator'),
        mpatches.Patch(color=PREY_COLOR, label='prey')
    ], loc='upper right', fontsize=9, framealpha=0.85)

    step_text = ax.text(0.02, 0.97, "", transform=ax.transAxes,
                        fontsize=9, va='top', color='#555')

    def update(i):
        (px, py), (yx, yy) = frames[i]
        pred_dot.center = (px, py); catch_ring.center = (px, py)
        prey_dot.center = (yx, yy)
        lo = max(0, i - TRAIL_LEN)
        pxs = [f[0][0] for f in frames[lo:i+1]]
        pys = [f[0][1] for f in frames[lo:i+1]]
        yxs = [f[1][0] for f in frames[lo:i+1]]
        yys = [f[1][1] for f in frames[lo:i+1]]
        pred_trail.set_data(pxs, pys); prey_trail.set_data(yxs, yys)
        sep = float(np.hypot(px - yx, py - yy))
        step_text.set_text(f"step {i+1}/{len(frames)}   dist {sep:.0f}")
        return pred_dot, prey_dot, catch_ring, pred_trail, prey_trail, step_text

    anim = FuncAnimation(fig, update, frames=len(frames),
                         interval=1000/fps, blit=True)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller",   type=str, default=None,
                        choices=list(CONTROLLER_REGISTRY))
    parser.add_argument("--replicate",    type=int, default=None)
    parser.add_argument("--observability", type=str, default='partial',
                        choices=['full', 'partial'])
    parser.add_argument("--steps",        type=int, default=400)
    parser.add_argument("--fps",          type=int, default=20)
    parser.add_argument("--attempts",     type=int, default=30,
                        help="how many seeds to try before giving up")
    parser.add_argument("--best-of",      type=int, default=8,
                        help="among first N escapes found, pick best by final separation")
    parser.add_argument("--base-seed",    type=int, default=0)
    parser.add_argument("--near-miss-mult", type=float, default=4.0,
                        help="require min_dist <= catch_dist * mult during trial "
                             "(default 4.0 ≈ 60 px — a real near-miss)")
    parser.add_argument("--out",          type=str, default=None)
    parser.add_argument("--results-root", type=str, default=None,
                        help="override results dir (e.g. ./results_v3_flip)")
    args = parser.parse_args()

    if args.results_root is not None:
        import sys as _sys
        _mod = _sys.modules[__name__]
        _mod.RESULTS_ROOT = args.results_root
        _mod.OUT_ROOT     = os.path.join(args.results_root, "analysis")

    # Auto-pick the lowest-catch (ctrl, rep) if not specified
    if args.controller is None or args.replicate is None:
        ctrl, rep, cr = find_lowest_catch_rep(args.observability,
                                              args.controller)
        print(f"Auto-picked lowest-catch replicate: "
              f"{ctrl} rep{rep}  (catch_rate={cr:.3f})")
        args.controller = args.controller or ctrl
        args.replicate  = args.replicate if args.replicate is not None else rep

    suffix = "" if args.observability == 'full' else "_partial"
    run_dir = f"{RESULTS_ROOT}/{args.controller}{suffix}_rep{args.replicate}"
    pred_g = np.load(os.path.join(run_dir, "pred_champion.npy"))
    prey_g = np.load(os.path.join(run_dir, "prey_champion.npy"))

    # Predator catch-radius for the dashed ring on the GIF
    pred_traits = apply_body_constraints(
        parse_body_genes(np.array(pred_g[:N_BODY_GENES])))
    catch_dist = CATCH_DIST * pred_traits['catch_radius']

    print(f"Searching for a near-miss escape ({args.attempts} attempts max)...")
    res, seed, metrics = find_escape_trial(
        pred_g, prey_g,
        args.controller, args.observability,
        n_steps=args.steps,
        n_attempts=args.attempts,
        best_of=args.best_of,
        base_seed=args.base_seed,
        catch_dist=catch_dist,
        near_miss_threshold_mult=args.near_miss_mult,
    )
    if res is None:
        print(f"\nNo *near-miss* escape found in {args.attempts} attempts. "
              f"Try a different replicate, raise --attempts, or raise "
              f"--near-miss-mult (currently {args.near_miss_mult}× catch_dist).")
        return

    out_dir = os.path.join(OUT_ROOT, args.observability, "chases")
    os.makedirs(out_dir, exist_ok=True)
    out_path = args.out or os.path.join(
        out_dir,
        f"escape_{args.controller}_rep{args.replicate}_seed{seed}_min{int(metrics['min_dist'])}.gif")

    print(f"Rendering escape GIF → {out_path}")
    render_gif(res['frames'], res['caught'],
               args.controller, args.observability,
               catch_dist, out_path, fps=args.fps)
    print(f"Done. {len(res['frames'])} frames at {args.fps} fps.")


if __name__ == "__main__":
    main()
