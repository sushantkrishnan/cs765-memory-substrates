"""
make_chase_gif.py

Render an animated GIF of the best champion pair chasing each other for each
(controller, replicate). Visceral presentation asset — drop into slides.

Usage:
    python make_chase_gif.py                          # all reps, both obs modes
    python make_chase_gif.py --observability partial  # just partial-obs reps
    python make_chase_gif.py --controller hebbian --replicate 0
"""

import os
import re
import glob
import argparse
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, PillowWriter

from simulation import (
    ARENA, CATCH_DIST, CONTROLLER_REGISTRY, OBSTACLES, get_obstacles,
    parse_body_genes, apply_body_constraints, N_BODY_GENES, run_trial,
)

RESULTS_ROOT = "./results"
OUT_ROOT     = os.path.join(RESULTS_ROOT, "analysis")

_RUN_DIR_RE  = re.compile(
    r"^(?P<ctrl>[a-zA-Z0-9]+)(?:_(?P<obs>partial))?(?:_(?P<opt>[a-zA-Z0-9-]+))?_rep(?P<rep>\d+)$"
)

PRED_COLOR  = '#e24b4a'
PREY_COLOR  = '#3fb950'
BG_COLOR    = '#fafafa'
TRAIL_LEN   = 40


def discover(observability: str):
    runs = []
    for path in sorted(glob.glob(os.path.join(RESULTS_ROOT, "*_rep*"))):
        m = _RUN_DIR_RE.match(os.path.basename(path))
        if not m: continue
        ctrl = m.group('ctrl'); obs = m.group('obs') or 'full'
        if ctrl not in CONTROLLER_REGISTRY: continue
        if observability != 'any' and obs != observability: continue
        rep = int(m.group('rep'))
        if (os.path.exists(os.path.join(path, "pred_champion.npy")) and
                os.path.exists(os.path.join(path, "prey_champion.npy"))):
            runs.append((ctrl, obs, rep, path))
    return runs


def render_gif(pred_g, prey_g, controller, observability, out_path,
               n_steps=400, fps=20, trial_seed=None, replicate_seed=None):
    """Run a single trial, render to an animated GIF.

    `replicate_seed` is load-bearing for v4 ESN champions — it determines
    which reservoir gets used. Pass `1000 + rep` to match training.
    """
    res = run_trial(pred_g, prey_g, n_steps=n_steps, render=True,
                    pred_controller=controller, prey_controller=controller,
                    observability=observability,
                    trial_seed=trial_seed,
                    replicate_seed=replicate_seed)
    frames = res['frames']
    caught = res['caught']

    # Predator stats for nicer label
    pred_traits = apply_body_constraints(
        parse_body_genes(np.array(pred_g[:N_BODY_GENES])))
    catch_dist = CATCH_DIST * pred_traits['catch_radius']

    fig, ax = plt.subplots(figsize=(6, 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, ARENA); ax.set_ylim(0, ARENA)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#cccccc')

    # Obstacles (cover) — match what run_trial actually used this trial.
    obstacles_used = get_obstacles(trial_seed)
    for cx, cy, r in obstacles_used:
        ax.add_patch(plt.Circle((cx, cy), r, color='#c9ccd1', ec='#9aa0a6',
                                lw=0.8, zorder=1))

    title = (f"{controller}  ·  observability={observability}  ·  "
             f"{'CAUGHT' if caught else 'escape'}")
    ax.set_title(title, fontsize=11, fontweight='bold')

    pred_dot = plt.Circle((0, 0), 10, color=PRED_COLOR, zorder=5)
    prey_dot = plt.Circle((0, 0), 9,  color=PREY_COLOR, zorder=5)
    catch_ring = plt.Circle((0, 0), catch_dist, fill=False,
                            ec=PRED_COLOR, ls='--', lw=0.8, alpha=0.4, zorder=3)
    ax.add_patch(pred_dot); ax.add_patch(prey_dot); ax.add_patch(catch_ring)

    pred_trail, = ax.plot([], [], color=PRED_COLOR, lw=1.2, alpha=0.5, zorder=2)
    prey_trail, = ax.plot([], [], color=PREY_COLOR, lw=1.2, alpha=0.5, zorder=2)

    # Legend
    ax.legend(handles=[mpatches.Patch(color=PRED_COLOR, label='predator'),
                       mpatches.Patch(color=PREY_COLOR, label='prey')],
              loc='upper right', fontsize=9, framealpha=0.8)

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
        step_text.set_text(f"step {i+1}/{len(frames)}")
        return pred_dot, prey_dot, catch_ring, pred_trail, prey_trail, step_text

    anim = FuncAnimation(fig, update, frames=len(frames),
                         interval=1000/fps, blit=True)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observability", default='any',
                        choices=['full', 'partial', 'any'])
    parser.add_argument("--controller",    default=None,
                        choices=list(CONTROLLER_REGISTRY))
    parser.add_argument("--replicate",     type=int, default=None)
    parser.add_argument("--steps",         type=int, default=400)
    parser.add_argument("--fps",           type=int, default=20)
    parser.add_argument("--results-root",  type=str, default=None,
                        help="override results dir (e.g. ./results_v3_flip)")
    args = parser.parse_args()

    if args.results_root is not None:
        # Re-bind module globals — discover() / render_gif() read these.
        import sys as _sys
        _mod = _sys.modules[__name__]
        _mod.RESULTS_ROOT = args.results_root
        _mod.OUT_ROOT     = os.path.join(args.results_root, "analysis")

    runs = discover(args.observability)
    if args.controller is not None:
        runs = [r for r in runs if r[0] == args.controller]
    if args.replicate is not None:
        runs = [r for r in runs if r[2] == args.replicate]

    if not runs:
        print("No matching runs found.")
        return

    print(f"Rendering {len(runs)} chase GIFs...")
    for ctrl, obs, rep, path in runs:
        pred_g = np.load(os.path.join(path, "pred_champion.npy"))
        prey_g = np.load(os.path.join(path, "prey_champion.npy"))
        out_dir = os.path.join(OUT_ROOT, obs, "chases")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{ctrl}_rep{rep}.gif")
        print(f"  {ctrl} {obs} rep{rep} → {out_path}")
        render_gif(pred_g, prey_g, ctrl, obs, out_path,
                   n_steps=args.steps, fps=args.fps)


if __name__ == "__main__":
    main()
