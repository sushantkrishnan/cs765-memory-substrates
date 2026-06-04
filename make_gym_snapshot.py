"""
make_gym_snapshot.py

Capture a single PNG of the predator-prey runtime view — grid, obstacles,
trails, heading arrows, HUD overlay. Matplotlib-based so no pygame
dependency is required.

Output: results/analysis/gym_snapshot.png

Usage:
    python3 make_gym_snapshot.py
    python3 make_gym_snapshot.py --controller esn --observability partial --steps 120
"""

import os
import argparse
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from simulation import Agent, ARENA, OBSTACLES


# Match the historical pygame palette used by the runtime renderer
PRED_COL = '#f85149'
PREY_COL = '#3fb950'
BG       = '#0d1117'
GRID     = '#192230'
AMBER    = '#ef9f27'
TEXT_DIM = '#646e7e'


def run_and_snapshot(pred_g, prey_g, controller, observability,
                     seed, steps, out_path):
    np.random.seed(seed)
    pred = Agent(pred_g, 'predator', controller, observability=observability)
    prey = Agent(prey_g, 'prey',     controller, observability=observability)

    pred_xs, pred_ys, pred_angs = [], [], []
    prey_xs, prey_ys, prey_angs = [], [], []
    dist = 0.0

    for step in range(steps):
        pred.step(pred.get_sensors(prey))
        prey.step(prey.get_sensors(pred))
        pred_xs.append(pred.x); pred_ys.append(pred.y); pred_angs.append(pred.angle)
        prey_xs.append(prey.x); prey_ys.append(prey.y); prey_angs.append(prey.angle)
        dist = float(np.hypot(pred.x - prey.x, pred.y - prey.y))
        if dist < pred.effective_catch_dist:
            break

    fig, ax = plt.subplots(figsize=(7, 7), facecolor=BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, ARENA); ax.set_ylim(0, ARENA)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID); s.set_linewidth(0.8)

    # Grid (every 80 units)
    for v in range(0, int(ARENA) + 1, 80):
        ax.axvline(v, color=GRID, lw=0.6, zorder=1)
        ax.axhline(v, color=GRID, lw=0.6, zorder=1)

    # Obstacles
    for cx, cy, r in OBSTACLES:
        ax.add_patch(plt.Circle((cx, cy), r, facecolor='#283244',
                                edgecolor=GRID, lw=1.0, zorder=2))

    # Fading trails (alpha ramps with index — like the pygame version)
    n = len(pred_xs)
    if n > 1:
        trail_len = min(n, 80)
        for k in range(n - trail_len, n - 1):
            a = (k - (n - trail_len)) / max(trail_len - 1, 1)
            ax.plot(pred_xs[k:k+2], pred_ys[k:k+2], color=PRED_COL,
                    lw=1.8, alpha=0.15 + 0.6 * a, zorder=3)
            ax.plot(prey_xs[k:k+2], prey_ys[k:k+2], color=PREY_COL,
                    lw=1.8, alpha=0.15 + 0.6 * a, zorder=3)

    # Proximity line (when close), amber
    if dist < ARENA * 0.4 and n:
        alpha_f = max(0.0, 1.0 - dist / (ARENA * 0.4))
        ax.plot([pred_xs[-1], prey_xs[-1]], [pred_ys[-1], prey_ys[-1]],
                color=AMBER, lw=1.0, alpha=alpha_f, zorder=4)

    # Agent dots + heading arrows
    def agent_marker(x, y, ang, col):
        ax.add_patch(plt.Circle((x, y), 8.5, facecolor=col,
                                edgecolor='#dce4ee', lw=1.2, zorder=6))
        hx = x + 14 * np.cos(ang); hy = y + 14 * np.sin(ang)
        ax.plot([x, hx], [y, hy], color='#dce4ee', lw=2.0, zorder=7)

    agent_marker(pred_xs[-1], pred_ys[-1], pred_angs[-1], PRED_COL)
    agent_marker(prey_xs[-1], prey_ys[-1], prey_angs[-1], PREY_COL)

    # HUD — top-left + bottom-left
    ax.text(0.015, 0.98, f"step {len(pred_xs)}   dist {dist:.0f}",
            transform=ax.transAxes, fontsize=10, color=TEXT_DIM,
            va='top', ha='left', family='monospace')
    ax.text(0.015, 0.02,
            f"PRED={controller}  ·  PREY={controller}  ·  obs={observability}",
            transform=ax.transAxes, fontsize=10, color=TEXT_DIM,
            va='bottom', ha='left', family='monospace')

    fig.tight_layout(pad=0.5)
    fig.savefig(out_path, dpi=150, facecolor=BG)
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller",   default='esn',
                        choices=['hebbian', 'esn', 'mlp'])
    parser.add_argument("--observability", default='partial',
                        choices=['full', 'partial'])
    parser.add_argument("--replicate",    type=int, default=0)
    parser.add_argument("--steps",        type=int, default=120)
    parser.add_argument("--seed",         type=int, default=1000)
    parser.add_argument("--out",          default=None)
    args = parser.parse_args()

    suffix  = "_partial" if args.observability == 'partial' else ""
    run_dir = f"./results/{args.controller}{suffix}_rep{args.replicate}"
    pred_g  = np.load(os.path.join(run_dir, "pred_champion.npy"))
    prey_g  = np.load(os.path.join(run_dir, "prey_champion.npy"))

    out_path = args.out or "./results/analysis/gym_snapshot.png"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    run_and_snapshot(pred_g, prey_g, args.controller, args.observability,
                     args.seed, args.steps, out_path)


if __name__ == "__main__":
    main()
