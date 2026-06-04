"""
make_annotated_still.py

Render a single PNG that *shows* the occlusion-bridging mechanism — the
load-bearing finding from the opponent-identity test. We find a frame
where the prey is occluded behind an obstacle (partial mode, segment
blocked) and draw:

  - arena + obstacles + agent trails
  - predator's effective sensor-range circle
  - the blocked line-of-sight ray (predator → prey, crossing the obstacle)
  - an arrow marking the predator's *last-seen* prey bearing

The point: when the prey is hidden, the predator is steering toward the
last bearing it saw — that's the memory at work, and it's opponent-agnostic.

Output: results/analysis/partial/occlusion_bridging.png
"""

import os
import argparse
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from simulation import (
    Agent, ARENA, OBSTACLES, VISIBILITY_RADIUS, N_BODY_GENES,
    segment_blocked,
)


PRED_COLOR  = '#e24b4a'
PREY_COLOR  = '#3fb950'
BG_COLOR    = '#fafafa'


def find_occlusion_frame(pred, prey, n_steps=300, min_step=30):
    """Step a trial; return the frame index where the prey first becomes
    occluded *and* there's enough trail history. Returns lists of positions
    and the last-visible bearing as observed from the predator."""
    pred_xs, pred_ys, pred_angs = [], [], []
    prey_xs, prey_ys             = [], []
    last_visible_bearing         = None         # absolute angle from pred to prey
    chosen_step                  = None
    occlusion_pos                = None         # predator position at occlusion

    for step in range(n_steps):
        # Visibility from predator's POV — partial-mode logic mirrored.
        dx = prey.x - pred.x; dy = prey.y - pred.y
        dist = float(np.hypot(dx, dy))
        in_range = dist <= VISIBILITY_RADIUS * pred.sensor_range
        blocked  = segment_blocked(pred.x, pred.y, prey.x, prey.y)
        visible  = in_range and not blocked
        if visible:
            last_visible_bearing = float(np.arctan2(dy, dx))

        # First occluded frame past the warm-up — that's our snapshot.
        if (chosen_step is None and step > min_step
                and not visible and last_visible_bearing is not None):
            chosen_step   = step
            occlusion_pos = (pred.x, pred.y, prey.x, prey.y)

        pred.step(pred.get_sensors(prey))
        prey.step(prey.get_sensors(pred))

        pred_xs.append(pred.x); pred_ys.append(pred.y); pred_angs.append(pred.angle)
        prey_xs.append(prey.x); prey_ys.append(prey.y)

        if np.hypot(pred.x - prey.x, pred.y - prey.y) < pred.effective_catch_dist:
            break

    return {
        'pred_xs': pred_xs, 'pred_ys': pred_ys, 'pred_angs': pred_angs,
        'prey_xs': prey_xs, 'prey_ys': prey_ys,
        'chosen_step': chosen_step,
        'last_visible_bearing': last_visible_bearing,
        'occlusion_pos': occlusion_pos,
    }


def render(data, controller, out_path):
    if data['chosen_step'] is None:
        print("  no occluded frame found — try a different replicate / seed")
        return False

    s = data['chosen_step']
    px, py, yx, yy = data['occlusion_pos']
    bearing        = data['last_visible_bearing']

    fig, ax = plt.subplots(figsize=(7, 7), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, ARENA); ax.set_ylim(0, ARENA)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])

    # Obstacles
    for cx, cy, r in OBSTACLES:
        ax.add_patch(plt.Circle((cx, cy), r, color='#c9ccd1', ec='#9aa0a6',
                                lw=0.8, zorder=1))

    # Trails up to occlusion frame
    ax.plot(data['pred_xs'][:s+1], data['pred_ys'][:s+1],
            color=PRED_COLOR, lw=1.4, alpha=0.45, zorder=2)
    ax.plot(data['prey_xs'][:s+1], data['prey_ys'][:s+1],
            color=PREY_COLOR, lw=1.4, alpha=0.45, zorder=2)

    # Sensor range circle (where the predator can see at all)
    # Use a sane sensor_range — we'll just use 1.0 since the predator's
    # actual gene scales it; the circle is illustrative.
    sensor_r = VISIBILITY_RADIUS
    ax.add_patch(plt.Circle((px, py), sensor_r, fill=False,
                            ec=PRED_COLOR, ls=':', lw=1.0, alpha=0.45, zorder=3))

    # The blocked line-of-sight ray
    ax.plot([px, yx], [py, yy], color='#888', ls='--', lw=1.0,
            alpha=0.6, zorder=3)

    # Last-seen bearing arrow from the predator
    arrow_len = 80
    bx = px + arrow_len * np.cos(bearing)
    by = py + arrow_len * np.sin(bearing)
    ax.annotate('', xy=(bx, by), xytext=(px, py),
                arrowprops=dict(arrowstyle='-|>', color='#1a3a52',
                                lw=2.0, alpha=0.9),
                zorder=5)
    ax.text(bx + 6, by + 6, "predator's last-seen\nprey bearing",
            fontsize=9, color='#1a3a52', zorder=6,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#1a3a52', alpha=0.85))

    # Agent dots
    ax.add_patch(plt.Circle((px, py), 10, color=PRED_COLOR, zorder=6))
    ax.add_patch(plt.Circle((yx, yy), 9,  color=PREY_COLOR, zorder=6))

    # "OCCLUDED" badge on prey
    ax.text(yx + 12, yy + 12, "occluded\n(behind cover)",
            fontsize=9, color=PREY_COLOR, fontweight='bold', zorder=7,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=PREY_COLOR, alpha=0.85))

    # Legend
    ax.legend(handles=[
        mpatches.Patch(color=PRED_COLOR, label='predator'),
        mpatches.Patch(color=PREY_COLOR, label='prey (occluded this frame)'),
        plt.Line2D([0], [0], color=PRED_COLOR, ls=':', lw=1.0,
                   label='predator visibility radius'),
        plt.Line2D([0], [0], color='#888', ls='--', lw=1.0,
                   label='line-of-sight (blocked)'),
        plt.Line2D([0], [0], color='#1a3a52', lw=2.0,
                   label='last-seen bearing'),
    ], loc='lower right', fontsize=8, framealpha=0.9)

    ax.set_title(f"Occlusion-bridging  ·  {controller}  ·  partial obs  ·  step {s}\n"
                 "Predator steers toward last-seen bearing — that's the memory.",
                 fontsize=11, fontweight='bold')

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", default='esn',
                        choices=['hebbian', 'esn', 'mlp', 'mod_hebbian'])
    parser.add_argument("--replicate",  type=int, default=0)
    parser.add_argument("--seed",       type=int, default=1000)
    parser.add_argument("--steps",      type=int, default=300)
    parser.add_argument("--results-root", default="./results",
                        help="root holding <controller>_partial_rep<N>/ (e.g. "
                             "./results_v4_latewin for the late-window champions)")
    parser.add_argument("--out",        default=None)
    args = parser.parse_args()

    run_dir = os.path.join(args.results_root,
                           f"{args.controller}_partial_rep{args.replicate}")
    pred_g  = np.load(os.path.join(run_dir, "pred_champion.npy"))
    prey_g  = np.load(os.path.join(run_dir, "prey_champion.npy"))

    # Reservoir seed must match training (paired-seed protocol: 1000 + rep), or
    # an ESN champion runs against the wrong reservoir. Ignored by hebbian/mlp.
    rseed = 1000 + args.replicate

    # Try multiple seeds until we find a frame with a real occlusion event
    np.random.seed(args.seed)
    pred = Agent(pred_g, 'predator', args.controller, observability='partial',
                 replicate_seed=rseed)
    prey = Agent(prey_g, 'prey',     args.controller, observability='partial',
                 replicate_seed=rseed)

    data = find_occlusion_frame(pred, prey, n_steps=args.steps)

    # If first seed doesn't yield an occlusion event, sweep a few
    tries = 0
    while data['chosen_step'] is None and tries < 8:
        tries += 1
        np.random.seed(args.seed + tries)
        pred = Agent(pred_g, 'predator', args.controller, observability='partial',
                     replicate_seed=rseed)
        prey = Agent(prey_g, 'prey',     args.controller, observability='partial',
                     replicate_seed=rseed)
        data = find_occlusion_frame(pred, prey, n_steps=args.steps)

    out_path = args.out or "./results/analysis/partial/occlusion_bridging.png"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    render(data, args.controller, out_path)


if __name__ == "__main__":
    main()
