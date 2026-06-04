"""
creature_viz.py

Matplotlib visualizer for evolved agent morphologies.
Reads body genes from champion genomes and draws the creature.

Outputs:
    results_gym/creatures/champion_gen_XXXX.png  — card per generation
    results_gym/creatures/evolution_montage.png  — grid across all logged gens

Usage (standalone):
    from creature_viz import save_champion_card, save_evolution_montage
    save_champion_card(pred_genome, prey_genome, gen=50,
                       pred_fit=1.2, prey_fit=0.8,
                       out_dir='./results_gym/creatures')
"""

import os
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')          # non-interactive — safe in worker processes
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import Arc
    _MPL = True
except ImportError:
    _MPL = False

from simulation import (
    N_BODY_GENES, TRAIT_RANGES,
    parse_body_genes, apply_body_constraints,
)

PRED_COLOR = '#e24b4a'
PREY_COLOR = '#1d9e75'
BG_COLOR   = '#fafafa'
LABEL_COL  = '#555555'


# ── Core creature drawing ─────────────────────────────────────────────────────

def draw_creature_ax(ax, traits, role):
    """
    Draw one creature on a Matplotlib Axes.
    Coordinate space: [-0.65, 0.65] on both axes, centred at origin.

    Visual encoding:
        Body radius   → body_size
        Limb count    → turn_mult  (more agile = more limbs)
        Limb length   → 1/body_size (long, spindly limbs for light bodies)
        Speed streaks → speed_mult
        Eye count     → sensor_range > 1.2 → two eyes
        Eye radius    → sensor_range
        Sensor ring   → sensor_range (dashed circle)
        Lunge spike   → catch_radius (predator only)
        Catch arc     → catch_radius (predator only)
    """
    color = PRED_COLOR if role == 'predator' else PREY_COLOR
    cx, cy = 0.0, 0.0
    body_r = 0.10 + traits['body_size'] * 0.08

    # ── Sensor detection ring (dashed) ────────────────────────────────────────
    sensor_r = body_r + 0.05 + traits['sensor_range'] * 0.18
    ring = plt.Circle((cx, cy), sensor_r, fill=False,
                       edgecolor=color, alpha=0.22,
                       linestyle='--', linewidth=0.9)
    ax.add_patch(ring)

    # ── Catch radius arc (predator only — front-facing) ───────────────────────
    if role == 'predator':
        catch_r = body_r + 0.04 + traits['catch_radius'] * 0.09
        arc = Arc((cx, cy), catch_r * 2, catch_r * 2,
                  angle=0, theta1=55, theta2=125,
                  color=color, alpha=0.65, linewidth=2.2)
        ax.add_patch(arc)

    # ── Limbs ─────────────────────────────────────────────────────────────────
    n_limbs  = int(min(round(2 + traits['turn_mult'] * 1.6), 9))
    limb_len = 0.06 + (1.0 / max(traits['body_size'], 0.5)) * 0.09
    limb_lw  = 1.5 + traits['body_size'] * 1.8

    for i in range(n_limbs):
        angle = (i / n_limbs) * 2 * np.pi - np.pi / 2
        x0 = cx + np.cos(angle) * body_r * 0.88
        y0 = cy + np.sin(angle) * body_r * 0.88
        x1 = cx + np.cos(angle) * (body_r + limb_len)
        y1 = cy + np.sin(angle) * (body_r + limb_len)
        ax.plot([x0, x1], [y0, y1],
                color=color, alpha=0.72, linewidth=limb_lw,
                solid_capstyle='round')
        foot = plt.Circle((x1, y1), 0.011, color=color, alpha=0.72)
        ax.add_patch(foot)

    # ── Body circle ───────────────────────────────────────────────────────────
    body = plt.Circle((cx, cy), body_r,
                       facecolor=color, alpha=0.14,
                       edgecolor=color, linewidth=2.0)
    ax.add_patch(body)

    # ── Speed streaks (above body) ────────────────────────────────────────────
    n_streaks  = max(1, int(round(traits['speed_mult'] * 2.8)))
    streak_len = 0.03 + traits['speed_mult'] * 0.09
    for i in range(n_streaks):
        offset = (i - (n_streaks - 1) / 2.0) * 0.028
        ax.plot([cx + offset, cx + offset],
                [cy + body_r + 0.01, cy + body_r + streak_len],
                color=color, alpha=0.40,
                linewidth=1.4, solid_capstyle='round')

    # ── Lunge appendage (predator) ────────────────────────────────────────────
    if role == 'predator':
        lunge = 0.03 + traits['catch_radius'] * 0.09
        ax.plot([cx, cx],
                [cy + body_r + 0.01, cy + body_r + lunge],
                color=color, linewidth=2.8,
                solid_capstyle='round', alpha=0.88)
        # Arrow tip
        tip_y = cy + body_r + lunge
        ax.annotate('',
                    xy=(cx, tip_y),
                    xytext=(cx, tip_y - 0.025),
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.8))

    # ── Eyes ──────────────────────────────────────────────────────────────────
    n_eyes = 2 if traits['sensor_range'] > 1.2 else 1
    eye_r  = 0.024 + traits['sensor_range'] * 0.010
    for e in range(n_eyes):
        ea = -np.pi / 2 + (e - (n_eyes - 1) / 2.0) * 0.42
        ex = cx + np.cos(ea) * body_r * 0.52
        ey = cy + np.sin(ea) * body_r * 0.52
        eye_w = plt.Circle((ex, ey), eye_r,
                            facecolor='white', edgecolor=color, linewidth=1.4)
        ax.add_patch(eye_w)
        pupil = plt.Circle((ex, ey), eye_r * 0.48, facecolor=color)
        ax.add_patch(pupil)

    ax.set_xlim(-0.68, 0.68)
    ax.set_ylim(-0.68, 0.68)
    ax.set_aspect('equal')
    ax.axis('off')


# ── Trait bar chart ───────────────────────────────────────────────────────────

def draw_trait_bars(ax, traits, role):
    """Horizontal trait bars for one agent."""
    color  = PRED_COLOR if role == 'predator' else PREY_COLOR
    labels = ['Speed', 'Agility', 'Sensor range', 'Body size', 'Catch radius']
    keys   = ['speed_mult', 'turn_mult', 'sensor_range', 'body_size', 'catch_radius']

    n = len(keys)
    ax.set_xlim(-0.05, 1.18)
    ax.set_ylim(-0.6, n - 0.4)
    ax.axis('off')

    for i, (k, label) in enumerate(zip(keys, labels)):
        lo, hi = TRAIT_RANGES[k]
        v      = (traits[k] - lo) / (hi - lo)
        y      = n - 1 - i

        # Track
        ax.barh(y, 1.0, height=0.48,
                color='#e8e8e8', align='center', zorder=1)
        # Fill
        ax.barh(y, v, height=0.48,
                color=color, alpha=0.70, align='center', zorder=2)
        # Label (left)
        ax.text(-0.03, y, label, ha='right', va='center',
                fontsize=7.5, color=LABEL_COL)
        # Value (right of bar)
        ax.text(v + 0.03, y, f'{traits[k]:.2f}',
                ha='left', va='center',
                fontsize=7.5, color=color, fontweight='bold')


# ── Champion card ─────────────────────────────────────────────────────────────

def save_champion_card(pred_genome, prey_genome, generation,
                        pred_fit, prey_fit, out_dir):
    """
    Save a PNG showing predator and prey morphology side by side.

    Layout:
        ┌──────────┬────────────┬──────────┬────────────┐
        │ pred     │ pred bars  │ prey     │ prey bars  │
        │ creature │            │ creature │            │
        └──────────┴────────────┴──────────┴────────────┘

    Called every LOG_INTERVAL generations from run_coevolution().
    """
    if not _MPL:
        return None

    pred_traits = apply_body_constraints(
        parse_body_genes(np.array(pred_genome[:N_BODY_GENES]), 'predator'))
    prey_traits = apply_body_constraints(
        parse_body_genes(np.array(prey_genome[:N_BODY_GENES]), 'prey'))

    fig = plt.figure(figsize=(11, 3.8))
    fig.patch.set_facecolor(BG_COLOR)

    fig.suptitle(
        f'Generation {generation}   ·   '
        f'Predator fitness: {pred_fit:.3f}   '
        f'Prey fitness: {prey_fit:.3f}',
        fontsize=11, y=0.99, color='#333333', fontweight='normal')

    gs = fig.add_gridspec(
        1, 4,
        width_ratios=[1, 1.3, 1, 1.3],
        wspace=0.08, hspace=0.0,
        left=0.02, right=0.98, top=0.88, bottom=0.05)

    ax_pc = fig.add_subplot(gs[0, 0])   # predator creature
    ax_pb = fig.add_subplot(gs[0, 1])   # predator bars
    ax_yc = fig.add_subplot(gs[0, 2])   # prey creature
    ax_yb = fig.add_subplot(gs[0, 3])   # prey bars

    draw_creature_ax(ax_pc, pred_traits, 'predator')
    draw_trait_bars(ax_pb, pred_traits, 'predator')
    draw_creature_ax(ax_yc, prey_traits, 'prey')
    draw_trait_bars(ax_yb, prey_traits, 'prey')

    ax_pc.set_title('Predator', color=PRED_COLOR, fontsize=10, pad=3)
    ax_yc.set_title('Prey',     color=PREY_COLOR, fontsize=10, pad=3)

    # Divider line between predator and prey
    line = plt.Line2D([0.505, 0.505], [0.04, 0.94],
                       transform=fig.transFigure,
                       color='#dddddd', linewidth=0.8)
    fig.add_artist(line)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'champion_gen_{generation:04d}.png')
    fig.savefig(path, dpi=130, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close(fig)
    return path


# ── Evolution montage ─────────────────────────────────────────────────────────

def _trait_annotation(traits, color, compact=False):
    """Return a compact string of key trait values for subplot xlabel."""
    if compact:
        return (f"spd {traits['speed_mult']:.1f}  "
                f"agi {traits['turn_mult']:.1f}  "
                f"sen {traits['sensor_range']:.1f}")
    return (f"spd {traits['speed_mult']:.2f}  "
            f"agi {traits['turn_mult']:.2f}  "
            f"sen {traits['sensor_range']:.2f}  "
            f"siz {traits['body_size']:.2f}")


def _delta_arrow(delta, threshold=0.08):
    """Return an arrow + coloured string for a trait delta."""
    if delta > threshold:
        return f"+{delta:.2f} ↑", '#1d9e75'
    elif delta < -threshold:
        return f"{delta:.2f} ↓", '#e24b4a'
    else:
        return f"{delta:+.2f} →", '#aaaaaa'


def _draw_delta_strip(ax, first_traits, last_traits, color):
    """
    Draw a compact delta strip on a dedicated Axes.
    Shows per-trait change from gen 0 → final gen.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    short = {'speed_mult': 'speed', 'turn_mult': 'agility',
             'sensor_range': 'sensor', 'body_size': 'size',
             'catch_radius': 'catch r'}
    keys = list(short.keys())
    n    = len(keys)

    for i, k in enumerate(keys):
        d   = last_traits[k] - first_traits[k]
        txt, tcol = _delta_arrow(d)
        x   = (i + 0.5) / n
        ax.text(x, 0.72, short[k], ha='center', va='bottom',
                fontsize=6.5, color='#888888')
        ax.text(x, 0.18, txt,      ha='center', va='bottom',
                fontsize=7.0, color=tcol, fontweight='bold')


def save_evolution_montage(snapshots, out_dir):
    """
    Save an annotated montage showing champion morphology evolution.

    Layout (per column = one generation snapshot):
        Row 0  — predator creature
        Row 1  — predator trait annotation (compact text)
        Row 2  — prey creature
        Row 3  — prey trait annotation (compact text)
        Row 4  — delta strip (gen0 → final, shown only in first and last col)

    Extra features:
        · Gen label coloured by combined fitness (brighter = better)
        · Most-changed column gets a highlighted background
        · Delta strip at bottom shows which traits shifted most
        · First and last columns outlined to make the trajectory clear
    """
    if not _MPL or not snapshots:
        return None

    n = len(snapshots)

    # ── Pre-compute all traits ─────────────────────────────────────────────────
    all_pt, all_yt = [], []
    for gen, pg, yg, pf, yf in snapshots:
        all_pt.append(apply_body_constraints(
            parse_body_genes(np.array(pg[:N_BODY_GENES]), 'predator')))
        all_yt.append(apply_body_constraints(
            parse_body_genes(np.array(yg[:N_BODY_GENES]), 'prey')))

    # ── Which column changed the most? (sum of abs deltas vs gen 0) ───────────
    def total_delta(traits_list):
        base = traits_list[0]
        return [sum(abs(t[k] - base[k]) for k in TRAIT_RANGES) for t in traits_list]

    pred_deltas = total_delta(all_pt)
    prey_deltas = total_delta(all_yt)
    combined    = [p + y for p, y in zip(pred_deltas, prey_deltas)]
    peak_col    = int(np.argmax(combined))

    # ── Figure layout ──────────────────────────────────────────────────────────
    # 5 rows: pred creature | pred annotation | prey creature | prey annotation | delta strip
    row_h = [3.0, 0.5, 3.0, 0.5, 0.9]
    fig_h = sum(row_h) + 0.8   # + title space
    fig_w = max(n * 2.0, 8.0)

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor(BG_COLOR)

    fig.suptitle('Champion morphology across generations',
                 fontsize=12, y=0.99, color='#333333', fontweight='normal')

    gs = fig.add_gridspec(
        5, n,
        height_ratios=row_h,
        hspace=0.08, wspace=0.06,
        left=0.07, right=0.98,
        top=0.93, bottom=0.02)

    axes_pc = [fig.add_subplot(gs[0, c]) for c in range(n)]   # predator creature
    axes_pa = [fig.add_subplot(gs[1, c]) for c in range(n)]   # predator annotation
    axes_yc = [fig.add_subplot(gs[2, c]) for c in range(n)]   # prey creature
    axes_ya = [fig.add_subplot(gs[3, c]) for c in range(n)]   # prey annotation
    axes_ds = [fig.add_subplot(gs[4, c]) for c in range(n)]   # delta strip

    # ── Draw each column ───────────────────────────────────────────────────────
    for col, (gen, pg, yg, pf, yf) in enumerate(snapshots):
        pt, yt = all_pt[col], all_yt[col]

        # Creature drawings
        draw_creature_ax(axes_pc[col], pt, 'predator')
        draw_creature_ax(axes_yc[col], yt, 'prey')

        # Highlight peak-change column with a subtle background rect
        if col == peak_col:
            for ax in [axes_pc[col], axes_yc[col]]:
                ax.set_facecolor('#fff5f5' if col == peak_col else 'none')

        # Outline first and last columns
        for ax in [axes_pc[col], axes_yc[col]]:
            if col == 0 or col == n - 1:
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor('#dddddd')
                    spine.set_linewidth(0.8)

        # Gen label — brightness scales with combined fitness
        fit_norm  = np.clip((pf + yf) / 3.0, 0.3, 1.0)
        label_col = f'#{int(80 + 100*(1-fit_norm)):02x}{int(80 + 100*(1-fit_norm)):02x}{int(80 + 100*(1-fit_norm)):02x}'
        axes_pc[col].set_title(f'gen {gen}', fontsize=7.5,
                                color=label_col, pad=2)

        # Fitness score under gen label
        axes_pc[col].text(0.5, -0.04,
                           f'p:{pf:.2f} y:{yf:.2f}',
                           transform=axes_pc[col].transAxes,
                           ha='center', va='top', fontsize=6.0,
                           color='#bbbbbb')

        # Predator trait annotation strip
        axes_pa[col].axis('off')
        axes_pa[col].text(0.5, 0.5,
                           _trait_annotation(pt, PRED_COLOR, compact=True),
                           transform=axes_pa[col].transAxes,
                           ha='center', va='center', fontsize=6.0,
                           color=PRED_COLOR, alpha=0.8)

        # Prey trait annotation strip
        axes_ya[col].axis('off')
        axes_ya[col].text(0.5, 0.5,
                           _trait_annotation(yt, PREY_COLOR, compact=True),
                           transform=axes_ya[col].transAxes,
                           ha='center', va='center', fontsize=6.0,
                           color=PREY_COLOR, alpha=0.8)

        # Delta strip — show gen0→final comparison in first and last cols,
        # and a total-change bar in between
        if col == 0:
            _draw_delta_strip(axes_ds[col], all_pt[0], all_pt[-1], PRED_COLOR)
            axes_ds[col].text(0.5, 1.0, 'predator Δ gen0→final',
                               transform=axes_ds[col].transAxes,
                               ha='center', va='bottom', fontsize=6.0,
                               color='#aaaaaa')
        elif col == n - 1:
            _draw_delta_strip(axes_ds[col], all_yt[0], all_yt[-1], PREY_COLOR)
            axes_ds[col].text(0.5, 1.0, 'prey Δ gen0→final',
                               transform=axes_ds[col].transAxes,
                               ha='center', va='bottom', fontsize=6.0,
                               color='#aaaaaa')
        else:
            # Middle columns: small bar showing total change magnitude
            axes_ds[col].set_xlim(0, 1)
            axes_ds[col].set_ylim(0, 1)
            axes_ds[col].axis('off')
            max_delta = max(combined) if max(combined) > 0 else 1
            bar_h     = combined[col] / max_delta * 0.7
            axes_ds[col].barh(0.5, bar_h, height=0.35,
                               color='#cccccc', align='center')
            axes_ds[col].text(0.5, 0.08, 'total Δ',
                               ha='center', va='bottom', fontsize=5.5,
                               color='#cccccc',
                               transform=axes_ds[col].transAxes)

    # ── Row labels (left margin) ───────────────────────────────────────────────
    fig.text(0.01, 0.80, 'predator', va='center', ha='left',
             fontsize=9, color=PRED_COLOR, rotation=90)
    fig.text(0.01, 0.42, 'prey',     va='center', ha='left',
             fontsize=9, color=PREY_COLOR, rotation=90)

    # ── Legend annotation ──────────────────────────────────────────────────────
    fig.text(0.07, 0.005,
             '↑ increased   ↓ decreased   → stable  (threshold ±0.08)   '
             'col brightness = combined fitness   shaded col = peak morphological change',
             fontsize=5.5, color='#bbbbbb', ha='left', va='bottom')

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'evolution_montage.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close(fig)
    print(f'  Montage saved → {path}')
    return path


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys

    np.random.seed(42)

    # Generate a few archetype genomes to demo
    def archetype_genome(speed, turn, sensor, size, catch_r):
        """Build a genome with specific body traits (rest random)."""
        from simulation import FULL_GENOME_SIZE, GENOME_SIZE
        g = np.random.randn(FULL_GENOME_SIZE).astype(np.float32) * 0.5
        # Back-solve sigmoid for desired trait values
        def inv_sig(v, lo, hi):
            n = (v - lo) / (hi - lo)
            n = np.clip(n, 0.01, 0.99)
            return float(np.log(n / (1 - n)))
        g[0] = inv_sig(speed,   *TRAIT_RANGES['speed_mult'])
        g[1] = inv_sig(turn,    *TRAIT_RANGES['turn_mult'])
        g[2] = inv_sig(sensor,  *TRAIT_RANGES['sensor_range'])
        g[3] = inv_sig(size,    *TRAIT_RANGES['body_size'])
        g[4] = inv_sig(catch_r, *TRAIT_RANGES['catch_radius'])
        return g

    archetypes = [
        ('sprinter',  archetype_genome(1.9, 1.1, 0.7, 0.6, 0.8)),
        ('ambusher',  archetype_genome(0.6, 0.5, 0.9, 1.6, 2.2)),
        ('tracker',   archetype_genome(1.1, 1.3, 1.7, 1.0, 1.0)),
    ]

    out = './results_gym/creatures'
    print('Saving demo cards...')
    for name, g in archetypes:
        path = save_champion_card(g, g, generation=0,
                                   pred_fit=0.0, prey_fit=0.0,
                                   out_dir=out)
        if path:
            print(f'  Saved {name} → {path}')

    print('Saving demo montage...')
    snaps = [(i*25, archetypes[i % 3][1], archetypes[(i+1) % 3][1], 0.5, 0.5)
             for i in range(5)]
    save_evolution_montage(snaps, out)
    print('Done. Check ./results_gym/creatures/')
