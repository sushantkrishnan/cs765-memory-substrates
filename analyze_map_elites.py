"""
analyze_map_elites.py

Compare MAP-Elites archives against CMA-ES champions on the same axes.

For each (controller, observability) with both a MAP-Elites archive AND CMA-ES
champions present, produces:

  - one per-controller heatmap with CMA-ES champion positions overlaid as dots
  - one side-by-side composite across all controllers passed in
  - one CSV per controller summarising coverage, fitness stats, CMA-ES BD spread

Where this lands the punch:
  CMA-ES = one optimum per replicate. Plotted as dots on the BD plane.
  MAP-Elites = an archive of cells. Plotted as a heatmap.

If CMA-ES dots cluster in one corner while MAP-Elites fills a large region at
similar fitness, that's the QD story: the optimum isn't the only viable niche.
If the CMA-ES dots span widely, that's evidence the CMA-ES sweep was already
exploring diverse strategies and MAP-Elites adds less.

Usage:
  python3 analyze_map_elites.py --observability partial \\
      --controllers hebbian esn mlp

Default looks under results/map_elites/<ctrl>(_partial)?_seed*/ for archives,
and results/<ctrl>(_partial)?_rep<N>/ for CMA-ES champions.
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
    Agent, CONTROLLER_REGISTRY, parse_body_genes, apply_body_constraints,
    N_BODY_GENES, TRAIT_RANGES,
)


RESULTS_ROOT     = "./results"
MAP_ELITES_ROOT  = os.path.join(RESULTS_ROOT, "map_elites")
ANALYSIS_OUT     = os.path.join(RESULTS_ROOT, "analysis", "map_elites")

TRIAL_STEPS         = 300
BD_TRIALS_PER_REP   = 6      # trials averaged for CMA-ES champion BD
SPAWN_SEED          = 777    # reuses the analysis.py SPAWN_SEED convention

PALETTE = {'hebbian': '#e24b4a', 'esn': '#3b82f6', 'mlp': '#555555'}

_RUN_DIR_RE = re.compile(r"^(?P<ctrl>[a-zA-Z0-9]+)(?:_(?P<obs>partial))?_rep(?P<rep>\d+)$")


def find_cma_runs(controller: str, observability: str) -> list[tuple[int, str]]:
    """Return [(replicate, run_dir), ...] for CMA-ES runs."""
    runs = []
    for path in sorted(glob.glob(os.path.join(RESULTS_ROOT, "*_rep*"))):
        m = _RUN_DIR_RE.match(os.path.basename(path))
        if not m: continue
        if m.group('ctrl') != controller: continue
        if (m.group('obs') or 'full') != observability: continue
        if os.path.exists(os.path.join(path, "pred_champion.npy")) and \
           os.path.exists(os.path.join(path, "prey_champion.npy")):
            runs.append((int(m.group('rep')), path))
    return runs


def find_map_elites_archives(controller: str, observability: str) -> list[str]:
    suffix = "" if observability == 'full' else "_partial"
    return sorted(glob.glob(os.path.join(MAP_ELITES_ROOT,
                                         f"{controller}{suffix}_seed*",
                                         "archive.npz")))


def load_archive(npz_path: str) -> dict:
    z = np.load(npz_path)
    return {
        'fit':      z['fit'],
        'genomes':  z['genomes'],
        'bd0':      z['bd0'], 'bd1': z['bd1'],
        'grid_size': int(z['grid_size']),
        'bd0_range': (float(z['bd0_lo']), float(z['bd0_hi'])),
        'bd1_range': (float(z['bd1_lo']), float(z['bd1_hi'])),
    }


def cma_champion_bd(pred_g, prey_g, controller, observability,
                    n_trials=BD_TRIALS_PER_REP) -> tuple[float, float, float]:
    """
    Returns (body_size, mean_exertion, prey_fitness) for the CMA-ES champion
    pair, averaged over n_trials with paired spawn seeds.
    """
    body_sizes, exertions, fitnesses = [], [], []
    for t in range(n_trials):
        np.random.seed(SPAWN_SEED + t)
        pred = Agent(pred_g, 'predator', controller, observability=observability)
        prey = Agent(prey_g, 'prey',     controller, observability=observability)
        body_sizes.append(prey.body_size)
        exs = []
        caught = False; catch_step = -1
        for step in range(TRIAL_STEPS):
            pred.step(pred.get_sensors(prey))
            prey.step(prey.get_sensors(pred))
            exs.append(abs(prey.speed) / max(prey.max_speed, 1e-6))
            if np.hypot(pred.x - prey.x, pred.y - prey.y) < pred.effective_catch_dist:
                caught = True; catch_step = step; break
        exertions.append(float(np.mean(exs)))
        fitnesses.append(catch_step / TRIAL_STEPS if caught else 1.0)
    return (float(np.mean(body_sizes)),
            float(np.mean(exertions)),
            float(np.mean(fitnesses)))


def plot_archive_with_cma(archive: dict, cma_points: list[tuple[float, float, float]],
                          controller: str, observability: str,
                          out_path: str, ax=None):
    fit = np.where(np.isfinite(archive['fit']), archive['fit'], np.nan)
    lo0, hi0 = archive['bd0_range']
    lo1, hi1 = archive['bd1_range']

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))

    im = ax.imshow(fit, origin='lower', aspect='auto',
                   extent=[lo1, hi1, lo0, hi0],
                   cmap='viridis', vmin=0.0, vmax=1.0)

    if cma_points:
        bs = [p[0] for p in cma_points]
        ex = [p[1] for p in cma_points]
        cma_col = PALETTE.get(controller, '#888')
        ax.scatter(ex, bs, s=70, c=cma_col, edgecolor='white', linewidth=1.5,
                   zorder=5, label=f"CMA-ES champions (n={len(cma_points)})")
        ax.legend(loc='upper right', fontsize=9, framealpha=0.9)

    n_filled = int(np.isfinite(archive['fit']).sum())
    G = archive['grid_size']
    ax.set_xlabel('mean prey exertion  (|speed| / max)')
    ax.set_ylabel('body size  (gene-squashed)')
    ax.set_title(f"{controller} · obs={observability}\n"
                 f"MAP-Elites coverage {n_filled}/{G*G} ({100*n_filled/(G*G):.0f}%)  "
                 f"· CMA-ES dots overlay")

    if own_fig:
        plt.colorbar(im, ax=ax, label='prey fitness')
        fig.tight_layout()
        fig.savefig(out_path, dpi=150); plt.close(fig)
        print(f"  saved {out_path}")
    return im


def composite_plot(per_controller: dict, observability: str, out_path: str):
    """One row of subplots, one per controller. Shared colorbar."""
    ctrls = list(per_controller)
    if not ctrls: return
    fig, axes = plt.subplots(1, len(ctrls), figsize=(6 * len(ctrls), 5.2),
                             sharey=True)
    if len(ctrls) == 1:
        axes = [axes]
    last_im = None
    for ax, ctrl in zip(axes, ctrls):
        d = per_controller[ctrl]
        last_im = plot_archive_with_cma(d['archive'], d['cma_points'],
                                        ctrl, observability,
                                        out_path=None, ax=ax)
    fig.suptitle(f"MAP-Elites archives vs CMA-ES champions · obs={observability}",
                 fontsize=13, fontweight='bold')
    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes, shrink=0.85,
                            label='prey fitness')
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


def write_summary(per_controller: dict, observability: str, out_path: str):
    lines = []
    lines.append("=" * 68)
    lines.append(f" MAP-Elites vs CMA-ES summary  (observability={observability})")
    lines.append("=" * 68)
    lines.append("")

    for ctrl, d in per_controller.items():
        arc = d['archive']
        fmask = np.isfinite(arc['fit'])
        n_filled = int(fmask.sum())
        G = arc['grid_size']
        max_fit = float(arc['fit'][fmask].max()) if fmask.any() else float('nan')
        mean_fit = float(arc['fit'][fmask].mean()) if fmask.any() else float('nan')
        qd_score = float(arc['fit'][fmask].sum())   # MAP-Elites canonical QD score

        cma_pts = d['cma_points']
        if cma_pts:
            cma_bs = np.array([p[0] for p in cma_pts])
            cma_ex = np.array([p[1] for p in cma_pts])
            cma_ft = np.array([p[2] for p in cma_pts])
        else:
            cma_bs = cma_ex = cma_ft = np.array([])

        lines.append("-" * 68)
        lines.append(f" {ctrl}")
        lines.append("-" * 68)
        lines.append(f"  MAP-Elites coverage : {n_filled}/{G*G} "
                     f"({100*n_filled/(G*G):.1f}%)")
        lines.append(f"  MAP-Elites mean fit : {mean_fit:.3f}")
        lines.append(f"  MAP-Elites max fit  : {max_fit:.3f}")
        lines.append(f"  MAP-Elites QD score : {qd_score:.3f}   "
                     f"(sum of fitness across filled cells)")
        if cma_pts:
            lines.append(f"  CMA-ES champions    : n={len(cma_pts)}")
            lines.append(f"     body_size mean={cma_bs.mean():.3f}  "
                         f"std={cma_bs.std():.3f}  "
                         f"range=[{cma_bs.min():.2f}, {cma_bs.max():.2f}]")
            lines.append(f"     exertion  mean={cma_ex.mean():.3f}  "
                         f"std={cma_ex.std():.3f}  "
                         f"range=[{cma_ex.min():.2f}, {cma_ex.max():.2f}]")
            lines.append(f"     prey fit  mean={cma_ft.mean():.3f}  "
                         f"std={cma_ft.std():.3f}")
        lines.append("")

    out = "\n".join(lines) + "\n"
    with open(out_path, "w") as f: f.write(out)
    print(out)
    print(f"  summary → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observability", default='partial',
                        choices=['full', 'partial'])
    parser.add_argument("--controllers", nargs='+',
                        default=['hebbian', 'esn', 'mlp'])
    parser.add_argument("--archive-seed", type=int, default=None,
                        help="if multiple archives per controller, pick by seed; "
                             "otherwise the most recent is used")
    args = parser.parse_args()

    os.makedirs(ANALYSIS_OUT, exist_ok=True)

    per_controller: dict = {}
    for ctrl in args.controllers:
        archives = find_map_elites_archives(ctrl, args.observability)
        if not archives:
            print(f"[{ctrl}] no MAP-Elites archive found — skipping")
            continue
        if args.archive_seed is not None:
            pick = [a for a in archives
                    if f"_seed{args.archive_seed}/" in a or
                       f"_seed{args.archive_seed}\\" in a]
            archive_path = pick[0] if pick else archives[-1]
        else:
            archive_path = archives[-1]   # most recent
        print(f"[{ctrl}] archive: {archive_path}")

        arc = load_archive(archive_path)

        cma_runs = find_cma_runs(ctrl, args.observability)
        cma_points = []
        for rep, run_dir in cma_runs:
            pred_g = np.load(os.path.join(run_dir, "pred_champion.npy"))
            prey_g = np.load(os.path.join(run_dir, "prey_champion.npy"))
            bs, ex, ft = cma_champion_bd(pred_g, prey_g, ctrl,
                                         args.observability)
            cma_points.append((bs, ex, ft))
            print(f"  rep{rep:>2}: body={bs:.2f}  exertion={ex:.3f}  fit={ft:.3f}")

        per_controller[ctrl] = {'archive': arc,
                                'cma_points': cma_points,
                                'archive_path': archive_path}

        # Per-controller plot
        plot_archive_with_cma(arc, cma_points, ctrl, args.observability,
                              os.path.join(ANALYSIS_OUT,
                                           f"{ctrl}_{args.observability}.png"))

    if not per_controller:
        print("\nNo controllers had both an archive and CMA-ES runs.")
        return

    composite_plot(per_controller, args.observability,
                   os.path.join(ANALYSIS_OUT,
                                f"composite_{args.observability}.png"))
    write_summary(per_controller, args.observability,
                  os.path.join(ANALYSIS_OUT,
                               f"summary_{args.observability}.txt"))


if __name__ == "__main__":
    main()
