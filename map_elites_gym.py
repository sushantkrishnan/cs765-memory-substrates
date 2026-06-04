"""
map_elites_gym.py

Quality-Diversity (MAP-Elites) driver, complementary to evolution_gym.py.

Reuses simulation.run_trial / controller registry / multiprocessing pattern.
Does NOT coevolve — the predator is held fixed (loaded from a CMA-ES champion)
and only the prey is illuminated. The point is to compare:

  CMA-ES → ONE optimised prey per (controller, replicate)
  MAP-Elites → an ARCHIVE of prey across a 2D behavior space

The archive answers: "given a fixed predator, which (body × behavior) cells can
this substrate occupy at high fitness?" If Hebbian, ESN, MLP archives differ in
*coverage* and *fitness landscape* — even though their CMA-ES optima are similar
— that's a substrate-level finding the scalar-fitness study can't surface.

Behavior descriptor (BD):
  axis 0 = body_size      ∈ [0.5, 1.8]
  axis 1 = prey exertion  ∈ [0.0, 1.0]   (mean |speed|/max_speed over the trial)

Fitness: prey survival score from run_trial (1.0 = full episode, lower = caught
earlier). Higher = better.

Output (per run):
  results/map_elites/<controller>(_partial)?_seed<S>/
    archive.npz        — fitness grid, BD grids, genome grid
    coverage.png       — heatmap of cells filled + fitness
    config.txt
    progress.npy       — (iter, n_filled, mean_fit, max_fit)

Usage:
  # Smoke test (~2 min)
  python3 map_elites_gym.py --controller hebbian --observability partial \\
      --iterations 200 --batch 8

  # Real run (~20 min)
  python3 map_elites_gym.py --controller hebbian --observability partial \\
      --iterations 5000 --batch 16

The default fixed-predator is the rep0 CMA-ES champion for the same
(controller, observability). Override via --pred-genome.
"""

import os
import argparse
import multiprocessing as mp

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from simulation import (
    Agent, CONTROLLER_REGISTRY, N_BODY_GENES,
    parse_body_genes, apply_body_constraints,
    get_full_genome_size, TRAIT_RANGES,
)


# ── Defaults ──────────────────────────────────────────────────────────────────
RESULTS_ROOT = "./results"
MAP_ELITES_ROOT = os.path.join(RESULTS_ROOT, "map_elites")

TRIAL_STEPS = 300
GRID_DEFAULT = 10                  # 10x10 archive
SIGMA_MUT = 0.20                   # mutation σ for elites
INIT_SAMPLES_DEFAULT = 100         # random init before elite mutation kicks in


# ── Worker (top-level for spawn pickling) ─────────────────────────────────────

def _eval_one(args):
    """
    Evaluate a single prey genome against the fixed predator.
    Returns (fitness, body_size, exertion, genome_list).
    Runs in a child process — no shared state.
    """
    (genome_list, pred_genome_list, controller, observability,
     trial_steps, eval_seed) = args

    np.random.seed(eval_seed)

    genome = np.asarray(genome_list, dtype=np.float32)
    pred_g = np.asarray(pred_genome_list, dtype=np.float32)

    pred = Agent(pred_g, 'predator', controller, observability=observability)
    prey = Agent(genome, 'prey',     controller, observability=observability)

    # Body-size BD: read directly from the squashed gene (already in [0.5, 1.8]).
    body_size = float(prey.body_size)

    exertions = []
    caught = False; catch_step = -1
    for step in range(trial_steps):
        pred.step(pred.get_sensors(prey))
        prey.step(prey.get_sensors(pred))
        exertions.append(abs(prey.speed) / max(prey.max_speed, 1e-6))
        if np.hypot(pred.x - prey.x, pred.y - prey.y) < pred.effective_catch_dist:
            caught = True; catch_step = step; break

    if caught:
        prey_fitness = catch_step / trial_steps    # caught later = higher
    else:
        prey_fitness = 1.0                          # full survival

    mean_exertion = float(np.mean(exertions)) if exertions else 0.0
    return float(prey_fitness), body_size, mean_exertion, genome_list


# ── Archive ──────────────────────────────────────────────────────────────────

class GridArchive:
    """
    2D MAP-Elites archive over (body_size, exertion).
    Cells store: best fitness so far + the genome that produced it.

    Standard "elite always wins" replacement rule: a new candidate replaces the
    cell elite only if its fitness is strictly higher.
    """

    BD0_RANGE = TRAIT_RANGES['body_size']    # (0.5, 1.8)
    BD1_RANGE = (0.0, 1.0)                   # exertion

    def __init__(self, grid_size: int, genome_dim: int):
        self.G = grid_size
        self.fit     = np.full((grid_size, grid_size), -np.inf, dtype=np.float32)
        self.genomes = np.zeros((grid_size, grid_size, genome_dim), dtype=np.float32)
        self.bd0     = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.bd1     = np.zeros((grid_size, grid_size), dtype=np.float32)

    def _cell(self, bd0: float, bd1: float) -> tuple[int, int]:
        lo0, hi0 = self.BD0_RANGE
        lo1, hi1 = self.BD1_RANGE
        u0 = (bd0 - lo0) / (hi0 - lo0)
        u1 = (bd1 - lo1) / (hi1 - lo1)
        i = int(np.clip(np.floor(u0 * self.G), 0, self.G - 1))
        j = int(np.clip(np.floor(u1 * self.G), 0, self.G - 1))
        return i, j

    def add(self, fitness: float, bd0: float, bd1: float,
            genome: np.ndarray) -> bool:
        i, j = self._cell(bd0, bd1)
        if fitness > self.fit[i, j]:
            self.fit[i, j]     = fitness
            self.genomes[i, j] = genome
            self.bd0[i, j]     = bd0
            self.bd1[i, j]     = bd1
            return True
        return False

    def filled_mask(self) -> np.ndarray:
        return np.isfinite(self.fit)

    def n_filled(self) -> int:
        return int(self.filled_mask().sum())

    def coverage(self) -> float:
        return self.n_filled() / (self.G * self.G)

    def sample_elite_index(self, rng: np.random.Generator) -> tuple[int, int] | None:
        """Pick a uniform random filled cell. Returns (i, j) or None if empty."""
        filled = self.filled_mask()
        if not filled.any():
            return None
        coords = np.argwhere(filled)
        idx    = rng.integers(0, len(coords))
        return tuple(coords[idx])

    def save(self, path: str):
        np.savez(path,
                 fit=self.fit,
                 genomes=self.genomes,
                 bd0=self.bd0, bd1=self.bd1,
                 grid_size=self.G,
                 bd0_lo=self.BD0_RANGE[0], bd0_hi=self.BD0_RANGE[1],
                 bd1_lo=self.BD1_RANGE[0], bd1_hi=self.BD1_RANGE[1])


# ── Main loop ────────────────────────────────────────────────────────────────

def _find_default_pred(controller: str, observability: str) -> str:
    suffix = "" if observability == 'full' else "_partial"
    path = os.path.join(RESULTS_ROOT, f"{controller}{suffix}_rep0",
                        "pred_champion.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No CMA-ES champion at {path}. Pass --pred-genome explicitly, "
            f"or run evolution_gym.py for this (controller, observability) first."
        )
    return path


def _make_seeds(base_seed: int, n: int) -> list[int]:
    """Deterministic per-iteration seeds for the workers."""
    rng = np.random.default_rng(base_seed)
    return list(rng.integers(0, 2**31 - 1, size=n))


def run_map_elites(controller: str, observability: str,
                   pred_genome_path: str,
                   iterations: int, batch_size: int, grid_size: int,
                   init_samples: int, sigma_mut: float,
                   seed: int, n_workers: int,
                   out_dir: str, trial_steps: int = TRIAL_STEPS):
    os.makedirs(out_dir, exist_ok=True)

    genome_dim = get_full_genome_size(controller)
    archive    = GridArchive(grid_size, genome_dim)
    pred_g     = np.load(pred_genome_path).astype(np.float32)
    assert len(pred_g) == genome_dim, \
        f"predator genome length {len(pred_g)} != {genome_dim} for {controller}"

    rng_master = np.random.default_rng(seed)
    pred_list  = list(map(float, pred_g))

    # Progress log: (iter, n_filled, mean_fit_filled, max_fit)
    progress: list[tuple[int, int, float, float]] = []

    print(f"MAP-Elites · controller={controller}  observability={observability}")
    print(f"  predator genome: {pred_genome_path}")
    print(f"  grid={grid_size}x{grid_size}  iterations={iterations}  "
          f"batch={batch_size}  workers={n_workers}")
    print(f"  output: {out_dir}\n")

    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=n_workers) as pool:

        # ── Phase 1: random initialisation ────────────────────────────────────
        n_init = max(init_samples, batch_size)
        init_args = []
        for k in range(n_init):
            # Random Gaussian genome; std=0.5 matches CMA-ES SIGMA_INIT
            g = rng_master.standard_normal(genome_dim).astype(np.float32) * 0.5
            init_args.append((list(map(float, g)),
                              pred_list, controller, observability,
                              trial_steps,
                              int(rng_master.integers(0, 2**31 - 1))))
        print(f"  Phase 1: random init ({n_init} samples)...")
        results = pool.map(_eval_one, init_args)
        for fit, bd0, bd1, gl in results:
            archive.add(fit, bd0, bd1, np.asarray(gl, dtype=np.float32))
        progress.append((0, archive.n_filled(),
                         float(archive.fit[archive.filled_mask()].mean()),
                         float(archive.fit[archive.filled_mask()].max())))
        print(f"    after init: {archive.n_filled()}/{grid_size**2} cells "
              f"({100*archive.coverage():.1f}%)  "
              f"max_fit={progress[-1][3]:.3f}")

        # ── Phase 2: elite-mutation loop ──────────────────────────────────────
        n_iters_main = max(0, iterations - n_init)
        n_batches    = max(1, n_iters_main // batch_size)
        log_every    = max(1, n_batches // 20)
        print(f"\n  Phase 2: elite-mutation ({n_batches} batches "
              f"of {batch_size})...\n")

        for b in range(n_batches):
            batch_args = []
            for _ in range(batch_size):
                cell = archive.sample_elite_index(rng_master)
                if cell is None:
                    # archive empty — fall back to random (rare)
                    g = rng_master.standard_normal(genome_dim).astype(np.float32) * 0.5
                else:
                    i, j = cell
                    parent = archive.genomes[i, j]
                    noise  = rng_master.standard_normal(genome_dim).astype(np.float32) * sigma_mut
                    g      = parent + noise
                batch_args.append((list(map(float, g)),
                                   pred_list, controller, observability,
                                   trial_steps,
                                   int(rng_master.integers(0, 2**31 - 1))))

            results = pool.map(_eval_one, batch_args)
            for fit, bd0, bd1, gl in results:
                archive.add(fit, bd0, bd1, np.asarray(gl, dtype=np.float32))

            evals_done = n_init + (b + 1) * batch_size
            if (b + 1) % log_every == 0 or b == n_batches - 1:
                fmask = archive.filled_mask()
                mean_fit = float(archive.fit[fmask].mean()) if fmask.any() else 0.0
                max_fit  = float(archive.fit[fmask].max())  if fmask.any() else 0.0
                progress.append((evals_done, archive.n_filled(),
                                 mean_fit, max_fit))
                print(f"  iter {evals_done:>5}/{iterations}  "
                      f"cells={archive.n_filled():>3}/{grid_size**2}  "
                      f"({100*archive.coverage():.1f}%)  "
                      f"mean_fit={mean_fit:.3f}  max_fit={max_fit:.3f}")

    # ── Save outputs ──────────────────────────────────────────────────────────
    archive_path = os.path.join(out_dir, "archive.npz")
    archive.save(archive_path)
    print(f"\n  archive → {archive_path}")

    progress_path = os.path.join(out_dir, "progress.npy")
    np.save(progress_path, np.array(progress, dtype=np.float32))
    print(f"  progress → {progress_path}")

    # Config record
    cfg_path = os.path.join(out_dir, "config.txt")
    with open(cfg_path, "w") as f:
        f.write(f"controller={controller}\n")
        f.write(f"observability={observability}\n")
        f.write(f"pred_genome={pred_genome_path}\n")
        f.write(f"iterations={iterations}\n")
        f.write(f"batch_size={batch_size}\n")
        f.write(f"grid_size={grid_size}\n")
        f.write(f"init_samples={init_samples}\n")
        f.write(f"sigma_mut={sigma_mut}\n")
        f.write(f"seed={seed}\n")
        f.write(f"trial_steps={trial_steps}\n")
        f.write(f"n_filled={archive.n_filled()}/{grid_size**2}\n")
        f.write(f"coverage={archive.coverage():.3f}\n")
        if archive.filled_mask().any():
            f.write(f"max_fit={float(archive.fit[archive.filled_mask()].max()):.4f}\n")
            f.write(f"mean_fit_filled={float(archive.fit[archive.filled_mask()].mean()):.4f}\n")
    print(f"  config   → {cfg_path}")

    # Coverage plot
    plot_path = os.path.join(out_dir, "coverage.png")
    _plot_archive(archive, plot_path,
                  title=f"MAP-Elites archive · {controller} · obs={observability}")
    print(f"  plot     → {plot_path}")


def _plot_archive(archive: GridArchive, out_path: str, title: str):
    fit = np.where(archive.filled_mask(), archive.fit, np.nan)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    lo0, hi0 = archive.BD0_RANGE
    lo1, hi1 = archive.BD1_RANGE
    # axis convention: rows are body_size (axis 0), cols are exertion (axis 1)
    im = ax.imshow(fit, origin='lower', aspect='auto',
                   extent=[lo1, hi1, lo0, hi0],
                   cmap='viridis', vmin=0.0, vmax=1.0)
    ax.set_xlabel('mean prey exertion  (|speed| / max)')
    ax.set_ylabel('body size  (gene-squashed)')
    ax.set_title(f"{title}\n"
                 f"coverage = {archive.n_filled()}/{archive.G**2} "
                 f"({100*archive.coverage():.1f}%)")
    plt.colorbar(im, ax=ax, label='prey fitness  (higher = survives longer)')
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mp.freeze_support()

    parser = argparse.ArgumentParser()
    parser.add_argument("--controller",    type=str, default='hebbian',
                        choices=list(CONTROLLER_REGISTRY))
    parser.add_argument("--observability", type=str, default='partial',
                        choices=['full', 'partial'])
    parser.add_argument("--pred-genome",   type=str, default=None,
                        help="path to pred_champion.npy (default: rep0 of same controller/obs)")
    parser.add_argument("--iterations",    type=int, default=2000,
                        help="total trial evaluations (init + mutation)")
    parser.add_argument("--batch",         type=int, default=16,
                        help="batch size per mutation step (workers in parallel)")
    parser.add_argument("--grid",          type=int, default=GRID_DEFAULT,
                        help="archive grid resolution per axis")
    parser.add_argument("--init-samples",  type=int, default=INIT_SAMPLES_DEFAULT)
    parser.add_argument("--sigma-mut",     type=float, default=SIGMA_MUT)
    parser.add_argument("--seed",          type=int, default=2000)
    parser.add_argument("--workers",       type=int,
                        default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out-dir",       type=str, default=None,
                        help="override output directory (default: results/map_elites/<ctrl>_<obs>_seed<S>)")
    args = parser.parse_args()

    pred_path = args.pred_genome or _find_default_pred(args.controller,
                                                       args.observability)

    suffix  = "" if args.observability == 'full' else "_partial"
    default_out = os.path.join(MAP_ELITES_ROOT,
                               f"{args.controller}{suffix}_seed{args.seed}")
    out_dir = args.out_dir or default_out

    run_map_elites(controller=args.controller,
                   observability=args.observability,
                   pred_genome_path=pred_path,
                   iterations=args.iterations,
                   batch_size=args.batch,
                   grid_size=args.grid,
                   init_samples=args.init_samples,
                   sigma_mut=args.sigma_mut,
                   seed=args.seed,
                   n_workers=args.workers,
                   out_dir=out_dir)
