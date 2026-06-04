"""
evolution_gym.py

Co-evolutionary GA using simulation.run_trial for fitness evaluation,
with multiprocessing to parallelise population evaluation across CPU cores.

Speed vs original:
    Parameter reductions alone:  ~8×  faster
    Multiprocessing (10 cores):  ~8×  faster
    Combined:                    ~60× faster  (hours → minutes on M4 Pro)

Default tuned config for M4 Pro (10 performance cores):
    POP_SIZE   = 50    individuals per population
    N_EPISODES = 3     episodes per matchup  (v4 default; was 1 in v3)
    OPPONENTS  = 3     total opponents sampled per eval  (was 8)
    MAX_STEPS  = 300   steps per episode  (was 600)
    N_WORKERS  = auto  (os.cpu_count() - 1)

Estimated runtime:  ~45-75 minutes for 200 generations on M4 Pro
                    (≈3× v3 due to the N_EPISODES bump)

Requirements:
    pip install gymnasium numpy matplotlib deap

Optional:
    pip install stable-baselines3 tqdm

Run:
    python evolution_gym.py
    python evolution_gym.py --generations 100 --workers 8
    python evolution_gym.py --compare-rl --rl-steps 200000
"""

import os
import sys
import time
import random
import argparse
import multiprocessing as mp
from multiprocessing import Pool
import numpy as np
import matplotlib.pyplot as plt

from deap import base, creator, tools, cma
from openai_es import build_strategy

# ── DEAP creator — must be at module level for pickling across processes ───────
# Guard prevents "already registered" warnings when workers reimport this module
if not hasattr(creator, "FitnessPred"):
    creator.create("FitnessPred", base.Fitness, weights=(1.0,))
if not hasattr(creator, "FitnessPrey"):
    creator.create("FitnessPrey", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Predator"):
    creator.create("Predator", list, fitness=creator.FitnessPred)
if not hasattr(creator, "Prey"):
    creator.create("Prey",     list, fitness=creator.FitnessPrey)

from simulation import (
    DEFAULT_CONTROLLER, CONTROLLER_REGISTRY,
    get_full_genome_size, get_network_genome_size,
    run_trial,
)

try:
    from creature_viz import save_champion_card, save_evolution_montage
    _VIZ = True
except ImportError:
    _VIZ = False
    def save_champion_card(*a, **kw): pass
    def save_evolution_montage(*a, **kw): pass

# ── Config ────────────────────────────────────────────────────────────────────
POP_SIZE      = 50
N_GENERATIONS = 200
HOF_SIZE      = 12
HOF_SAMPLE    = 2    # opponents from hall of fame  (was 4)
POP_SAMPLE    = 2    # opponents from current pop   (was 4)
# v4: N_EPISODES bumped from 1 → 3. Single-episode evaluation gave per-individual
# fitness a binomial SE ≈ 0.25 at p=0.5; CMA-ES rank selection partly laundered
# this, but for Hebbian — whose effective policy *changes within the trial* —
# the per-individual noise was high enough to corrupt covariance updates and
# almost certainly contributes to the disengagement-regime variance. 3 episodes
# halves the SE. Cost: ~3× wall-clock per training run.
# Set PP_V4_N_EPISODES=1 to recover v3 behaviour exactly.
N_EPISODES    = int(os.environ.get('PP_V4_N_EPISODES', '3'))
MAX_STEPS     = 300  # steps per episode             (was 600)
SIGMA_INIT    = 0.5
N_WORKERS     = max(1, (os.cpu_count() or 2) - 1)  # leave one core free
RESULTS_ROOT  = "./results"

LOG_INTERVAL = 25    # save champion card every N generations


def _run_dir(controller: str, replicate: int, observability: str = 'full',
             optimizer: str = 'cma') -> str:
    """Per-(controller, replicate, observability[, optimizer]) output directory.

    Default optimizer 'cma' keeps directory naming identical to v2 so the
    discovery/analysis pipeline doesn't need to change. Non-default optimizers
    get an explicit suffix to avoid clobbering results across optimizer runs.
    """
    obs_suffix = "" if observability == 'full' else f"_{observability}"
    opt_suffix = "" if optimizer == 'cma' else f"_{optimizer}"
    return os.path.join(
        RESULTS_ROOT, f"{controller}{obs_suffix}{opt_suffix}_rep{replicate}")


# ── Worker — must be top-level for pickle on macOS spawn ─────────────────────

def _eval_worker(args):
    """
    Evaluate one genome in `role` against a fixed opponent pool.
    Runs in a child process — no shared state.

    Uses simulation.run_trial directly so the genome under evaluation actually
    drives the controlled agent, and so training shares the exact fitness path
    used by the analysis pipeline (run_trial / evaluate_against_set).

    args: (genome_list, role, opponents_list_of_lists, controller,
           observability, eval_seed, max_steps, replicate_seed)
    Returns mean fitness across opponents × episodes.
    """
    (genome_list, role, opponents, controller, observability,
     eval_seed, max_steps, replicate_seed) = args

    # Deterministic spawn positions: makes re-runs with the same replicate
    # reproduce exactly, and gives every individual in this (generation, role)
    # an identical set of spawn configs — common random numbers, so CMA-ES
    # ranks individuals on skill rather than spawn luck.
    np.random.seed(eval_seed)

    genome = np.array(genome_list, dtype=np.float32)

    scores = []
    for opp_idx, opp in enumerate(opponents):
        opp_g = np.array(opp, dtype=np.float32)
        for ep in range(N_EPISODES):
            # Per-trial seed: every individual in the population faces the SAME
            # arena layout for this (opponent, episode) slot, but the slot
            # itself rotates layouts. Common random numbers within the gen,
            # diversity across the gen — CMA-ES ranking stays clean.
            trial_seed = (eval_seed * 31 + opp_idx * 7 + ep) & 0x7FFF_FFFF
            if role == 'predator':
                res = run_trial(genome, opp_g, n_steps=max_steps,
                                pred_controller=controller,
                                prey_controller=controller,
                                observability=observability,
                                trial_seed=trial_seed,
                                replicate_seed=replicate_seed)
                scores.append(res['pred_fitness'])
            else:
                res = run_trial(opp_g, genome, n_steps=max_steps,
                                pred_controller=controller,
                                prey_controller=controller,
                                observability=observability,
                                trial_seed=trial_seed,
                                replicate_seed=replicate_seed)
                scores.append(res['prey_fitness'])

    return float(np.mean(scores)) if scores else 0.0


# ── Opponent pool ─────────────────────────────────────────────────────────────

def build_opponent_pool(pop, hof_items, controller):
    """Return plain Python lists (pickle-safe) from pop + HoF."""
    current = [list(map(float, ind))
               for ind in random.sample(pop, min(POP_SAMPLE, len(pop)))]
    hof_s   = ([list(map(float, g))
                for g in random.sample(hof_items, min(HOF_SAMPLE, len(hof_items)))]
               if hof_items else [])
    pool = current + hof_s
    return pool if pool else [[0.0] * get_full_genome_size(controller)]


# ── Parallel evaluation ───────────────────────────────────────────────────────

def evaluate_population_parallel(worker_pool, pop, role, opp_pop, opp_hof_items,
                                 controller, observability='full',
                                 gen=0, base_seed=0, max_steps=MAX_STEPS,
                                 replicate_seed: int | None = None):
    """
    Scatter population across worker processes, collect fitness scores.
    All individuals share the same opponent pool (sampled once per generation).

    A single spawn seed is derived per (generation, role) and shared by every
    individual evaluated this generation, so they are ranked under identical
    spawn conditions (common random numbers) and the whole run is reproducible.
    """
    opponents = build_opponent_pool(opp_pop, opp_hof_items, controller)
    eval_seed = (base_seed * 1_000_003 + gen * 1_009
                 + (1 if role == 'prey' else 0)) % 2_147_483_647
    args      = [(list(map(float, ind)), role, opponents, controller,
                  observability, eval_seed, max_steps, replicate_seed)
                 for ind in pop]
    scores    = worker_pool.map(_eval_worker, args)
    for ind, score in zip(pop, scores):
        ind.fitness.values = (score,)


# ── Hall of fame ──────────────────────────────────────────────────────────────

class HallOfFame:
    """Persistent archive of strong past opponents (Rosin & Belew 1997).

    Each `update()` merges the current generation's individuals into the
    archive and keeps the top `maxsize` by historical fitness. Old strong
    individuals stay in the pool across generations so the current
    population can't "forget" how to handle them — the core defense
    against coevolutionary disengagement.

    Prior versions of this class replaced `_items` with the current
    generation's elites only, which made the HoF behave as a fresh
    elite sample of each generation rather than a historical archive.
    Restored to its advertised semantics 2026-05-31.
    """

    def __init__(self, maxsize):
        self.maxsize = maxsize
        self._items  = []   # list of np.ndarray — genomes
        self._fits   = []   # parallel list of evaluated fitnesses

    def update(self, pop):
        new_fits, new_items = [], []
        for ind in pop:
            if ind.fitness.valid:
                new_fits.append(float(ind.fitness.values[0]))
                new_items.append(np.array(ind, dtype=np.float32))
        all_fits  = self._fits  + new_fits
        all_items = self._items + new_items
        if not all_fits:
            return
        order = sorted(range(len(all_fits)),
                       key=lambda i: -all_fits[i])[:self.maxsize]
        self._items = [all_items[i] for i in order]
        self._fits  = [all_fits[i]  for i in order]

    def sample(self, k):
        k = min(k, len(self._items))
        return random.sample(self._items, k) if k > 0 else []

    def __len__(self):
        return len(self._items)


# ── Progress bar ──────────────────────────────────────────────────────────────

def _make_pbar(n):
    try:
        from tqdm import tqdm
        return tqdm(total=n, desc="evolving", unit="gen")
    except ImportError:
        return None


# ── TensorBoard writer ────────────────────────────────────────────────────────

def _make_writer(run_dir: str):
    """
    Return a SummaryWriter if tensorboard is installed, otherwise a no-op stub.
    Install:  pip install tensorboard
    Launch:   tensorboard --logdir <run_dir>/tb   (in a separate terminal)
    """
    tb_dir = os.path.join(run_dir, "tb")
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=tb_dir)
        print(f"TensorBoard logging → {tb_dir}")
        print(f"  Run:  tensorboard --logdir {tb_dir}")
        print(f"  Then open http://localhost:6006\n")
        return writer
    except ImportError:
        pass
    try:
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=tb_dir)
        return writer
    except ImportError:
        pass
    # Fallback: tensorflow tensorboard
    try:
        import tensorflow as tf
        return tf.summary.create_file_writer(tb_dir)
    except ImportError:
        pass

    # No tensorboard found — return a silent no-op stub
    print("TensorBoard not found — install with:  pip install tensorboard")
    print("Continuing without live dashboard.\n")

    class _NoOpWriter:
        def add_scalar(self, *a, **kw): pass
        def add_histogram(self, *a, **kw): pass
        def add_text(self, *a, **kw): pass
        def flush(self): pass
        def close(self): pass

    return _NoOpWriter()


def _tb_log(writer, gen, pm, pb, ym, yb, pf, yf, elapsed,
             pred_pop, prey_pop, hof_pred, hof_prey):
    """Write all per-generation metrics to TensorBoard."""

    # ── Fitness ───────────────────────────────────────────────────────────────
    writer.add_scalar("fitness/pred_mean",  pm, gen)
    writer.add_scalar("fitness/pred_best",  pb, gen)
    writer.add_scalar("fitness/prey_mean",  ym, gen)
    writer.add_scalar("fitness/prey_best",  yb, gen)

    # Fitness gap — positive means predator is winning
    writer.add_scalar("fitness/gap_pred_minus_prey", pm - ym, gen)

    # ── Population diversity (std of fitness scores) ──────────────────────────
    writer.add_scalar("diversity/pred_fitness_std", float(np.std(pf)), gen)
    writer.add_scalar("diversity/prey_fitness_std", float(np.std(yf)), gen)

    # Genome diversity — mean std across all gene positions in the population
    pred_arr = np.array([list(ind) for ind in pred_pop], dtype=np.float32)
    prey_arr = np.array([list(ind) for ind in prey_pop], dtype=np.float32)
    writer.add_scalar("diversity/pred_genome_std",
                      float(np.mean(np.std(pred_arr, axis=0))), gen)
    writer.add_scalar("diversity/prey_genome_std",
                      float(np.mean(np.std(prey_arr, axis=0))), gen)

    # ── Hall of fame size ─────────────────────────────────────────────────────
    writer.add_scalar("hall_of_fame/pred_size", len(hof_pred), gen)
    writer.add_scalar("hall_of_fame/prey_size", len(hof_prey), gen)

    # ── Timing ────────────────────────────────────────────────────────────────
    writer.add_scalar("timing/seconds_per_gen", elapsed, gen)

    # ── Fitness distributions as histograms (every 10 gens to keep it fast) ──
    if gen % 10 == 0:
        writer.add_histogram("histograms/pred_fitness", np.array(pf), gen)
        writer.add_histogram("histograms/prey_fitness", np.array(yf), gen)

    writer.flush()


# ── Main loop ─────────────────────────────────────────────────────────────────

def run_coevolution(n_generations=N_GENERATIONS, n_workers=N_WORKERS,
                    controller: str = DEFAULT_CONTROLLER,
                    replicate:  int = 0,
                    seed:       int | None = None,
                    observability: str = 'full',
                    optimizer: str = 'cma',
                    snapshot_every: int = 0,
                    max_steps: int = MAX_STEPS):
    """
    One co-evolution run for a given controller + replicate.

    Paired-seed protocol: replicate k uses seed = (seed_root + k) for every
    controller, so replicate-k-of-Hebbian and replicate-k-of-ESN share their
    body-gene initial draw, opponent shuffling, etc. — enabling a paired
    Wilcoxon test downstream.
    """
    if controller not in CONTROLLER_REGISTRY:
        raise ValueError(f"Unknown controller '{controller}'.")

    if seed is None:
        seed = 1000 + replicate          # paired across architectures
    random.seed(seed)
    np.random.seed(seed)

    full_size = get_full_genome_size(controller)
    net_size  = get_network_genome_size(controller)
    run_dir   = _run_dir(controller, replicate, observability, optimizer)
    creature_dir = os.path.join(run_dir, "creatures")
    pop_dir      = os.path.join(run_dir, "populations")
    os.makedirs(run_dir, exist_ok=True)
    if snapshot_every:
        os.makedirs(pop_dir, exist_ok=True)

    # Optimizer strategies — CMA-ES (default) or OpenAI-ES (v3 critique #4).
    # Both expose the same generate/update interface so the loop below is
    # optimizer-agnostic.
    strat_pred = build_strategy(optimizer, centroid=[0.0]*full_size,
                                sigma=SIGMA_INIT, lambda_=POP_SIZE,
                                seed=seed)
    strat_prey = build_strategy(optimizer, centroid=[0.0]*full_size,
                                sigma=SIGMA_INIT, lambda_=POP_SIZE,
                                seed=seed + 1 if seed is not None else None)

    tb_pred = base.Toolbox()
    tb_pred.register("generate", strat_pred.generate, creator.Predator)
    tb_pred.register("update",   strat_pred.update)

    tb_prey = base.Toolbox()
    tb_prey.register("generate", strat_prey.generate, creator.Prey)
    tb_prey.register("update",   strat_prey.update)

    hof_pred = HallOfFame(HOF_SIZE)
    hof_prey = HallOfFame(HOF_SIZE)

    pred_pop = tb_pred.generate()
    prey_pop = tb_prey.generate()

    fitness_log        = []
    time_log           = []
    champion_snapshots = []    # (gen, pred_g, prey_g, pred_fit, prey_fit)
    best_pred_fit = -np.inf
    best_prey_fit = -np.inf
    best_pred_g   = np.zeros(full_size, dtype=np.float32)
    best_prey_g   = np.zeros(full_size, dtype=np.float32)

    print(f"\n{'='*62}")
    print(f"  Predator-prey co-evolution  ({controller}/{observability}, replicate {replicate}, seed {seed})")
    print(f"  network_genes={net_size}  full_genome={full_size}  pop={POP_SIZE}  gen={n_generations}")
    print(f"  max_steps={max_steps}  episodes={N_EPISODES}  "
          f"opponents={POP_SAMPLE+HOF_SAMPLE}")
    print(f"  workers={n_workers}  (available cores: {os.cpu_count()})")
    print(f"  output → {run_dir}/")
    print(f"{'='*62}\n")

    hdr = (f"{'Gen':>5}  {'Pred μ':>8}  {'Pred ★':>8}  "
           f"{'Prey μ':>8}  {'Prey ★':>8}  {'s/gen':>6}  ETA")
    print(hdr); print("─" * len(hdr))

    pbar   = _make_pbar(n_generations)
    writer = _make_writer(run_dir)

    writer.add_text('config',
        f'controller={controller} observability={observability} '
        f'replicate={replicate} seed={seed} '
        f'pop={POP_SIZE} gen={n_generations} max_steps={max_steps} '
        f'episodes={N_EPISODES} workers={n_workers} genome={net_size}', 0)

    # Use 'spawn' explicitly — safe on macOS and Windows
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=n_workers) as worker_pool:

        for gen in range(n_generations):
            t0 = time.perf_counter()

            evaluate_population_parallel(
                worker_pool, pred_pop, 'predator',
                prey_pop, hof_prey._items, controller, observability,
                gen=gen, base_seed=seed, max_steps=max_steps,
                replicate_seed=seed)
            evaluate_population_parallel(
                worker_pool, prey_pop, 'prey',
                pred_pop, hof_pred._items, controller, observability,
                gen=gen, base_seed=seed, max_steps=max_steps,
                replicate_seed=seed)

            tb_pred.update(pred_pop)
            tb_prey.update(prey_pop)

            hof_pred.update(pred_pop)
            hof_prey.update(prey_pop)

            pf = [ind.fitness.values[0] for ind in pred_pop]
            yf = [ind.fitness.values[0] for ind in prey_pop]

            pm, pb = float(np.mean(pf)), float(np.max(pf))
            ym, yb = float(np.mean(yf)), float(np.max(yf))
            elapsed = time.perf_counter() - t0

            fitness_log.append((pm, ym))
            time_log.append(elapsed)

            if pb > best_pred_fit:
                best_pred_fit = pb
                best_pred_g   = np.array(pred_pop[int(np.argmax(pf))], dtype=np.float32)
            if yb > best_prey_fit:
                best_prey_fit = yb
                best_prey_g   = np.array(prey_pop[int(np.argmax(yf))], dtype=np.float32)

            # ── Champion snapshot + creature card ──────────────────────────
            cur_pred_g = np.array(pred_pop[int(np.argmax(pf))], dtype=np.float32)
            cur_prey_g = np.array(prey_pop[int(np.argmax(yf))], dtype=np.float32)
            if gen % LOG_INTERVAL == 0 or gen == n_generations - 1:
                champion_snapshots.append((gen, cur_pred_g, cur_prey_g, pb, yb))
                if _VIZ:
                    card = save_champion_card(
                        cur_pred_g, cur_prey_g, gen, pb, yb, creature_dir)
                    if card:
                        print(f"       creature card → {os.path.basename(card)}")

            # ── Full-population snapshot (v3 critique #5) ──────────────────
            # Saves the entire CMA-ES population every `snapshot_every` gens
            # so analysis_trajectory.py can run PERMANOVA at intermediate
            # checkpoints, not just on the final champion. ~50KB per snapshot
            # at pop=50, full=220 floats.
            if snapshot_every and (gen % snapshot_every == 0 or gen == n_generations - 1):
                pred_arr = np.array([list(ind) for ind in pred_pop], dtype=np.float32)
                prey_arr = np.array([list(ind) for ind in prey_pop], dtype=np.float32)
                np.savez(
                    os.path.join(pop_dir, f"gen_{gen:04d}.npz"),
                    pred_pop=pred_arr, prey_pop=prey_arr,
                    pred_fit=np.array(pf, dtype=np.float32),
                    prey_fit=np.array(yf, dtype=np.float32),
                    gen=gen,
                )

            if gen % 10 == 0 or gen == n_generations - 1:
                mean_t = float(np.mean(time_log))
                eta_s  = mean_t * (n_generations - gen - 1)
                eta    = f"{eta_s/60:.1f}m" if eta_s > 60 else f"{eta_s:.0f}s"
                print(f"{gen:>5}  {pm:>8.3f}  {pb:>8.3f}  "
                      f"{ym:>8.3f}  {yb:>8.3f}  {elapsed:>5.1f}s  {eta}")

            if pbar:
                pbar.set_postfix(p=f"{pm:.3f}", y=f"{ym:.3f}",
                                 t=f"{elapsed:.1f}s")
                pbar.update(1)

            # TensorBoard logging
            _tb_log(writer, gen, pm, pb, ym, yb, pf, yf, elapsed,
                    pred_pop, prey_pop, hof_pred, hof_prey)

            pred_pop = tb_pred.generate()
            prey_pop = tb_prey.generate()

    if pbar:
        pbar.close()
    writer.close()

    total = sum(time_log)
    print(f"\n{'='*62}")
    print(f"  Finished {n_generations} generations in {total/60:.1f} min "
          f"({float(np.mean(time_log)):.1f}s/gen avg)")
    print(f"  Best predator fitness : {best_pred_fit:.4f}")
    print(f"  Best prey fitness     : {best_prey_fit:.4f}")
    print(f"{'='*62}\n")

    fl = np.array(fitness_log)
    np.save(os.path.join(run_dir, "fitness_log.npy"),   fl)
    np.save(os.path.join(run_dir, "time_log.npy"),      np.array(time_log))
    np.save(os.path.join(run_dir, "pred_champion.npy"), best_pred_g)
    np.save(os.path.join(run_dir, "prey_champion.npy"), best_prey_g)
    # Record the config alongside artifacts so analysis.py doesn't have to guess
    with open(os.path.join(run_dir, "config.txt"), "w") as f:
        f.write(f"controller={controller}\nobservability={observability}\n"
                f"replicate={replicate}\nseed={seed}\n"
                f"n_generations={n_generations}\npop_size={POP_SIZE}\n"
                f"max_steps={max_steps}\nn_episodes={N_EPISODES}\n"
                f"optimizer={optimizer}\n")
    print(f"Results saved to {run_dir}/")

    if _VIZ and champion_snapshots:
        save_evolution_montage(champion_snapshots, creature_dir)
    _plot_results(fl, time_log, run_dir)
    return best_pred_g, best_prey_g


# ── Plotting ──────────────────────────────────────────────────────────────────

def _plot_results(fl, time_log, run_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.plot(fl[:, 0], color='#f85149', lw=1.8, label='Predator μ')
    ax.plot(fl[:, 1], color='#3fb950', lw=1.8, label='Prey μ')
    ax.axhline(0, color='#444', lw=0.8, ls='--')
    ax.set_xlabel("Generation"); ax.set_ylabel("Mean episode reward")
    ax.set_title("Fitness curves"); ax.legend(); ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(time_log, color='#79c0ff', lw=1.2, label='per gen')
    ax.axhline(float(np.mean(time_log)), color='#f0883e', lw=1.4, ls='--',
               label=f'mean {float(np.mean(time_log)):.1f}s')
    ax.set_xlabel("Generation"); ax.set_ylabel("Seconds")
    ax.set_title("Time per generation"); ax.legend(); ax.grid(alpha=0.25)

    plt.tight_layout()
    path = os.path.join(run_dir, "results.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Required for 'spawn' start method on macOS / Windows
    mp.freeze_support()

    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", type=str, default=DEFAULT_CONTROLLER,
                        choices=list(CONTROLLER_REGISTRY),
                        help="neural controller architecture")
    parser.add_argument("--observability", type=str, default='full',
                        choices=['full', 'partial'],
                        help="'partial' occludes opponent beyond visibility radius")
    parser.add_argument("--replicate",  type=int, default=0,
                        help="replicate index; paired seed across architectures")
    parser.add_argument("--seed",       type=int, default=None,
                        help="override paired seed (defaults to 1000 + replicate)")
    parser.add_argument("--generations", type=int, default=N_GENERATIONS)
    parser.add_argument("--workers",     type=int, default=N_WORKERS)
    parser.add_argument("--pop",         type=int, default=POP_SIZE)
    parser.add_argument("--results-root", type=str, default=RESULTS_ROOT,
                        help="output root dir (use a scratch dir for sweeps)")
    parser.add_argument("--optimizer", type=str, default='cma',
                        choices=['cma', 'openai-es'],
                        help="evolutionary optimizer (v3 critique #4)")
    parser.add_argument("--snapshot-every", type=int, default=0,
                        help="save full CMA population every N gens "
                             "(v3 critique #5; 0 = champion only, v2 behaviour)")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS,
                        help="trial length in steps (default 300). Increase for "
                             "the sensor-flip experiment so plasticity has time "
                             "to adapt after the perturbation.")
    args = parser.parse_args()

    if args.pop != POP_SIZE:
        POP_SIZE = args.pop  # noqa: F811 — intentional CLI override
    if args.results_root != RESULTS_ROOT:
        RESULTS_ROOT = args.results_root  # noqa: F811 — intentional CLI override

    run_coevolution(
        n_generations=args.generations,
        n_workers=args.workers,
        controller=args.controller,
        replicate=args.replicate,
        seed=args.seed,
        observability=args.observability,
        optimizer=args.optimizer,
        snapshot_every=args.snapshot_every,
        max_steps=args.max_steps,
    )
