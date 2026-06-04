"""
analysis.py

Post-hoc analysis pipeline for the controller comparison.

Walks `results/<controller>_rep<N>/` directories produced by
evolution_gym.py and computes:

  1. Champion trait vectors per (controller, replicate) — 5-dim
     morphology vectors for predator and prey.
  2. Behavioural feature vectors — catch rate, time-to-catch, mean
     separation, mean speeds — by re-running champion-vs-champion
     trials against the co-evolved opponent.
  3. **PERMANOVA** (Anderson 2001) across architectures on the trait
     and behavioural matrices — directly answers "is between-group
     variance > within-group variance?" (Jim Warren's framing).
  4. **Variance ratio** trace(B)/trace(W) as effect size.
  5. **2D PCA** projection of trait vectors coloured by architecture.
  6. **Lesion analysis** — re-evaluate Hebbian champions with frozen
     plasticity, ESN champions with scrambled reservoir state. Catch-rate
     drop quantifies whether the memory mechanism is being exploited.

Outputs:
  results/analysis/
    summary.txt          — text report
    trait_pca.png        — PCA scatter
    lesion_results.png   — lesion bar chart
    behaviour.csv        — raw behavioural feature table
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
    parse_body_genes, apply_body_constraints, run_trial,
    get_full_genome_size, get_obstacles,
    PP_SENSOR_FLIP_STEP, PP_SENSOR_FLIP_RAMP, _flip_perm_for_trial,
)

try:
    from scipy.stats import mannwhitneyu
except ImportError:
    mannwhitneyu = None

RESULTS_ROOT = "./results"
ANALYSIS_DIR = os.path.join(RESULTS_ROOT, "analysis")

# v4: replicate-seed convention. Training uses `seed = 1000 + replicate`
# (the paired-seed protocol). Analysis must reconstruct the same seed so
# v4 ESN champions get the correct per-replicate reservoir; without this
# the ESN's readout is applied to the v3 shared reservoir and the
# champion appears broken (catch rate collapses to ≈ random floor).
def replicate_seed_for(rep: int) -> int:
    return 1000 + int(rep)


# How many fresh trials per champion for behavioural feature extraction
BEHAVIOUR_TRIALS = 20
TRIAL_STEPS      = 300

# Lesion analysis trials
LESION_TRIALS    = 20

# Random-floor baseline trials per (controller, replicate)
RANDOM_FLOOR_TRIALS = 30

# Tournament & swap trials
TOURNAMENT_TRIALS = 10
SWAP_TRIALS       = 15

# Permutation count for PERMANOVA
N_PERM = 999

# Agent.reset() draws spawn positions from the global np.random stream. Seeding
# it to this value before each trial batch makes the whole analysis reproducible
# and pairs spawn positions across compared variants (intact vs lesioned, body
# vs controller swap), so reported deltas reflect the manipulation rather than
# spawn luck. With matched trial counts, behavioural catch_rate, lesion intact,
# and swap intact then measure the same quantity instead of three noisy draws.
SPAWN_SEED = 777

# Per-trial seeds are derived deterministically from this base. Lets us drive
# PP_RANDOMIZE_OBSTACLES (which needs a non-None trial_seed to actually sample
# a layout) while keeping the analysis reproducible.
TRIAL_SEED_BASE = 200_000


def _flip_alpha(step: int) -> float:
    """Match run_trial's sensor-flip ramp logic for manual loops."""
    if PP_SENSOR_FLIP_STEP and step >= PP_SENSOR_FLIP_STEP:
        if PP_SENSOR_FLIP_RAMP > 0:
            return min(1.0, (step - PP_SENSOR_FLIP_STEP + 1) / float(PP_SENSOR_FLIP_RAMP))
        return 1.0
    return 0.0


def _apply_flip(s, alpha, perm):
    if alpha <= 0.0:
        return s
    return (1.0 - alpha) * s + alpha * s[perm]


# ── Discovery ─────────────────────────────────────────────────────────────────

# v3: optionally match an `_<optimizer>` segment between the obs and rep parts
# so dirs like  hebbian_partial_openai-es_rep0  are discovered. The optimizer
# value is captured but the analysis pipeline doesn't currently use it — keep
# different optimizers in different --results-root dirs to avoid mixing them.
# Built from CONTROLLER_REGISTRY so any controller with an underscore in its
# name (e.g. `mod_hebbian`) is matched correctly. v3's literal `[a-zA-Z0-9]+`
# silently dropped underscore-containing names — they parsed as
# ctrl=`mod`, opt=`hebbian`, which failed the `_rep` suffix anchor and got
# discarded entirely. To add a controller, just register it in
# CONTROLLER_REGISTRY; the regex picks it up automatically on next import.
_RUN_DIR_RE = re.compile(
    r"^(?P<ctrl>" + "|".join(re.escape(c) for c in CONTROLLER_REGISTRY) + r")"
    r"(?:_(?P<obs>partial))?(?:_(?P<opt>[a-zA-Z0-9-]+))?_rep(?P<rep>\d+)$"
)


def discover_runs(root: str = RESULTS_ROOT, observability: str = 'full') -> dict:
    """
    Walk `root` looking for <controller>(_partial)?_rep<N>/ directories that
    contain pred_champion.npy + prey_champion.npy. Filter by observability mode.
    Returns:  { controller: { replicate: (pred_path, prey_path) } }
    """
    runs: dict = {c: {} for c in CONTROLLER_REGISTRY}
    for path in sorted(glob.glob(os.path.join(root, "*_rep*"))):
        if not os.path.isdir(path): continue
        m = _RUN_DIR_RE.match(os.path.basename(path))
        if not m: continue
        ctrl = m.group('ctrl')
        obs  = m.group('obs') or 'full'
        if ctrl not in CONTROLLER_REGISTRY: continue
        if obs != observability:            continue
        rep  = int(m.group('rep'))
        pred = os.path.join(path, "pred_champion.npy")
        prey = os.path.join(path, "prey_champion.npy")
        if os.path.exists(pred) and os.path.exists(prey):
            runs[ctrl][rep] = (pred, prey)
    return runs


# ── Trait vector extraction ───────────────────────────────────────────────────

def trait_vector(genome: np.ndarray) -> np.ndarray:
    """5-dim trait vector after body-size constraint."""
    body_genes = np.asarray(genome[:N_BODY_GENES], dtype=np.float32)
    traits     = apply_body_constraints(parse_body_genes(body_genes))
    return np.array([traits[k] for k in TRAIT_KEYS], dtype=np.float32)


# ── Behavioural features ──────────────────────────────────────────────────────

def behavioural_features(pred_g, prey_g, controller, n_trials=BEHAVIOUR_TRIALS,
                         pred_controller=None, prey_controller=None,
                         observability='full',
                         replicate_seed: int | None = None) -> dict:
    """
    Run n_trials of predator vs prey, return mean behavioural features.
    Random spawn positions provide trial-to-trial variation.

    `replicate_seed` should be the same seed the champions were *trained*
    under (1000 + rep by convention). For v4 ESN champions this is load-
    bearing — see the module-level `replicate_seed_for` docstring.
    """
    pred_ctrl = pred_controller or controller
    prey_ctrl = prey_controller or controller

    np.random.seed(SPAWN_SEED)
    catches, catch_steps, caught_only_steps, mean_dists = [], [], [], []

    for i in range(n_trials):
        res = run_trial(pred_g, prey_g, n_steps=TRIAL_STEPS,
                        pred_controller=pred_ctrl,
                        prey_controller=prey_ctrl,
                        observability=observability,
                        record_diagnostics=True,
                        trial_seed=TRIAL_SEED_BASE + i,
                        replicate_seed=replicate_seed)
        catches.append(1 if res['caught'] else 0)
        catch_steps.append(res['catch_step'] if res['caught'] else TRIAL_STEPS)
        if res['caught']:
            caught_only_steps.append(res['catch_step'])
        mean_dists.append(float(np.mean(res['diag']['dist'])))

    return {
        'catch_rate':            float(np.mean(catches)),
        'mean_catch_step':       float(np.mean(catch_steps)),  # legacy: conflated with failures
        'mean_catch_step_caught': float(np.mean(caught_only_steps)) if caught_only_steps else float('nan'),
        'mean_separation':       float(np.mean(mean_dists)),
    }


# ── PERMANOVA + variance ratio ────────────────────────────────────────────────

def _euclidean_distance_matrix(X: np.ndarray) -> np.ndarray:
    diff = X[:, None, :] - X[None, :, :]
    return np.sqrt((diff * diff).sum(-1))


def permanova(X: np.ndarray, labels: np.ndarray, n_perm: int = N_PERM,
              rng_seed: int = 0, standardize: bool = True):
    """
    Permutational MANOVA on squared Euclidean distances.

    Feature columns are z-scored by default (standardize=True). This matters
    whenever the feature axes live on different numeric scales. The behaviour
    matrix is the egregious case: it mixes catch_rate ∈ [0,1] with
    mean_catch_step_caught ∈ [~150,600] and mean_separation ∈ [~140,220], so a
    *raw*-Euclidean PERMANOVA is ~86% driven by catch-step, ~14% by separation,
    and ~0% by catch_rate — i.e. the omnibus silently ignores the behavioural
    feature we care about most, and the 3-feature test is numerically identical
    to dropping catch_rate entirely. (Verified on results_v4_headline: raw
    F=2.74/p=0.040/VR=0.229 vs z-scored F=1.34/p=0.229/VR=0.112.) The morphology
    matrices have the same issue more mildly (turn_mult ≈ 53% of trait variance,
    speed_mult ≈ 2%).

    Z-scoring gives every feature equal weight, so the test answers "do the
    groups differ across their behavioural/morphological *profile*" rather than
    "do they differ on whichever feature happens to span the widest numeric
    range." The reported variance_ratio is then a scale-free effect size.

    Set standardize=False to reproduce the pre-2026-06-01 raw-scale numbers.
    Constant columns (std == 0) carry no discriminating information and are left
    at zero rather than divided by zero.

    Returns dict with:
        pseudo_F         — observed pseudo-F statistic
        p_value          — permutation p-value
        variance_ratio   — trace(B) / trace(W); effect-size analogue
        n_per_group      — group counts
    """
    X      = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    N      = X.shape[0]
    groups, counts = np.unique(labels, return_counts=True)
    g = len(groups)
    if g < 2 or N <= g:
        return {'pseudo_F': float('nan'), 'p_value': float('nan'),
                'variance_ratio': float('nan'), 'n_per_group': dict(zip(groups.tolist(), counts.tolist()))}

    if standardize:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0          # leave constant columns at 0 (no info)
        X = (X - mu) / sd

    D2 = _euclidean_distance_matrix(X) ** 2
    SS_total = D2.sum() / (2.0 * N)

    def ss_within(lbls):
        ss = 0.0
        for grp, cnt in zip(*np.unique(lbls, return_counts=True)):
            mask = (lbls == grp)
            ss += D2[np.ix_(mask, mask)].sum() / (2.0 * cnt)
        return ss

    SS_W = ss_within(labels)
    SS_B = SS_total - SS_W
    F_obs = (SS_B / (g - 1)) / (SS_W / (N - g)) if SS_W > 0 else float('inf')

    # Variance ratio in trait space (between vs within group scatter)
    overall_mean = X.mean(axis=0)
    B = np.zeros((X.shape[1], X.shape[1]))
    W = np.zeros_like(B)
    for grp in groups:
        Xg = X[labels == grp]
        mg = Xg.mean(axis=0)
        diff = (mg - overall_mean)[:, None]
        B += len(Xg) * (diff @ diff.T)
        Xc = Xg - mg
        W += Xc.T @ Xc
    var_ratio = float(np.trace(B) / np.trace(W)) if np.trace(W) > 0 else float('inf')

    # Permutation test
    rng = np.random.default_rng(rng_seed)
    n_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(N)
        SS_W_p = ss_within(labels[perm])
        SS_B_p = SS_total - SS_W_p
        F_p    = (SS_B_p / (g - 1)) / (SS_W_p / (N - g)) if SS_W_p > 0 else float('inf')
        if F_p >= F_obs:
            n_ge += 1
    p_val = (n_ge + 1) / (n_perm + 1)

    return {
        'pseudo_F':       float(F_obs),
        'p_value':        float(p_val),
        'variance_ratio': var_ratio,
        'n_per_group':    dict(zip(groups.tolist(), counts.tolist())),
    }


# ── PCA ───────────────────────────────────────────────────────────────────────

def pca_2d(X: np.ndarray):
    Xc = X - X.mean(axis=0)
    # Truncated SVD via full SVD on small data
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ Vt[:2].T
    explained = (S[:2] ** 2) / (S ** 2).sum()
    return proj, explained


# ── Lesion analysis ───────────────────────────────────────────────────────────

def lesion_eval(pred_g, prey_g, controller, mode: str,
                n_trials=LESION_TRIALS, observability='full',
                replicate_seed: int | None = None) -> dict:
    """
    mode ∈ {'intact', 'lesion', 'lesion_modulation'}. The 'lesion' mode
    disables the controller's main memory mechanism; 'lesion_modulation'
    is mod_hebbian-only and disables just the modulation gate (so the
    plasticity rule still runs, but without the reward-like signal).

    `replicate_seed` must match training (= 1000 + rep) for v4 ESN — see
    `replicate_seed_for`.
    """
    from simulation import Agent
    np.random.seed(SPAWN_SEED)
    catches, catch_steps = [], []
    for i in range(n_trials):
        trial_seed = TRIAL_SEED_BASE + i
        obstacles  = get_obstacles(trial_seed)
        pred = Agent(pred_g, 'predator', controller, observability=observability,
                     obstacles=obstacles, replicate_seed=replicate_seed)
        prey = Agent(prey_g, 'prey',     controller, observability=observability,
                     obstacles=obstacles, replicate_seed=replicate_seed)

        if mode == 'lesion':
            if controller == 'hebbian':
                pred.network.lesion_freeze_plasticity = True
            elif controller == 'mod_hebbian':
                # Default "lesion" for mod_hebbian = freeze plasticity, same
                # as plain Hebbian. Tests whether plasticity (modulated or not)
                # is being used.
                pred.network.lesion_freeze_plasticity = True
            elif controller == 'esn':
                pred.network.lesion_scramble_state = True
        elif mode == 'lesion_modulation':
            # mod_hebbian-only: keep the plasticity rule active but pin the
            # modulation gate to R=1. Isolates "modulation helps" from
            # "plasticity helps" — see v4_changes.md 1.7.
            if controller == 'mod_hebbian':
                pred.network.lesion_freeze_modulation = True

        perm = _flip_perm_for_trial(trial_seed)
        caught = False; catch_step = -1
        for step in range(TRIAL_STEPS):
            alpha = _flip_alpha(step)
            ps = _apply_flip(pred.get_sensors(prey), alpha, perm)
            ys = _apply_flip(prey.get_sensors(pred), alpha, perm)
            pred.step(ps); prey.step(ys)
            d = float(np.sqrt((pred.x - prey.x) ** 2 + (pred.y - prey.y) ** 2))
            if d < pred.effective_catch_dist:
                caught = True; catch_step = step; break
        catches.append(1 if caught else 0)
        catch_steps.append(catch_step if caught else TRIAL_STEPS)

    return {
        'catch_rate':      float(np.mean(catches)),
        'mean_catch_step': float(np.mean(catch_steps)),
    }


# ── mod_hebbian modulation_scale probe (v4 §16.4) ────────────────────────────

def probe_modulation_scale(pred_g: np.ndarray) -> float:
    """
    Decode the predator's evolved `modulation_scale` from a mod_hebbian genome.
    Returns the squashed gate magnitude in [-MOD_LIMIT, +MOD_LIMIT].

    Used to disambiguate §16.4 Reading B (evolution silenced the gate → scale ≈ 0
    → mod_hebbian is effectively MLP) from Reading A (gate is active but the
    initial weights also work without plasticity).
    """
    from modulated_hebbian import ModulatedHebbianNetwork
    from simulation import N_INPUTS, N_OUTPUTS, get_hidden_size
    n_in, n_hid, n_out = N_INPUTS, get_hidden_size('mod_hebbian'), N_OUTPUTS
    used_net = ModulatedHebbianNetwork.genome_size(n_in, n_hid, n_out)
    # Match Agent.__init__: skip body, then take the used network genes.
    # Tail padding (CMA-ES dummy genes) is ignored, exactly as the forward
    # pass does.
    network_genes = pred_g[N_BODY_GENES:N_BODY_GENES + used_net]
    net = ModulatedHebbianNetwork(network_genes, n_in, n_hid, n_out)
    return float(net.modulation_scale)


# ── Bootstrap CI ──────────────────────────────────────────────────────────────

def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05,
                 rng_seed: int = 42):
    """
    Percentile bootstrap CI on the mean of `values`.
    Returns (mean, lo, hi). Resampling is over the items in `values`,
    so for per-replicate data this gives a CI on the group-level mean.
    """
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float('nan'), float('nan'), float('nan')
    if len(values) == 1:
        v = float(values[0])
        return v, v, v
    rng   = np.random.default_rng(rng_seed)
    n     = len(values)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        sample   = values[rng.integers(0, n, n)]
        boots[i] = sample.mean()
    return (float(values.mean()),
            float(np.quantile(boots, alpha / 2)),
            float(np.quantile(boots, 1 - alpha / 2)))


# ── Pairwise Mann-Whitney U on catch rate ─────────────────────────────────────

def pairwise_mwu_catch(collected) -> list:
    """Pairwise Mann-Whitney U on per-replicate predator catch rate, with
    BH correction across the (k choose 2) tests. Per-replicate values come
    from the behaviour matrix (column 0)."""
    if mannwhitneyu is None:
        return []
    labels = collected['controllers']
    catch  = collected['pred_behav'][:, 0]  # column 0 = catch_rate
    groups = sorted(set(labels.tolist()))
    if len(groups) < 2:
        return []
    rows = []
    raw_p = []
    pairs = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a = catch[labels == groups[i]]
            b = catch[labels == groups[j]]
            if len(a) < 2 or len(b) < 2:
                continue
            stat, p = mannwhitneyu(a, b, alternative='two-sided')
            pairs.append((groups[i], groups[j], float(np.mean(a)), float(np.mean(b)),
                          float(stat), float(p)))
            raw_p.append(float(p))
    adj = bh_correct(raw_p)
    for (g1, g2, m1, m2, stat, p), p_adj in zip(pairs, adj):
        rows.append({
            'a': g1, 'b': g2, 'mean_a': m1, 'mean_b': m2,
            'U': stat, 'p': p, 'p_bh': p_adj,
        })
    return rows


# ── Benjamini-Hochberg FDR correction ─────────────────────────────────────────

def bh_correct(pvals):
    """
    Benjamini-Hochberg adjusted p-values (FDR control).
    Returns list of adjusted p-values in the same order as input.

    Adjusted p for the i-th smallest raw p (1-indexed rank) is:
        q_(i) = min_{j >= i} ( (m / j) * p_(j) )
    i.e. multiply each p by m/i then enforce non-decreasing order via a
    step-up running minimum from largest rank to smallest.

    Prior implementation used multipliers `n / np.arange(n, 0, -1)` =
    `[1, n/(n-1), ..., n]`, which assigned the LARGEST multiplier to
    the LARGEST p instead of the smallest. The smallest p (the one most
    likely to be cited as 'BH-significant') was effectively uncorrected.
    Fixed 2026-05-31.
    """
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order  = np.argsort(p)                          # ascending sort indices
    ranked = p[order]                                # p_(1) … p_(n)
    # Correct multiplier: m/i for rank i = 1..m (smallest p gets m, largest 1)
    multipliers = n / np.arange(1, n + 1, dtype=float)
    raw = ranked * multipliers
    # Step-up: q_(i) = min(q_(i), q_(i+1), ..., q_(m))
    raw[::-1] = np.minimum.accumulate(raw[::-1])
    raw = np.clip(raw, 0.0, 1.0)
    out = np.empty(n)
    out[order] = raw
    return out.tolist()


# ── Random-genome floor ───────────────────────────────────────────────────────

def random_floor(prey_champions: list, controller: str,
                 n_trials_per: int = RANDOM_FLOOR_TRIALS,
                 observability: str = 'full',
                 rng_seed: int = 123,
                 prey_replicate_seeds: list | None = None) -> dict:
    """
    Random predator (untrained) vs each prey champion. Establishes an absolute
    floor — a non-zero catch rate here would mean the prey is just bad.

    `prey_replicate_seeds` (list, parallel to `prey_champions`) must contain
    each prey's training replicate_seed (= 1000 + rep) so a v4 ESN prey
    champion gets evaluated against its own reservoir, not the v3 shared
    one. Predator is random so no seed is needed for it.
    """
    rng = np.random.default_rng(rng_seed)
    np.random.seed(SPAWN_SEED)
    full = get_full_genome_size(controller)
    catches = []
    t = 0
    for idx, prey_g in enumerate(prey_champions):
        prey_seed = (prey_replicate_seeds[idx]
                     if prey_replicate_seeds is not None else None)
        for _ in range(n_trials_per):
            pred_g = rng.standard_normal(full).astype(np.float32) * 0.5
            res = run_trial(pred_g, prey_g, n_steps=TRIAL_STEPS,
                            pred_controller=controller,
                            prey_controller=controller,
                            observability=observability,
                            trial_seed=TRIAL_SEED_BASE + t,
                            prey_replicate_seed=prey_seed)
            catches.append(1 if res['caught'] else 0)
            t += 1
    return {
        'controller':       controller,
        'catch_rate':       float(np.mean(catches)) if catches else float('nan'),
        'n_trials':         len(catches),
    }


# ── Cross-architecture round-robin tournament ─────────────────────────────────

def cross_tournament(raw: dict, observability: str = 'full',
                     n_trials: int = TOURNAMENT_TRIALS) -> dict:
    """
    Every predator champion (controller A) plays every prey champion (controller B).
    Returns:
        cells:  { (pred_ctrl, prey_ctrl): mean_catch_rate }
        gap:    { ctrl: home_advantage }  — catch rate when fighting own-arch
                                            opponents minus avg vs other archs
    """
    by_ctrl: dict = {}
    for (ctrl, rep), (pg, yg) in raw.items():
        by_ctrl.setdefault(ctrl, []).append((rep, pg, yg))
    ctrls = sorted(by_ctrl)

    np.random.seed(SPAWN_SEED)
    cells = {}
    for pc in ctrls:
        for yc in ctrls:
            scores = []
            t = 0
            # Per-agent replicate seeds so each agent's ESN reservoir
            # matches its own training rep, even when pc ≠ yc (the
            # off-diagonal cells that mix replicates).
            for rep_p, pg, _ in by_ctrl[pc]:
                for rep_y, _, yg in by_ctrl[yc]:
                    for _ in range(n_trials):
                        res = run_trial(pg, yg, n_steps=TRIAL_STEPS,
                                        pred_controller=pc,
                                        prey_controller=yc,
                                        observability=observability,
                                        trial_seed=TRIAL_SEED_BASE + t,
                                        pred_replicate_seed=replicate_seed_for(rep_p),
                                        prey_replicate_seed=replicate_seed_for(rep_y))
                        scores.append(1 if res['caught'] else 0)
                        t += 1
            cells[(pc, yc)] = float(np.mean(scores)) if scores else float('nan')

    # "Home advantage": catch rate vs own-arch prey minus mean catch vs others
    gap = {}
    for pc in ctrls:
        home   = cells.get((pc, pc), float('nan'))
        others = [v for (a, b), v in cells.items() if a == pc and b != pc]
        gap[pc] = float(home - np.mean(others)) if others else float('nan')

    return {'cells': cells, 'gap': gap, 'controllers': ctrls}


# ── Morphology-vs-controller swap ─────────────────────────────────────────────

def swap_analysis(raw: dict, observability: str = 'full',
                  n_trials: int = SWAP_TRIALS,
                  rng_seed: int = 321) -> list:
    """
    Per (controller, replicate), evaluate three variants of the predator
    against the co-evolved prey:
        intact            : champion body + champion controller
        random_body       : random body + champion controller
        random_controller : champion body + random network genes

    Reveals which component (body or brain) is doing the work.
    """
    rng = np.random.default_rng(rng_seed)
    rows = []
    for (ctrl, rep), (pred_g, prey_g) in raw.items():
        full   = get_full_genome_size(ctrl)
        rseed  = replicate_seed_for(rep)

        def trial_pack(genome, _rseed=rseed):
            np.random.seed(SPAWN_SEED)
            ok = 0
            for i in range(n_trials):
                res = run_trial(genome, prey_g, n_steps=TRIAL_STEPS,
                                pred_controller=ctrl,
                                prey_controller=ctrl,
                                observability=observability,
                                trial_seed=TRIAL_SEED_BASE + i,
                                replicate_seed=_rseed)
                ok += 1 if res['caught'] else 0
            return ok / n_trials

        intact_catch     = trial_pack(pred_g)

        # Random body, keep controller weights
        rb              = pred_g.copy()
        rb[:N_BODY_GENES] = rng.standard_normal(N_BODY_GENES).astype(np.float32)
        random_body_catch = trial_pack(rb)

        # Random controller, keep body
        rc              = pred_g.copy()
        rc[N_BODY_GENES:] = rng.standard_normal(full - N_BODY_GENES).astype(np.float32) * 0.5
        random_ctrl_catch = trial_pack(rc)

        rows.append({
            'controller':         ctrl,
            'replicate':          rep,
            'intact':             intact_catch,
            'random_body':        random_body_catch,
            'random_controller':  random_ctrl_catch,
            'body_drop':          intact_catch - random_body_catch,
            'controller_drop':    intact_catch - random_ctrl_catch,
        })
    return rows


# ── Orchestration ─────────────────────────────────────────────────────────────

def collect(runs: dict, observability: str = 'full'):
    """Walk runs, extract trait + behavioural + lesion data."""
    controllers, replicates = [], []
    pred_traits, prey_traits = [], []
    pred_behav,  prey_behav  = [], []
    lesion_rows = []
    raw = {}

    print(f"Collecting champions from {sum(len(v) for v in runs.values())} runs...")

    for ctrl, by_rep in runs.items():
        for rep, (p_path, y_path) in sorted(by_rep.items()):
            pred_g = np.load(p_path)
            prey_g = np.load(y_path)
            raw[(ctrl, rep)] = (pred_g, prey_g)

            controllers.append(ctrl)
            replicates.append(rep)
            pred_traits.append(trait_vector(pred_g))
            prey_traits.append(trait_vector(prey_g))

            print(f"  {ctrl} rep{rep}: behavioural features...")
            bp = behavioural_features(pred_g, prey_g, ctrl, observability=observability,
                                      replicate_seed=replicate_seed_for(rep))
            # v4: PERMANOVA matrix uses mean_catch_step_caught (catch time among
            # actual catches) instead of mean_catch_step (which sets failures to
            # TRIAL_STEPS, partially aliasing catch_rate and inflating the
            # omnibus statistic — §15.5 #2). When no catches happen the value is
            # NaN; we substitute TRIAL_STEPS as a neutral imputation so a row
            # with zero catches still has a finite feature vector.
            cs_caught = bp['mean_catch_step_caught']
            if not np.isfinite(cs_caught):
                cs_caught = float(TRIAL_STEPS)
            pred_behav.append([bp['catch_rate'], cs_caught, bp['mean_separation']])
            prey_behav.append([1.0 - bp['catch_rate'], cs_caught, bp['mean_separation']])

            if ctrl in ('hebbian', 'mod_hebbian', 'esn'):
                print(f"  {ctrl} rep{rep}: lesion analysis...")
                rseed  = replicate_seed_for(rep)
                intact = lesion_eval(pred_g, prey_g, ctrl, 'intact',
                                     observability=observability, replicate_seed=rseed)
                ablate = lesion_eval(pred_g, prey_g, ctrl, 'lesion',
                                     observability=observability, replicate_seed=rseed)
                row = {
                    'controller':       ctrl,
                    'replicate':        rep,
                    'intact_catch':     intact['catch_rate'],
                    'lesioned_catch':   ablate['catch_rate'],
                    'delta':            intact['catch_rate'] - ablate['catch_rate'],
                }
                # mod_hebbian gets an extra column: modulation-only lesion.
                # Tests whether modulation is doing work independent of
                # the underlying Hebbian rule.
                if ctrl == 'mod_hebbian':
                    mod_lesion = lesion_eval(pred_g, prey_g, ctrl, 'lesion_modulation',
                                             observability=observability, replicate_seed=rseed)
                    row['mod_lesioned_catch'] = mod_lesion['catch_rate']
                    row['mod_delta']          = intact['catch_rate'] - mod_lesion['catch_rate']
                lesion_rows.append(row)

    return {
        'controllers':  np.array(controllers),
        'replicates':   np.array(replicates),
        'pred_traits':  np.array(pred_traits),
        'prey_traits':  np.array(prey_traits),
        'pred_behav':   np.array(pred_behav),
        'prey_behav':   np.array(prey_behav),
        'lesion':       lesion_rows,
        'raw':          raw,
    }


# ── Plots ─────────────────────────────────────────────────────────────────────

PALETTE = {'hebbian': '#e24b4a', 'esn': '#3b82f6', 'mlp': '#888888'}


def load_fitness_curves(observability: str = 'full') -> dict:
    """
    Read fitness_log.npy from every run dir matching the observability mode.
    Returns { controller: list[ (n_gen, 2) ndarray ] }.
    """
    curves: dict = {c: [] for c in CONTROLLER_REGISTRY}
    for path in sorted(glob.glob(os.path.join(RESULTS_ROOT, "*_rep*"))):
        m = _RUN_DIR_RE.match(os.path.basename(path))
        if not m: continue
        ctrl = m.group('ctrl'); obs = m.group('obs') or 'full'
        if ctrl not in CONTROLLER_REGISTRY or obs != observability: continue
        fl_path = os.path.join(path, "fitness_log.npy")
        if os.path.exists(fl_path):
            curves[ctrl].append(np.load(fl_path))
    return curves


def _cov_ellipse_xy(points: np.ndarray, n_std: float = 2.0):
    """Return (center, width, height, angle_deg) for a covariance ellipse."""
    if len(points) < 2:
        return None
    mu  = points.mean(axis=0)
    cov = np.cov(points.T)
    if not np.all(np.isfinite(cov)):
        return None
    vals, vecs = np.linalg.eigh(cov)
    order      = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    w, h  = 2.0 * n_std * np.sqrt(np.maximum(vals, 0.0))
    return mu, float(w), float(h), angle


def plot_trait_pca(X, labels, role, out_path):
    from matplotlib.patches import Ellipse
    proj, ev = pca_2d(X)
    fig, ax = plt.subplots(figsize=(6, 5))
    for ctrl in np.unique(labels):
        m  = labels == ctrl
        c  = PALETTE.get(ctrl, '#888')
        ax.scatter(proj[m, 0], proj[m, 1], c=c,
                   label=ctrl, s=80, edgecolor='black', linewidth=0.6, zorder=3)
        # 95% covariance ellipse (n_std≈2) — makes group overlap visible
        ell = _cov_ellipse_xy(proj[m], n_std=2.0)
        if ell is not None:
            mu, w, h, ang = ell
            ax.add_patch(Ellipse(mu, w, h, angle=ang,
                                 facecolor=c, alpha=0.12,
                                 edgecolor=c, linewidth=1.2, linestyle='--',
                                 zorder=1))
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)")
    ax.set_title(f"Champion morphology PCA — {role}\n(dashed = 95% covariance ellipse per group)")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


def plot_tournament(cells, controllers, out_path):
    """Heatmap of pred-arch (rows) × prey-arch (cols) catch rates."""
    n = len(controllers)
    M = np.array([[cells.get((pc, yc), float('nan')) for yc in controllers]
                  for pc in controllers])
    fig, ax = plt.subplots(figsize=(1.4*n + 2, 1.4*n + 1.5))
    im = ax.imshow(M, vmin=0, vmax=1, cmap='RdYlGn_r')
    ax.set_xticks(range(n)); ax.set_xticklabels(controllers)
    ax.set_yticks(range(n)); ax.set_yticklabels(controllers)
    ax.set_xlabel("Prey architecture"); ax.set_ylabel("Predator architecture")
    ax.set_title("Cross-architecture tournament\n(cell = catch rate)")
    for i in range(n):
        for j in range(n):
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}", ha='center', va='center',
                    color='white' if v > 0.5 else 'black', fontsize=10)
    plt.colorbar(im, ax=ax, label='catch rate')
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


def plot_swap(swap_rows, out_path):
    """Group bar chart: intact / random-body / random-controller per arch."""
    if not swap_rows: return
    by_ctrl: dict = {}
    for r in swap_rows:
        by_ctrl.setdefault(r['controller'], []).append(r)
    ctrls = sorted(by_ctrl)
    n = len(ctrls); w = 0.25
    x = np.arange(n)
    intact = [np.mean([r['intact']            for r in by_ctrl[c]]) for c in ctrls]
    rbody  = [np.mean([r['random_body']       for r in by_ctrl[c]]) for c in ctrls]
    rctrl  = [np.mean([r['random_controller'] for r in by_ctrl[c]]) for c in ctrls]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w, intact, w, label='intact',
           color=[PALETTE.get(c, '#888') for c in ctrls])
    ax.bar(x,     rbody,  w, label='random body',
           color=[PALETTE.get(c, '#888') for c in ctrls], alpha=0.6, hatch='//')
    ax.bar(x + w, rctrl,  w, label='random controller',
           color=[PALETTE.get(c, '#888') for c in ctrls], alpha=0.4, hatch='xx')
    ax.set_xticks(x); ax.set_xticklabels(ctrls)
    ax.set_ylabel("catch rate"); ax.set_ylim(0, 1.05)
    ax.set_title("Morphology vs controller: which is doing the work?")
    ax.legend(); ax.grid(alpha=0.25, axis='y')
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


def plot_story_figure(collected, lesion_rows, fitness_curves, observability,
                      out_path):
    """
    One canonical 3-panel figure:
      left  : PCA of predator champion morphology
      top-r : predator fitness curves (mean ± std across replicates)
      bot-r : lesion analysis bars
    """
    fig = plt.figure(figsize=(12, 6.5), constrained_layout=True)
    gs  = fig.add_gridspec(2, 3, width_ratios=[1.4, 1, 1])

    # ── Left: predator morphology PCA ────────────────────────────────────
    ax0 = fig.add_subplot(gs[:, 0])
    proj, ev = pca_2d(collected['pred_traits'])
    labels = collected['controllers']
    for ctrl in np.unique(labels):
        m = labels == ctrl
        ax0.scatter(proj[m, 0], proj[m, 1], c=PALETTE.get(ctrl, '#888'),
                    label=ctrl, s=90, edgecolor='black', linewidth=0.6)
    ax0.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)")
    ax0.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)")
    ax0.set_title("Predator morphology")
    ax0.legend(loc='best', fontsize=9); ax0.grid(alpha=0.25)

    # ── Top right: fitness curves ────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1:])
    for ctrl, runs in fitness_curves.items():
        if not runs: continue
        min_len = min(len(r) for r in runs)
        stack   = np.stack([r[:min_len, 0] for r in runs])  # predator mean
        mean    = stack.mean(axis=0)
        std     = stack.std(axis=0)
        gens    = np.arange(min_len)
        c = PALETTE.get(ctrl, '#888')
        ax1.plot(gens, mean, color=c, lw=1.8, label=f"{ctrl} (n={len(runs)})")
        ax1.fill_between(gens, mean - std, mean + std, color=c, alpha=0.15)
    ax1.set_xlabel("Generation"); ax1.set_ylabel("Mean predator fitness")
    ax1.set_title("Fitness curves (mean ± std across replicates)")
    ax1.legend(fontsize=9, loc='best'); ax1.grid(alpha=0.25)

    # ── Bottom right: lesion bars ────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 1:])
    if lesion_rows:
        by_ctrl: dict = {}
        for r in lesion_rows:
            by_ctrl.setdefault(r['controller'], []).append(r)
        ctrls = sorted(by_ctrl)
        x = np.arange(len(ctrls)); w = 0.35
        intact  = [np.mean([r['intact_catch']   for r in by_ctrl[c]]) for c in ctrls]
        ablated = [np.mean([r['lesioned_catch'] for r in by_ctrl[c]]) for c in ctrls]
        ax2.bar(x - w/2, intact,  w, label='intact',
                color=[PALETTE.get(c, '#888') for c in ctrls])
        ax2.bar(x + w/2, ablated, w, label='lesioned',
                color=[PALETTE.get(c, '#888') for c in ctrls], alpha=0.5,
                hatch='//')
        ax2.set_xticks(x); ax2.set_xticklabels(ctrls)
        ax2.set_ylabel("catch rate"); ax2.set_ylim(0, 1.05)
        ax2.set_title("Lesion: does the memory mechanism matter?")
        ax2.legend(fontsize=9); ax2.grid(alpha=0.25, axis='y')
    else:
        ax2.text(0.5, 0.5, "(no lesion data — MLP has no memory to lesion)",
                 ha='center', va='center', transform=ax2.transAxes,
                 color='#888')
        ax2.set_axis_off()

    fig.suptitle(f"Architecture comparison  ·  observability={observability}",
                 fontsize=13, fontweight='bold')
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


def plot_lesion(lesion_rows, out_path, floor_rows=None):
    """
    Three bars per controller: intact / lesioned / random-floor.
    Showing the floor makes the 'collapses to floor' story visible at a glance.
    floor_rows is the same structure returned by random_floor() — a list of
    dicts with 'controller' + 'catch_rate'.
    """
    if not lesion_rows: return
    by_ctrl: dict = {}
    for r in lesion_rows:
        by_ctrl.setdefault(r['controller'], []).append(r)

    floor_by_ctrl = {row['controller']: row['catch_rate']
                     for row in (floor_rows or [])}

    ctrls = list(by_ctrl)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(ctrls))
    has_floor = any(c in floor_by_ctrl for c in ctrls)
    w = 0.27 if has_floor else 0.35

    intact_means  = [np.mean([r['intact_catch']   for r in by_ctrl[c]]) for c in ctrls]
    ablated_means = [np.mean([r['lesioned_catch'] for r in by_ctrl[c]]) for c in ctrls]
    # v4 §16.4: mod_hebbian gets an extra "lesion_modulation" point. For other
    # controllers it's NaN, which matplotlib skips.
    mod_means     = [np.mean([r['mod_lesioned_catch'] for r in by_ctrl[c]
                              if 'mod_lesioned_catch' in r])
                     if any('mod_lesioned_catch' in r for r in by_ctrl[c])
                     else float('nan')
                     for c in ctrls]
    has_mod = any(np.isfinite(m) for m in mod_means)
    colours       = [PALETTE.get(c, '#888') for c in ctrls]

    if has_floor:
        ax.bar(x - w, intact_means,  width=w, label='intact',
               color=colours)
        ax.bar(x,     ablated_means, width=w, label='lesioned',
               color=colours, alpha=0.55, hatch='//')
        floor_means = [floor_by_ctrl.get(c, float('nan')) for c in ctrls]
        ax.bar(x + w, floor_means,   width=w, label='random-pred floor',
               color='#444', alpha=0.85, hatch='xx')
    else:
        ax.bar(x - w/2, intact_means,  width=w, label='intact', color=colours)
        ax.bar(x + w/2, ablated_means, width=w, label='lesioned',
               color=colours, alpha=0.5, hatch='//')
    if has_mod:
        # Diamond marker on the mod_hebbian column for the modulation-only lesion
        for xi, m in zip(x, mod_means):
            if np.isfinite(m):
                ax.scatter([xi], [m], marker='D', s=80, color='#000', zorder=5,
                           label='mod-only lesion (mod_hebbian)')

    ax.set_xticks(x); ax.set_xticklabels(ctrls)
    ax.set_ylabel("catch rate"); ax.set_ylim(0, 1.05)
    title = "Lesion analysis: lesioned ≈ random floor ⇒ memory was load-bearing"
    ax.set_title(title)
    ax.legend(loc='upper right'); ax.grid(alpha=0.25, axis='y')
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


# ── Opponent-identity test ────────────────────────────────────────────────────
# Mid-trial, swap the prey's evasion controller for a different replicate's
# (body held fixed). If memory were used for opponent-modelling, the predator
# would be disrupted by the swap. If memory is opponent-agnostic
# occlusion-bridging, ~0 disruption is expected.

OPP_IDENTITY_TRIALS = 15
OPP_IDENTITY_SWAP_FRAC = 0.5    # swap at the halfway step


def _make_agent_with_body_of(genome_body_src: np.ndarray,
                             network_genes_src: np.ndarray,
                             role: str, controller: str, observability: str):
    """Construct an Agent from a (body_genes, network_genes) split."""
    from simulation import Agent
    full = np.concatenate([genome_body_src[:N_BODY_GENES],
                           network_genes_src]).astype(np.float32)
    return Agent(full, role, controller, observability=observability)


def opponent_identity_test(raw: dict, observability: str = 'full',
                           n_trials: int = OPP_IDENTITY_TRIALS,
                           swap_frac: float = OPP_IDENTITY_SWAP_FRAC) -> list:
    """
    For each (controller, replicate), play the predator against:
      'no_swap'  → its own co-evolved prey, full episode (baseline).
      'swapped'  → prey body kept; prey *network* swapped at swap_frac for
                   a different replicate's prey network.
    Δ = no_swap_catch - swapped_catch. Δ≈0 ⇒ predator wasn't modelling
    this specific opponent's policy — memory is opponent-agnostic.
    """
    from simulation import Agent
    by_ctrl: dict = {}
    for (ctrl, rep), genomes in raw.items():
        by_ctrl.setdefault(ctrl, []).append((rep, genomes))

    rows = []
    for ctrl, items in by_ctrl.items():
        if len(items) < 2:
            continue
        items_sorted = sorted(items)
        swap_step = int(TRIAL_STEPS * swap_frac)

        for i, (rep_i, (pred_g_i, prey_g_i)) in enumerate(items_sorted):
            # Pair this replicate's predator with its own prey ('no_swap')
            # and again with each other replicate's prey network ('swapped').
            rseed_i = replicate_seed_for(rep_i)
            np.random.seed(SPAWN_SEED)
            no_swap_catches = []
            for ti in range(n_trials):
                trial_seed = TRIAL_SEED_BASE + ti
                obstacles  = get_obstacles(trial_seed)
                perm       = _flip_perm_for_trial(trial_seed)
                pred = Agent(pred_g_i, 'predator', ctrl, observability=observability,
                             obstacles=obstacles, replicate_seed=rseed_i)
                prey = Agent(prey_g_i, 'prey',     ctrl, observability=observability,
                             obstacles=obstacles, replicate_seed=rseed_i)
                caught = False
                for step in range(TRIAL_STEPS):
                    alpha = _flip_alpha(step)
                    ps = _apply_flip(pred.get_sensors(prey), alpha, perm)
                    ys = _apply_flip(prey.get_sensors(pred), alpha, perm)
                    pred.step(ps); prey.step(ys)
                    if np.hypot(pred.x - prey.x,
                                pred.y - prey.y) < pred.effective_catch_dist:
                        caught = True; break
                no_swap_catches.append(1 if caught else 0)

            # Swap trials: at swap_step, replace prey's controller network
            # in-place with the network from a different replicate's prey.
            # Body (position, heading, speed, stamina) is preserved.
            swap_catches = []
            for j, (rep_j, (_, prey_g_j)) in enumerate(items_sorted):
                if j == i: continue
                from simulation import (
                    get_controller_cls, get_hidden_size,
                    get_network_genome_size, N_INPUTS, N_OUTPUTS,
                )
                cls   = get_controller_cls(ctrl)
                n_hid = get_hidden_size(ctrl)
                # Slice exactly the *used* network bytes (skip padding).
                used_net = get_network_genome_size(ctrl)
                net_genes_j = np.asarray(
                    prey_g_j[N_BODY_GENES:N_BODY_GENES + used_net],
                    dtype=np.float32,
                )

                rseed_j = replicate_seed_for(rep_j)
                np.random.seed(SPAWN_SEED)
                for ti in range(n_trials):
                    trial_seed = TRIAL_SEED_BASE + ti
                    obstacles  = get_obstacles(trial_seed)
                    perm       = _flip_perm_for_trial(trial_seed)
                    pred = Agent(pred_g_i, 'predator', ctrl, observability=observability,
                                 obstacles=obstacles, replicate_seed=rseed_i)
                    prey = Agent(prey_g_i, 'prey',     ctrl, observability=observability,
                                 obstacles=obstacles, replicate_seed=rseed_i)
                    caught = False
                    for step in range(TRIAL_STEPS):
                        if step == swap_step:
                            # In-place network swap (body retained). The
                            # swap-in network came from rep_j, so it needs
                            # rep_j's reservoir seed too — without this,
                            # the swapped-in ESN would land on the v3
                            # shared reservoir while still having rep_j-
                            # tuned readout weights, biasing the Δ.
                            prey.network = cls(net_genes_j, N_INPUTS, n_hid, N_OUTPUTS,
                                               replicate_seed=rseed_j)
                            prey.network.reset_state()
                        alpha = _flip_alpha(step)
                        ps = _apply_flip(pred.get_sensors(prey), alpha, perm)
                        ys = _apply_flip(prey.get_sensors(pred), alpha, perm)
                        pred.step(ps); prey.step(ys)
                        if np.hypot(pred.x - prey.x,
                                    pred.y - prey.y) < pred.effective_catch_dist:
                            caught = True; break
                    swap_catches.append(1 if caught else 0)

            rows.append({
                'controller':   ctrl,
                'replicate':    rep_i,
                'no_swap':      float(np.mean(no_swap_catches)),
                'swapped':      float(np.mean(swap_catches)) if swap_catches else float('nan'),
                'delta':        float(np.mean(no_swap_catches)
                                      - (np.mean(swap_catches) if swap_catches else 0.0)),
            })
            print(f"    opp-id {ctrl} rep{rep_i}: "
                  f"no_swap={rows[-1]['no_swap']:.2f}  "
                  f"swapped={rows[-1]['swapped']:.2f}  "
                  f"Δ={rows[-1]['delta']:+.3f}")
    return rows


def plot_opponent_identity(rows, out_path):
    if not rows: return
    by_ctrl: dict = {}
    for r in rows:
        by_ctrl.setdefault(r['controller'], []).append(r)
    ctrls = sorted(by_ctrl)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(ctrls)); w = 0.35
    no_swap = [np.mean([r['no_swap'] for r in by_ctrl[c]]) for c in ctrls]
    swapped = [np.mean([r['swapped'] for r in by_ctrl[c]]) for c in ctrls]
    err_ns  = [np.std ([r['no_swap'] for r in by_ctrl[c]]) for c in ctrls]
    err_sw  = [np.std ([r['swapped'] for r in by_ctrl[c]]) for c in ctrls]

    cols = [PALETTE.get(c, '#888') for c in ctrls]
    ax.bar(x - w/2, no_swap, w, yerr=err_ns, capsize=4,
           label='no swap (own prey)', color=cols)
    ax.bar(x + w/2, swapped, w, yerr=err_sw, capsize=4,
           label="swapped (other reps' prey, mid-trial)",
           color=cols, alpha=0.5, hatch='//')
    ax.set_xticks(x); ax.set_xticklabels(ctrls)
    ax.set_ylabel("catch rate"); ax.set_ylim(0, 1.05)
    ax.set_title("Opponent-identity test — Δ≈0 ⇒ memory is opponent-agnostic\n"
                 "(occlusion-bridging, not opponent-modelling)")
    ax.legend(fontsize=9); ax.grid(alpha=0.25, axis='y')
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


# ── Kinematic features (prey evasion style) ───────────────────────────────────
# CLAUDE.md flagged that the *substrate* difference shows up in kinematics, not
# in trait morphology. These per-replicate features make that claim plottable.

KINEMATICS_TRIALS = 12


def _kinematic_trial(pred_g, prey_g, controller, observability='full',
                     trial_seed=None, replicate_seed=None):
    """Run one trial, record prey speed / angle / position per step."""
    from simulation import Agent
    obstacles = get_obstacles(trial_seed)
    perm      = _flip_perm_for_trial(trial_seed)
    pred = Agent(pred_g, 'predator', controller, observability=observability,
                 obstacles=obstacles, replicate_seed=replicate_seed)
    prey = Agent(prey_g, 'prey',     controller, observability=observability,
                 obstacles=obstacles, replicate_seed=replicate_seed)

    xs, ys, angs, speeds, exertions = [], [], [], [], []
    for step in range(TRIAL_STEPS):
        alpha = _flip_alpha(step)
        ps = _apply_flip(pred.get_sensors(prey), alpha, perm)
        ys_in = _apply_flip(prey.get_sensors(pred), alpha, perm)
        pred.step(ps); prey.step(ys_in)
        xs.append(prey.x); ys.append(prey.y); angs.append(prey.angle)
        speeds.append(prey.speed)
        exertions.append(abs(prey.speed) / max(prey.max_speed, 1e-6))
        if np.hypot(pred.x - prey.x, pred.y - prey.y) < pred.effective_catch_dist:
            break

    xs   = np.asarray(xs);   ys = np.asarray(ys)
    angs = np.asarray(angs)
    # Wrap angle differences to [-pi, pi]
    da = np.diff(angs)
    da = np.arctan2(np.sin(da), np.cos(da))

    if len(da) < 2:
        return None

    # Path length and net displacement → straightness ∈ [0, 1].
    seg_lens = np.hypot(np.diff(xs), np.diff(ys))
    path_len = float(seg_lens.sum())
    net_disp = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
    straightness = net_disp / (path_len + 1e-6)

    # Turn autocorrelation: high (≈1) = smooth predictable arcs; low/negative
    # = protean reversals. Pearson r between consecutive Δangle samples.
    if len(da) >= 2 and np.std(da[:-1]) > 1e-6 and np.std(da[1:]) > 1e-6:
        turn_ac = float(np.corrcoef(da[:-1], da[1:])[0, 1])
    else:
        turn_ac = 0.0

    return {
        'exertion':         float(np.mean(exertions)),
        'turn_rate':        float(np.mean(np.abs(da))),
        'turn_autocorr':    turn_ac,
        'path_straightness': straightness,
    }


def kinematic_features_per_replicate(raw: dict, observability: str = 'full',
                                     n_trials: int = KINEMATICS_TRIALS) -> list:
    """Returns one row per (controller, replicate) with mean features."""
    rows = []
    for (ctrl, rep), (pred_g, prey_g) in raw.items():
        np.random.seed(SPAWN_SEED)
        rseed = replicate_seed_for(rep)
        feats = []
        for i in range(n_trials):
            f = _kinematic_trial(pred_g, prey_g, ctrl,
                                 observability=observability,
                                 trial_seed=TRIAL_SEED_BASE + i,
                                 replicate_seed=rseed)
            if f is not None:
                feats.append(f)
        if not feats:
            continue
        agg = {k: float(np.mean([f[k] for f in feats])) for k in feats[0]}
        agg.update({'controller': ctrl, 'replicate': int(rep)})
        rows.append(agg)
        print(f"    kin {ctrl} rep{rep}: "
              f"ex={agg['exertion']:.2f}  turn={agg['turn_rate']:.3f}  "
              f"ac={agg['turn_autocorr']:+.2f}  str={agg['path_straightness']:.2f}")
    return rows


def plot_kinematics(rows, out_path):
    """4-panel bar chart of prey kinematic features per controller."""
    if not rows: return
    by_ctrl: dict = {}
    for r in rows:
        by_ctrl.setdefault(r['controller'], []).append(r)
    ctrls = sorted(by_ctrl)

    panels = [
        ('exertion',          'Prey exertion\n(mean |speed| / max)',           True),
        ('turn_rate',         'Realized turn rate\n(mean |Δangle| per step)',  True),
        ('turn_autocorr',     'Turn autocorrelation\n(↑ smooth · ↓ erratic)',  False),
        ('path_straightness', 'Path straightness\n(net displacement / length)', True),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, (key, title, _) in zip(axes, panels):
        means = [np.mean([r[key] for r in by_ctrl[c]]) for c in ctrls]
        stds  = [np.std ([r[key] for r in by_ctrl[c]]) for c in ctrls]
        ax.bar(np.arange(len(ctrls)), means, yerr=stds, capsize=4,
               color=[PALETTE.get(c, '#888') for c in ctrls],
               edgecolor='black', linewidth=0.5)
        ax.set_xticks(np.arange(len(ctrls)))
        ax.set_xticklabels(ctrls)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25, axis='y')
    fig.suptitle("Prey evasion kinematics by controller (per-replicate mean ± std)",
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


# ── Mean ± std fitness curves across replicates ──────────────────────────────

def plot_fitness_bands(curves: dict, out_path: str, role: str = 'predator'):
    """One plot, all controllers, mean curve + std band per controller."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    col_idx = 0 if role == 'predator' else 1
    for ctrl, runs in curves.items():
        if not runs: continue
        min_len = min(len(r) for r in runs)
        stack   = np.stack([r[:min_len, col_idx] for r in runs])
        mean    = stack.mean(axis=0)
        std     = stack.std(axis=0)
        gens    = np.arange(min_len)
        c       = PALETTE.get(ctrl, '#888')
        ax.plot(gens, mean, color=c, lw=2.0,
                label=f"{ctrl}  (n={len(runs)})")
        ax.fill_between(gens, mean - std, mean + std, color=c, alpha=0.18)
    ax.set_xlabel("Generation")
    ax.set_ylabel(f"Mean {role} fitness")
    ax.set_title(f"{role.capitalize()} fitness across replicates "
                 f"(line = mean · band = ±1 std)\n"
                 f"Wider band ⇒ more inter-replicate variance.")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"  saved {out_path}")


# ── Reporting ─────────────────────────────────────────────────────────────────

def write_summary(out_path, collected, perm_results, tournament=None,
                  swap_rows=None, random_floor_rows=None,
                  opp_id_rows=None, kin_rows=None, mwu_rows=None,
                  mod_scale_rows=None,
                  observability='full'):
    L = []
    L.append("="*68)
    L.append(f" Architecture comparison — analysis summary  (observability={observability})")
    L.append("="*68)
    L.append("")
    L.append(f"Total runs: {len(collected['controllers'])}")
    for ctrl in np.unique(collected['controllers']):
        n = int((collected['controllers'] == ctrl).sum())
        L.append(f"  {ctrl:8s}  {n} replicates")
    L.append("")

    # Random-genome floor: shows the catch rate when the predator is untrained.
    if random_floor_rows:
        L.append("-"*68)
        L.append(" Random-predator floor (absolute baseline)")
        L.append("-"*68)
        for row in random_floor_rows:
            L.append(f"  {row['controller']:8s}  catch rate vs evolved prey = "
                     f"{row['catch_rate']:.3f}   (n={row['n_trials']})")
        L.append("  Any architecture-evolved catch rate must beat this floor")
        L.append("  to claim the controller is doing useful work.")
        L.append("")

    # ── Bootstrap CIs on per-replicate behavioural features ───────────────
    L.append("-"*68)
    L.append(" Behavioural features — bootstrap 95% CI over replicates")
    L.append("-"*68)
    feature_names = ['catch_rate', 'time_to_catch', 'mean_separation']
    for ctrl in np.unique(collected['controllers']):
        mask = collected['controllers'] == ctrl
        L.append(f"  {ctrl}:")
        for i, name in enumerate(feature_names):
            vals = collected['pred_behav'][mask, i]
            m, lo, hi = bootstrap_ci(vals)
            L.append(f"    {name:16s}  {m:.3f}  [{lo:.3f}, {hi:.3f}]")
    L.append("")

    # PERMANOVA block — collect p-values for BH correction
    perm_items = [(name, res) for name, res in perm_results.items()
                  if res and not np.isnan(res['pseudo_F'])]
    pvals_raw = [r['p_value'] for _, r in perm_items]
    pvals_bh  = bh_correct(pvals_raw) if pvals_raw else []

    for (name, res), p_bh in zip(perm_items, pvals_bh):
        L.append("-"*68)
        L.append(f" PERMANOVA — {name}")
        L.append("-"*68)
        L.append(f"  pseudo-F        : {res['pseudo_F']:.3f}")
        L.append(f"  p-value (perm)  : {res['p_value']:.4f}")
        L.append(f"  p-value (BH-adj): {p_bh:.4f}   (FDR-corrected across {len(perm_items)} tests)")
        L.append(f"  variance ratio  : {res['variance_ratio']:.3f}   "
                 f"(trace(B)/trace(W) — effect size)")
        L.append(f"  group sizes     : {res['n_per_group']}")
        L.append(f"  features        : z-scored per column (equal weight; "
                 f"raw-scale would let the widest-range feature dominate)")
        L.append("")

    for name, res in perm_results.items():
        if not res or np.isnan(res['pseudo_F']):
            L.append("-"*68)
            L.append(f" PERMANOVA — {name}")
            L.append("-"*68)
            L.append("  (skipped: need ≥ 2 groups with ≥ 2 replicates each)")
            L.append("")

    if collected['lesion']:
        L.append("-"*68)
        L.append(" Lesion analysis (predator)")
        L.append("-"*68)
        by_ctrl: dict = {}
        for r in collected['lesion']:
            by_ctrl.setdefault(r['controller'], []).append(r)
        for ctrl, rows in by_ctrl.items():
            intact   = np.mean([r['intact_catch']   for r in rows])
            ablated  = np.mean([r['lesioned_catch'] for r in rows])
            delta    = np.mean([r['delta']          for r in rows])
            L.append(f"  {ctrl:8s}  intact catch rate = {intact:.3f}   "
                     f"lesioned = {ablated:.3f}   Δ = {delta:+.3f}")
            # v4 §16.4: mod_hebbian decomposition. lesion_modulation pins R=1
            # (modulation gate disabled, plasticity rule still runs). If
            # mod_Δ ≈ 0, the modulation gate isn't doing work; if mod_Δ
            # collapses like 'lesion', the gate is the entire mechanism.
            if ctrl == 'mod_hebbian' and any('mod_lesioned_catch' in r for r in rows):
                mod_ab = np.mean([r['mod_lesioned_catch'] for r in rows
                                  if 'mod_lesioned_catch' in r])
                mod_d  = np.mean([r['mod_delta']          for r in rows
                                  if 'mod_delta' in r])
                L.append(f"  {ctrl:8s}  modulation-only lesion (R=1, plasticity on)"
                         f" = {mod_ab:.3f}   Δmod = {mod_d:+.3f}")
        L.append("")
        L.append("  Δ > 0 means freezing/scrambling the memory HURT performance")
        L.append("  — evolution exploited it. Δ ≈ 0 means it wasn't being used.")
        L.append("  mod_hebbian Δmod: drop when only the modulation gate is")
        L.append("  disabled (plasticity rule still runs). Decomposes 'plasticity'")
        L.append("  vs 'modulation' contributions — see project_companion §16.4.")
        L.append("")

    # v4 §16.4 Reading B test: dump evolved modulation_scale values so we can
    # tell whether evolution silenced the gate entirely or kept it active.
    if mod_scale_rows:
        L.append("-"*68)
        L.append(" mod_hebbian modulation_scale (evolved gate magnitude)")
        L.append("-"*68)
        vals = [r['modulation_scale'] for r in mod_scale_rows]
        L.append(f"  per-replicate: " +
                 ", ".join(f"rep{r['replicate']}={r['modulation_scale']:+.3f}"
                           for r in mod_scale_rows))
        L.append(f"  mean ± std:    {np.mean(vals):+.3f} ± {np.std(vals):.3f}")
        L.append(f"  |scale| mean:  {np.mean(np.abs(vals)):.3f}   "
                 f"(MOD_LIMIT = ±2.0; |scale|<0.2 ⇒ gate effectively silenced)")
        n_silent = int(np.sum(np.abs(vals) < 0.2))
        L.append(f"  silenced gates (|scale|<0.2): {n_silent}/{len(vals)}")
        L.append("  Reading A (gate active, plasticity decorative) ⇒ |scale| > 0.2")
        L.append("  Reading B (gate silenced, mod_hebbian ≈ MLP)  ⇒ |scale| < 0.2")
        L.append("")

    if tournament:
        L.append("-"*68)
        L.append(" Cross-architecture round-robin tournament")
        L.append("-"*68)
        ctrls = tournament['controllers']
        header = " "*10 + "  ".join(f"{c:>10}" for c in ctrls)
        L.append("  pred ↓  prey →")
        L.append("           " + header)
        for pc in ctrls:
            row = "  ".join(f"{tournament['cells'][(pc, yc)]:>10.3f}" for yc in ctrls)
            L.append(f"  {pc:>8s}  {row}")
        L.append("")
        L.append("  Home advantage (vs own-arch minus vs others):")
        for c, g in tournament['gap'].items():
            L.append(f"    {c:8s}  Δ = {g:+.3f}")
        L.append("  Negative Δ means the architecture's predators do BETTER against")
        L.append("  other architectures than their own — evolved opponents are")
        L.append("  tougher than the cross-arch match-up.")
        L.append("")

    if swap_rows:
        L.append("-"*68)
        L.append(" Morphology vs controller swap")
        L.append("-"*68)
        by_ctrl = {}
        for r in swap_rows:
            by_ctrl.setdefault(r['controller'], []).append(r)
        for ctrl, rows in by_ctrl.items():
            intact   = np.mean([r['intact']            for r in rows])
            rb       = np.mean([r['random_body']       for r in rows])
            rc       = np.mean([r['random_controller'] for r in rows])
            db       = np.mean([r['body_drop']         for r in rows])
            dc       = np.mean([r['controller_drop']   for r in rows])
            # "Drop" is positive when the champion beats the randomised variant.
            # When neither drop is positive, the random variant matched or beat
            # the champion, so "matters more" is meaningless — flag it instead of
            # picking the less-negative drop.
            if max(db, dc) <= 0:
                verdict = "inconclusive — random variants ≥ champion"
            elif db > dc:
                verdict = "body matters more"
            elif dc > db:
                verdict = "controller matters more"
            else:
                verdict = "tie"
            L.append(f"  {ctrl:8s}  intact={intact:.3f}  random-body={rb:.3f}  "
                     f"random-ctrl={rc:.3f}  Δbody={db:+.3f}  Δctrl={dc:+.3f}  ({verdict})")
        L.append("")
        L.append("  Larger drop ⇒ that component is doing more work. Tests the")
        L.append("  embodied-cognition claim that body and brain are jointly cognitive.")
        L.append("")

    if mwu_rows:
        L.append("-"*68)
        L.append(" Pairwise Mann-Whitney U on per-replicate catch rate (BH-corrected)")
        L.append("-"*68)
        for r in mwu_rows:
            sig = " ✓" if r['p_bh'] < 0.05 else ""
            L.append(f"  {r['a']:>8s} vs {r['b']:<8s}  means {r['mean_a']:.3f} / {r['mean_b']:.3f}  "
                     f"U={r['U']:.1f}  p={r['p']:.4f}  BH={r['p_bh']:.4f}{sig}")
        L.append("")

    if opp_id_rows:
        L.append("-"*68)
        L.append(" Opponent-identity test (mid-trial prey-network swap)")
        L.append("-"*68)
        by_ctrl = {}
        for r in opp_id_rows:
            by_ctrl.setdefault(r['controller'], []).append(r)
        for ctrl, rows in sorted(by_ctrl.items()):
            ns = np.mean([r['no_swap'] for r in rows])
            sw = np.mean([r['swapped'] for r in rows])
            d  = np.mean([r['delta']   for r in rows])
            L.append(f"  {ctrl:8s}  no_swap={ns:.3f}  swapped={sw:.3f}  Δ={d:+.3f}")
        L.append("")
        L.append("  Δ ≈ 0  ⇒  memory is opponent-agnostic (occlusion-bridging,")
        L.append("            not opponent-modelling).")
        L.append("")

    if kin_rows:
        L.append("-"*68)
        L.append(" Kinematic features (prey, per-replicate mean ± std)")
        L.append("-"*68)
        by_ctrl = {}
        for r in kin_rows:
            by_ctrl.setdefault(r['controller'], []).append(r)
        for ctrl, rows in sorted(by_ctrl.items()):
            ex = [r['exertion'] for r in rows]
            tr = [r['turn_rate'] for r in rows]
            ac = [r['turn_autocorr'] for r in rows]
            st = [r['path_straightness'] for r in rows]
            L.append(f"  {ctrl:8s}  exert={np.mean(ex):.3f}±{np.std(ex):.3f}  "
                     f"turn={np.mean(tr):.3f}±{np.std(tr):.3f}  "
                     f"ac={np.mean(ac):+.3f}±{np.std(ac):.3f}  "
                     f"straight={np.mean(st):.3f}±{np.std(st):.3f}")
        L.append("")

        # Pairwise MWU on path_straightness — the v2 substrate-distinct kinematic
        if mannwhitneyu is not None and len(by_ctrl) >= 2:
            L.append("  Pairwise MWU on path_straightness (BH-corrected):")
            ctrls = sorted(by_ctrl)
            raw_p = []; pairs = []
            for i in range(len(ctrls)):
                for j in range(i + 1, len(ctrls)):
                    a = [r['path_straightness'] for r in by_ctrl[ctrls[i]]]
                    b = [r['path_straightness'] for r in by_ctrl[ctrls[j]]]
                    if len(a) < 2 or len(b) < 2: continue
                    _, p = mannwhitneyu(a, b, alternative='two-sided')
                    pairs.append((ctrls[i], ctrls[j], float(p)))
                    raw_p.append(float(p))
            adj = bh_correct(raw_p)
            for (c1, c2, p), p_adj in zip(pairs, adj):
                sig = " ✓" if p_adj < 0.05 else ""
                L.append(f"    {c1:>8s} vs {c2:<8s}  p={p:.4f}  BH={p_adj:.4f}{sig}")
            L.append("")

    out = "\n".join(L) + "\n"
    with open(out_path, "w") as f: f.write(out)
    print("\n" + out)
    print(f"  summary written → {out_path}")


def main(observability: str = 'full', exclude_controllers: tuple = ()):
    # Output dir gets a suffix when a controller is excluded so we don't
    # silently overwrite the full three-way analysis on disk.
    sub = observability
    if exclude_controllers:
        sub = f"{observability}_no_{'_'.join(sorted(exclude_controllers))}"
    out_dir = os.path.join(ANALYSIS_DIR, sub)
    os.makedirs(out_dir, exist_ok=True)

    # Pass root explicitly: discover_runs default-arg was captured at module
    # load and won't pick up a post-import attribute patch.
    runs = discover_runs(root=RESULTS_ROOT, observability=observability)

    # v3 critique #3: optionally exclude a controller from the analysis.
    # The v2 behavioural PERMANOVA was significant largely because Hebbian's
    # disengagement-driven low catch rate dragged its centroid away from
    # ESN/MLP. Running with --exclude-controller hebbian tells you whether
    # ESN-vs-MLP separates on its own.
    if exclude_controllers:
        for c in exclude_controllers:
            if c in runs:
                runs.pop(c)

    n = sum(len(v) for v in runs.values())
    if n == 0:
        print(f"No '{observability}' runs found under {RESULTS_ROOT}/. "
              "Run evolution_gym.py first, e.g.:")
        print(f"  python evolution_gym.py --controller hebbian --observability {observability} --replicate 0")
        return

    collected = collect(runs, observability=observability)
    raw       = collected['raw']

    perm_results = {}
    # Prey behaviour is intentionally omitted: prey_behav is a deterministic
    # reflection of pred_behav (catch_rate -> 1-catch_rate, other two features
    # shared), so its Euclidean distance matrix — and thus its PERMANOVA — is
    # identical to predator behaviour. Including it would double-count one test
    # and inflate the BH/FDR denominator.
    # permanova() z-scores each feature column by default — required because the
    # behaviour matrix mixes [0,1] catch_rate with [~150,600] catch-step, which
    # would otherwise make the omnibus ~0% catch_rate. See permanova docstring.
    for trait_name, X in [
        ('predator morphology (5 traits)',  collected['pred_traits']),
        ('prey morphology (5 traits)',      collected['prey_traits']),
        ('behaviour (3 features)',          collected['pred_behav']),
    ]:
        if len(X) >= 2 and len(np.unique(collected['controllers'])) >= 2:
            perm_results[trait_name] = permanova(X, collected['controllers'])
        else:
            perm_results[trait_name] = None

    # Random-genome baseline floor — one per controller condition
    print("Computing random-genome floor...")
    floor_rows = []
    for ctrl in np.unique(collected['controllers']):
        prey_champs = [raw[(c, r)][1] for (c, r) in raw if c == ctrl]
        prey_seeds  = [replicate_seed_for(r) for (c, r) in raw if c == ctrl]
        floor_rows.append(random_floor(prey_champs, ctrl,
                                       observability=observability,
                                       prey_replicate_seeds=prey_seeds))

    # Cross-architecture round-robin tournament
    print("Running cross-architecture tournament...")
    tournament = (cross_tournament(raw, observability=observability)
                  if len(np.unique(collected['controllers'])) >= 2 else None)

    # Morphology vs controller swap
    print("Running morphology vs controller swap...")
    swap_rows = swap_analysis(raw, observability=observability)

    # Opponent-identity test (v3 — flagship novel test, was dead code)
    print("Running opponent-identity test...")
    opp_id_rows = opponent_identity_test(raw, observability=observability)

    # Kinematic features (v3 — flagship novel test, was dead code)
    print("Running kinematic features...")
    kin_rows = kinematic_features_per_replicate(raw, observability=observability)

    # Pairwise Mann-Whitney U on catch rate (proposal's promised analysis)
    mwu_rows = pairwise_mwu_catch(collected)

    # v4 §16.4 Reading B test: probe evolved modulation_scale per mod_hebbian
    # replicate. Tells us whether evolution silenced the gate (≈0) or kept it
    # actively gating plasticity.
    mod_scale_rows = []
    for (ctrl, rep), (pred_g, _) in sorted(raw.items()):
        if ctrl == 'mod_hebbian':
            mod_scale_rows.append({
                'controller':       ctrl,
                'replicate':        int(rep),
                'modulation_scale': probe_modulation_scale(pred_g),
            })
    if mod_scale_rows:
        with open(os.path.join(out_dir, "modulation_scale.csv"), "w") as f:
            f.write("controller,replicate,modulation_scale\n")
            for r in mod_scale_rows:
                f.write(f"{r['controller']},{r['replicate']},{r['modulation_scale']:.6f}\n")
        print(f"  modulation_scale table → "
              f"{os.path.join(out_dir, 'modulation_scale.csv')}")

    # Save raw behavioural table. NB: v4 PERMANOVA feature matrix uses
    # mean_catch_step_caught (catch time among actual catches only) — the
    # column is named accordingly so downstream consumers don't quietly inherit
    # the v3 conflated definition. See v4_changes.md 1.8 / §15.5 #2.
    csv_path = os.path.join(out_dir, "behaviour.csv")
    with open(csv_path, "w") as f:
        f.write("controller,replicate,role,catch_rate,mean_catch_step_caught,mean_separation\n")
        for i, ctrl in enumerate(collected['controllers']):
            rep = collected['replicates'][i]
            for role, vec in [('predator', collected['pred_behav'][i]),
                              ('prey',     collected['prey_behav'][i])]:
                f.write(f"{ctrl},{rep},{role},{vec[0]:.4f},{vec[1]:.2f},{vec[2]:.2f}\n")
    print(f"  behavioural table → {csv_path}")

    # Plots
    if len(np.unique(collected['controllers'])) >= 2 and len(collected['pred_traits']) >= 3:
        plot_trait_pca(collected['pred_traits'], collected['controllers'],
                       'predator', os.path.join(out_dir, "trait_pca_pred.png"))
        plot_trait_pca(collected['prey_traits'], collected['controllers'],
                       'prey',     os.path.join(out_dir, "trait_pca_prey.png"))
    plot_lesion(collected['lesion'], os.path.join(out_dir, "lesion_results.png"),
                floor_rows=floor_rows)
    if tournament:
        plot_tournament(tournament['cells'], tournament['controllers'],
                        os.path.join(out_dir, "tournament.png"))
    plot_swap(swap_rows, os.path.join(out_dir, "swap.png"))
    if opp_id_rows:
        plot_opponent_identity(opp_id_rows, os.path.join(out_dir, "opponent_identity.png"))
    if kin_rows:
        plot_kinematics(kin_rows, os.path.join(out_dir, "kinematics.png"))

    # Canonical story figure
    fitness_curves = load_fitness_curves(observability=observability)
    plot_story_figure(collected, collected['lesion'], fitness_curves,
                      observability, os.path.join(out_dir, "story_figure.png"))

    # Save kinematics + opp-id raw rows
    if kin_rows:
        with open(os.path.join(out_dir, "kinematics.csv"), "w") as f:
            keys = ['controller', 'replicate', 'exertion', 'turn_rate',
                    'turn_autocorr', 'path_straightness']
            f.write(",".join(keys) + "\n")
            for r in kin_rows:
                f.write(",".join(f"{r[k]}" for k in keys) + "\n")
    if opp_id_rows:
        with open(os.path.join(out_dir, "opponent_identity.csv"), "w") as f:
            keys = ['controller', 'replicate', 'no_swap', 'swapped', 'delta']
            f.write(",".join(keys) + "\n")
            for r in opp_id_rows:
                f.write(",".join(f"{r[k]}" for k in keys) + "\n")

    write_summary(os.path.join(out_dir, "summary.txt"),
                  collected, perm_results,
                  tournament=tournament, swap_rows=swap_rows,
                  random_floor_rows=floor_rows,
                  opp_id_rows=opp_id_rows,
                  kin_rows=kin_rows,
                  mwu_rows=mwu_rows,
                  mod_scale_rows=mod_scale_rows,
                  observability=observability)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--observability", default='full',
                        choices=['full', 'partial'],
                        help="which observability condition to analyse")
    parser.add_argument("--results-root", default=None,
                        help="override results dir (default ./results). "
                             "Set this when analysing a sweep stored elsewhere, "
                             "e.g. ./results_budget25_full")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="trial length for analysis (default: 300 — should "
                             "match training --max-steps to evaluate champions "
                             "under training conditions)")
    parser.add_argument("--exclude-controller", default=[], action='append',
                        choices=list(CONTROLLER_REGISTRY),
                        help="exclude a controller from the analysis (v3 #3). "
                             "Repeatable. Output goes to a suffixed dir so the "
                             "main three-way analysis isn't overwritten.")
    args = parser.parse_args()
    if args.max_steps is not None:
        import sys as _sys
        _sys.modules[__name__].TRIAL_STEPS = args.max_steps
        print(f"[analysis] TRIAL_STEPS overridden to {args.max_steps}")
    if args.results_root is not None:
        # Module-level constants are read by every function — patch them
        # at module scope so the override propagates.
        import sys as _sys
        _mod = _sys.modules[__name__]
        _mod.RESULTS_ROOT = args.results_root
        _mod.ANALYSIS_DIR = os.path.join(args.results_root, "analysis")
    main(observability=args.observability,
         exclude_controllers=tuple(args.exclude_controller))
