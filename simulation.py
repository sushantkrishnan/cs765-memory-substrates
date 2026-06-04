"""
simulation.py

2D predator-prey arena with parameterised morphology and a
pluggable neural controller.

Controllers
-----------
Three controllers share a common interface and can be selected by name:

    'hebbian'  HebbianNetwork        plastic, per-neuron learning rules
    'esn'      EchoStateNetwork      fixed sparse reservoir + evolved readout
    'mlp'      FeedforwardNetwork    fixed-weight 2-layer perceptron (baseline)

Each controller exposes the same interface — __init__(genome, n_in, n_hid, n_out),
forward(x), reset_state(), and a static genome_size() — so the Agent and
evolution loop are controller-agnostic.

Genome layout (flat float32 vector):
    [ body_genes (5) | controller_network_genes (variable) ]

Body genes encode five morphological traits via sigmoid squashing:
    0  speed_mult    [0.4, 2.0]
    1  turn_mult     [0.3, 2.5]
    2  sensor_range  [0.3, 1.8]
    3  body_size     [0.5, 1.8]
    4  catch_radius  [0.5, CATCH_RADIUS_MAX]   (default cap 1.5; env: PP_CATCH_RADIUS_MAX)

Body size penalty: effective_speed = speed * (1/size)^0.6,
                   effective_turn  = turn  * (1/size)^0.4.
"""

import os
import numpy as np

from hebbian_network     import HebbianNetwork
from echo_state_network  import EchoStateNetwork
from feedforward_network import FeedforwardNetwork
from modulated_hebbian   import ModulatedHebbianNetwork


# ── Base physics ──────────────────────────────────────────────────────────────
ARENA        = 400.0
CATCH_DIST   = 15.0
MAX_SPEED    = 3.0
TURN_SCALE   = 0.12
N_INPUTS     = 7   # [dist, sin_b, cos_b, ns_wall, ew_wall, own_speed, stamina]
N_OUTPUTS    = 2

# ── Predator handicap (combats coevolutionary disengagement) ──────────────────
# With symmetric top speed the pursuer captures the evader essentially every
# time in a walled arena, so the prey gets a flat/shallow fitness gradient and
# never evolves (catch rate saturates at ~1.0). Scaling the predator's max speed
# below the prey's makes escape physically reachable, restoring the prey
# gradient. 1.0 = original symmetric behaviour. Env-var override is read here so
# spawned multiprocessing workers (which reimport this module) stay consistent
# with the parent during balance sweeps.
PRED_SPEED_FACTOR = float(os.environ.get('PP_PRED_SPEED_FACTOR', '0.9'))

# ── Stamina / energy budget (graded pressure) ─────────────────────────────────
# A finite reserve drained by sprinting and refilled at rest. When depleted, top
# speed is throttled to STAMINA_FLOOR of nominal, so neither side can sprint
# indefinitely — this removes the "max speed forever" dynamic that made the
# contest winner-take-all, forcing pacing and creating a graded outcome.
# Exposed to controllers as the 7th sensor so they can learn to pace; memory
# controllers can additionally anticipate (integrate exertion over time).
STAMINA_DEPLETE = float(os.environ.get('PP_STAMINA_DEPLETE', '0.05'))
STAMINA_RECOVER = float(os.environ.get('PP_STAMINA_RECOVER', '0.025'))
STAMINA_FLOOR   = float(os.environ.get('PP_STAMINA_FLOOR',   '0.45'))

# ── Obstacles / geometric cover (memory pressure) ─────────────────────────────
# Fixed circular obstacles. They block MOVEMENT in both observability modes, and
# in 'partial' mode they additionally block LINE-OF-SIGHT: an agent can break
# contact behind cover, after which only a memory-bearing controller can keep
# tracking the opponent's last-seen state. In 'full' mode the opponent is always
# sensed (X-ray), preserving the full-vs-partial observability contrast.
# Each obstacle is (cx, cy, radius) in arena units.
OBSTACLES = (
    (200.0, 200.0, 46.0),
    (110.0, 300.0, 34.0),
    (300.0, 110.0, 34.0),
)

# ── Arena randomization (v3 — addresses critique #6) ──────────────────────────
# In v2, the three obstacles sat at fixed positions and champions could memorise
# arena geometry. v3 supports per-episode randomization (PP_RANDOMIZE_OBSTACLES)
# and a held-out evaluation arena (PP_EVAL_ARENA_SEED) so we can detect
# overfitting. When disabled (both 0), v2 behaviour is preserved exactly.
PP_RANDOMIZE_OBSTACLES = int(os.environ.get('PP_RANDOMIZE_OBSTACLES', '0'))
PP_EVAL_ARENA_SEED     = int(os.environ.get('PP_EVAL_ARENA_SEED', '0'))

# ── Within-episode non-stationarity (v3 substrate-separation experiment) ──────
# At PP_SENSOR_FLIP_STEP > 0, the sensor channels are permuted mid-episode
# (distance moves to where stamina was, etc.). A reactive controller (MLP) has
# to wait for evolution to figure out the new mapping. A controller with
# within-lifetime plasticity (Hebbian) should adapt during the trial; an ESN's
# reservoir gives it a recent-history bias too. This is the test that directly
# demands what Hebbian was designed for.
#
# 0 = disabled (default, preserves v2 dynamics). >0 = flip step.
PP_SENSOR_FLIP_STEP = int(os.environ.get('PP_SENSOR_FLIP_STEP', '0'))

# Ramp width in steps: how many steps the flip takes to fully engage.
#   0  → instantaneous hard flip at PP_SENSOR_FLIP_STEP (original v3 behaviour)
#   N  → over steps [FLIP_STEP, FLIP_STEP+N], smoothly interpolate from the
#        original sensor reading to the permuted reading via
#            sensors_eff = (1 - α) * sensors + α * sensors[perm]
#
# A hard flip is the worst-case challenge for a slow Hebbian learner — pre/post
# correlations after the cliff edge are statistically unrelated to anything
# evolution saw at training time. Gradual perturbation lets the local Hebbian
# rule track the shift through plausible intermediate states (more biologically
# realistic too). 50–100 is a reasonable starting range for a 300–600 step trial.
PP_SENSOR_FLIP_RAMP = int(os.environ.get('PP_SENSOR_FLIP_RAMP', '0'))

# A fixed (deterministic) permutation of the 7 sensor channels. Chosen by hand
# so meaningful sensors (dist/sin/cos) move to positions the controller hadn't
# learned to use, while less-critical sensors (walls/stamina) take their place.
# Original order:  [dist, sin_b, cos_b, NS_wall, EW_wall, own_speed, stamina]
# Flipped order:   [stamina, EW_wall, NS_wall, dist, sin_b, cos_b, own_speed]
_SENSOR_FLIP_PERM = np.array([6, 4, 3, 0, 1, 2, 5], dtype=np.int32)

# When 1, the flip permutation is freshly sampled per trial from trial_seed
# instead of using the fixed _SENSOR_FLIP_PERM above. Tests the more general
# "substrates differ under within-episode non-stationarity" claim rather than
# the conditional "...under THIS specific perturbation." Default 0 preserves
# existing experimental conditions and saved-champion comparability.
PP_RANDOMIZE_SENSOR_FLIP = int(os.environ.get('PP_RANDOMIZE_SENSOR_FLIP', '0'))

# ── v4 fitness shaping (kills the binary cliff at the catch boundary) ─────────
# In v3, predator fitness ∈ {0} ∪ [1.0, 1.5] and prey fitness ∈ [0, 1) ∪ {1.0}
# — both sides had a binary cliff. Phase 1.1 fixed the predator side; phase
# 1.1b (added after a running n=10 sweep showed prey_mean ≡ 1.0) fixes the
# prey side symmetrically. CMA-ES rank selection partially launders the
# predator cliff but completely collapses on the prey ceiling: once any prey
# policy escapes, every escape scores exactly 1.0 and CMA-ES has zero signal
# to differentiate "barely escaped" from "stayed comfortably far."
#
# v4 with shaping:
#     if not caught:
#         pred_fitness = α · (1 − min_dist_seen / ARENA_DIAGONAL)   ∈ [0, α]
#         prey_fitness = 1.0 + α · (min_dist_seen / ARENA_DIAGONAL)  ∈ [1.0, 1.0 + α]
#
# Caught predators (≥ 1.0) always outrank uncaught (≤ α). Escaped prey
# (≥ 1.0) always outrank caught (< 1.0). Default α=0.3.
# Set PP_V4_FITNESS_SHAPING=0 to recover v3 behaviour exactly.
PP_V4_FITNESS_SHAPING       = int(os.environ.get('PP_V4_FITNESS_SHAPING', '1'))
PP_V4_FITNESS_SHAPING_ALPHA = float(os.environ.get('PP_V4_FITNESS_SHAPING_ALPHA', '0.3'))
ARENA_DIAGONAL = float(np.sqrt(2.0)) * ARENA

# ── v4 per-replicate ESN reservoir ────────────────────────────────────────────
# In v3 every ESN individual across every replicate searched the same fixed
# reservoir (RESERVOIR_SEED). v4 derives a per-replicate reservoir from the
# training seed so "ESN inter-replicate variance" is no longer confounded with
# "all ESN replicates share the exact same dynamical core." Default ON in v4.
# Set PP_V4_ESN_RESEED=0 to recover v3 behaviour exactly.
PP_V4_ESN_RESEED = int(os.environ.get('PP_V4_ESN_RESEED', '1'))

# ── v4 body-noise perturbation (body-as-memory disambiguation) ────────────────
# A "memoryless" MLP is only memoryless *in the controller*. The agent's body
# integrates: heading persists step-to-step, so a policy that says "given the
# last-seen bearing, keep going that way" is encoded in the *body's* kinematic
# state, not the controller's. This perturbation adds Gaussian noise (in
# radians) to the agent's heading each step, disrupting smooth integration.
#
# Comparison logic: MLP relying on body-as-memory should degrade more under
# heading noise than Hebbian/ESN, which store memory in the controller. The
# paired manipulation (same controllers, with/without noise) is cleaner than
# comparing a regular MLP to a "MarkovMLP" baseline with a different action
# distribution.
#
# Default 0.0 (off). 0.05 rad ≈ 3°/step accumulates to ~13°/20 steps.
PP_V4_HEADING_NOISE_STD = float(os.environ.get('PP_V4_HEADING_NOISE_STD', '0.0'))


def _flip_perm_for_trial(trial_seed: int | None):
    """The sensor permutation used in this trial.

    If PP_RANDOMIZE_SENSOR_FLIP=1 and trial_seed is given, sample a fresh
    derangement-style permutation deterministically from trial_seed
    (so re-runs of the same trial seed reproduce). Otherwise return the
    fixed _SENSOR_FLIP_PERM.
    """
    if PP_RANDOMIZE_SENSOR_FLIP and trial_seed is not None:
        rng = np.random.default_rng((trial_seed ^ 0xC0FFEE) & 0xFFFF_FFFF)
        for _ in range(20):
            perm = rng.permutation(N_INPUTS)
            # Reject the identity perm (would be a no-op flip).
            if np.any(perm != np.arange(N_INPUTS)):
                return perm.astype(np.int32)
        return perm.astype(np.int32)
    return _SENSOR_FLIP_PERM

# Heldout arenas are sampled from this generator with the same obstacle count
# and similar radii to the training arena.
_OBSTACLE_COUNT      = len(OBSTACLES)
_OBSTACLE_RADII      = tuple(o[2] for o in OBSTACLES)
_OBSTACLE_MIN_MARGIN = 60.0  # keep away from arena walls
_OBSTACLE_MIN_SEP    = 80.0  # keep obstacles apart


def _sample_obstacles(seed: int):
    """Generate an obstacle layout deterministically from `seed` with the same
    count and radii as the base arena, but randomized positions. Used both for
    per-episode randomization and for held-out evaluation arenas."""
    rng = np.random.default_rng(seed & 0xFFFF_FFFF)
    out = []
    for r in _OBSTACLE_RADII:
        for _ in range(200):
            cx = float(rng.uniform(_OBSTACLE_MIN_MARGIN, ARENA - _OBSTACLE_MIN_MARGIN))
            cy = float(rng.uniform(_OBSTACLE_MIN_MARGIN, ARENA - _OBSTACLE_MIN_MARGIN))
            ok = True
            for (px, py, pr) in out:
                if (cx - px) ** 2 + (cy - py) ** 2 < (_OBSTACLE_MIN_SEP + r + pr) ** 2:
                    ok = False; break
            if ok:
                out.append((cx, cy, float(r)))
                break
        else:
            # Fallback: place on grid to ensure we always produce N obstacles
            out.append((float(rng.uniform(_OBSTACLE_MIN_MARGIN, ARENA - _OBSTACLE_MIN_MARGIN)),
                        float(rng.uniform(_OBSTACLE_MIN_MARGIN, ARENA - _OBSTACLE_MIN_MARGIN)),
                        float(r)))
    return tuple(out)


def get_obstacles(trial_seed: int | None = None):
    """Return the obstacle layout for the *current* trial.

    Resolution order (first match wins):
      1. PP_EVAL_ARENA_SEED > 0  → that held-out arena (fixed across trials)
      2. PP_RANDOMIZE_OBSTACLES  → freshly sampled per trial from trial_seed
      3. otherwise               → the base OBSTACLES layout (v2 default)
    """
    if PP_EVAL_ARENA_SEED:
        return _sample_obstacles(PP_EVAL_ARENA_SEED)
    if PP_RANDOMIZE_OBSTACLES and trial_seed is not None:
        return _sample_obstacles(trial_seed)
    return OBSTACLES


def point_in_obstacle(x: float, y: float, pad: float = 0.0,
                      obstacles=None) -> bool:
    for cx, cy, r in (obstacles if obstacles is not None else OBSTACLES):
        if (x - cx) ** 2 + (y - cy) ** 2 < (r + pad) ** 2:
            return True
    return False


def segment_blocked(x0: float, y0: float, x1: float, y1: float,
                    obstacles=None) -> bool:
    """True if segment (x0,y0)->(x1,y1) passes through any obstacle circle."""
    dx, dy = x1 - x0, y1 - y0
    seg2 = dx * dx + dy * dy
    for cx, cy, r in (obstacles if obstacles is not None else OBSTACLES):
        if seg2 <= 1e-9:
            if (x0 - cx) ** 2 + (y0 - cy) ** 2 < r * r:
                return True
            continue
        t = ((cx - x0) * dx + (cy - y0) * dy) / seg2
        t = min(1.0, max(0.0, t))
        px, py = x0 + t * dx, y0 + t * dy
        if (px - cx) ** 2 + (py - cy) ** 2 < r * r:
            return True
    return False


def resolve_obstacle_collision(nx: float, ny: float, obstacles=None) -> tuple:
    """Push a point that has entered an obstacle out to the circle surface."""
    for cx, cy, r in (obstacles if obstacles is not None else OBSTACLES):
        d2 = (nx - cx) ** 2 + (ny - cy) ** 2
        if d2 < r * r:
            d = max(np.sqrt(d2), 1e-6)
            nx = cx + (nx - cx) / d * r
            ny = cy + (ny - cy) / d * r
    return nx, ny

# ── Observability ─────────────────────────────────────────────────────────────
# 'full'    — opponent always sensed (original behaviour).
# 'partial' — opponent only sensed within VISIBILITY_RADIUS of the agent.
#             Beyond that, the distance sensor saturates to 1.0 and the
#             bearing sensors zero out — agents must remember last-seen state.
OBSERVABILITY_MODES = ('full', 'partial')
VISIBILITY_RADIUS   = 0.30 * ARENA       # 120 / ARENA — opponent invisible past this

# ── Controller registry ──────────────────────────────────────────────────────
# Each entry: (class, hidden_size). Hidden sizes chosen so genome dimensions
# sit in the same ballpark (Hebbian 142, ESN 215, MLP 146).
CONTROLLER_REGISTRY = {
    'hebbian':     (HebbianNetwork,           10),
    'mod_hebbian': (ModulatedHebbianNetwork,  10),
    'esn':         (EchoStateNetwork,        100),
    'mlp':         (FeedforwardNetwork,       16),
}

DEFAULT_CONTROLLER = 'hebbian'

# ── Genome padding (v3 — addresses critique #1, #2) ───────────────────────────
# In v2, the three controllers had *different* network-gene counts (Hebbian 142,
# ESN 215, MLP 146). CMA-ES on a 215-dim landscape is a different (harder) search
# than on a 142-dim one — so the v2 claim of "equal-sized genome search" was
# false. v3 pads Hebbian and MLP with dummy genes that the CMA optimiser sees
# but the controller ignores, so all three substrates inhabit the same search
# space dimensionality (matched to the largest, ESN).
#
# PP_GENOME_PADDING=1 (default) enables padding. Set 0 to reproduce v2 behaviour
# (e.g. when re-evaluating saved v2 champions).
#
# This is *gene-count* parity, not capability parity — see project_companion.md
# §3.3 for the discussion of why both kinds of "fairness" matter.
PP_GENOME_PADDING = int(os.environ.get('PP_GENOME_PADDING', '1'))


def get_controller_cls(name: str):
    if name not in CONTROLLER_REGISTRY:
        raise ValueError(f"Unknown controller '{name}'. "
                         f"Choose from {list(CONTROLLER_REGISTRY)}.")
    return CONTROLLER_REGISTRY[name][0]


def get_hidden_size(name: str) -> int:
    return CONTROLLER_REGISTRY[name][1]


def get_network_genome_size(name: str) -> int:
    """Number of *meaningful* network genes used by the controller."""
    cls = get_controller_cls(name)
    return cls.genome_size(N_INPUTS, get_hidden_size(name), N_OUTPUTS)


def get_target_network_size() -> int:
    """The padded target size — max of all controllers' network gene counts."""
    return max(get_network_genome_size(n) for n in CONTROLLER_REGISTRY)


def get_padded_network_size(name: str) -> int:
    """Network gene count after padding (equal across controllers when enabled)."""
    if PP_GENOME_PADDING:
        return get_target_network_size()
    return get_network_genome_size(name)


def get_full_genome_size(name: str) -> int:
    """Total genome size seen by CMA-ES (body genes + padded network genes)."""
    return N_BODY_GENES + get_padded_network_size(name)


def get_full_genome_size_unpadded(name: str) -> int:
    """v2-style size (no padding) — useful for loading legacy v2 champions."""
    return N_BODY_GENES + get_network_genome_size(name)


# ── Morphology ────────────────────────────────────────────────────────────────
N_BODY_GENES = 5

# Upper bound on the catch-radius gene. Originally 2.5, which let the predator
# evolve a free ~36px catch zone (~9% of arena width) at no cost — body_size
# penalises speed/turn but catch_radius was unconstrained. Capped lower so the
# catch zone is not a free win. Env-var override for balance sweeps.
CATCH_RADIUS_MAX = float(os.environ.get('PP_CATCH_RADIUS_MAX', '1.5'))

# ── Stat budget (opt-in) ──────────────────────────────────────────────────────
# Without a budget, evolution sets every performance gene to its cap — there is
# no incentive to specialise, so the predator becomes "max speed + max catch +
# max sensor + max turn" simultaneously and catches every prey it sees. This
# saturates the dynamic: catch becomes deterministic once the predator engages
# (P(catch|min_dist≤catch_radius) = 100% empirically).
#
# Setting PP_STAT_BUDGET=T (>0) forces the sum of normalised stat fractions
# across {speed_mult, turn_mult, sensor_range, catch_radius} to ≤ T. If a
# genome over-budgets, all four stats are scaled down proportionally to hit T.
# Max fraction sum is 4.0; T=2.0 means a specialist can max ≈2 stats.
#
# body_size is excluded — it has its own penalty mechanism.
# Default 0.0 = disabled (preserves existing behaviour & saved champions).
PP_STAT_BUDGET = float(os.environ.get('PP_STAT_BUDGET', '0.0'))
STAT_BUDGET_KEYS = ('speed_mult', 'turn_mult', 'sensor_range', 'catch_radius')

TRAIT_RANGES = {
    'speed_mult':   (0.4, 2.0),
    'turn_mult':    (0.3, 2.5),
    'sensor_range': (0.3, 1.8),
    'body_size':    (0.5, 1.8),
    'catch_radius': (0.5, CATCH_RADIUS_MAX),
}
TRAIT_KEYS = ['speed_mult', 'turn_mult', 'sensor_range', 'body_size', 'catch_radius']


def _sigmoid_squash(v, lo, hi):
    s = 1.0 / (1.0 + np.exp(-float(np.clip(v, -10, 10))))
    return lo + s * (hi - lo)


def parse_body_genes(genes, role='predator'):
    genes = np.asarray(genes, dtype=np.float32)
    return {k: _sigmoid_squash(genes[i], *TRAIT_RANGES[k])
            for i, k in enumerate(TRAIT_KEYS)}


def apply_stat_budget(traits: dict, target: float,
                      keys=STAT_BUDGET_KEYS) -> dict:
    """
    Force the sum of normalised stat fractions across `keys` to ≤ `target`.
    Each stat's fraction = (value - lo) / (hi - lo) ∈ [0, 1].
    If sum > target, all stats are scaled down proportionally so sum = target.

    Soft scaling (not hard clipping) gives evolution a smooth gradient: a
    genome that over-budgets still produces a valid agent, just one with
    lower stats. Pareto trade-offs emerge naturally.
    """
    if target <= 0:
        return traits
    t = dict(traits)
    fracs = {}
    for k in keys:
        lo, hi = TRAIT_RANGES[k]
        span   = hi - lo if hi > lo else 1.0
        fracs[k] = (t[k] - lo) / span
    total = sum(fracs.values())
    if total > target and total > 1e-9:
        scale = target / total
        for k in keys:
            lo, hi = TRAIT_RANGES[k]
            t[k]   = float(lo + fracs[k] * scale * (hi - lo))
    return t


def apply_body_constraints(traits):
    t    = dict(traits)
    size = t['body_size']
    lo_s, hi_s = TRAIT_RANGES['speed_mult']
    lo_t, hi_t = TRAIT_RANGES['turn_mult']
    t['speed_mult'] = float(np.clip(t['speed_mult'] * (1.0 / size) ** 0.6, lo_s, hi_s))
    t['turn_mult']  = float(np.clip(t['turn_mult']  * (1.0 / size) ** 0.4, lo_t, hi_t))
    # Apply stat budget last so it operates on the body-size-adjusted values.
    # Default 0.0 ⇒ this is a no-op and existing results are unchanged.
    if PP_STAT_BUDGET > 0:
        t = apply_stat_budget(t, PP_STAT_BUDGET)
    return t


# ── Legacy aliases — default-controller sizes for code that hasn't been
# updated to the controller-pluggable API yet (e.g. legacy notebooks). ────────
GENOME_SIZE      = get_network_genome_size(DEFAULT_CONTROLLER)
FULL_GENOME_SIZE = get_full_genome_size(DEFAULT_CONTROLLER)
N_HIDDEN         = get_hidden_size(DEFAULT_CONTROLLER)


# ── Agent ─────────────────────────────────────────────────────────────────────

class Agent:
    """Single differential-drive agent with evolved morphology + controller."""

    def __init__(self, genome: np.ndarray, role: str,
                 controller_type: str = DEFAULT_CONTROLLER,
                 observability: str = 'full',
                 obstacles=None,
                 replicate_seed: int | None = None):
        assert role in ('predator', 'prey')
        assert observability in OBSERVABILITY_MODES, \
            f"observability must be one of {OBSERVABILITY_MODES}, got {observability!r}"
        self.role            = role
        self.controller_type = controller_type
        self.observability   = observability
        # Obstacles for this trial. Stored on the agent so sensors and step()
        # use the same layout, even when randomized per trial.
        self.obstacles       = obstacles if obstacles is not None else OBSTACLES

        cls       = get_controller_cls(controller_type)
        n_hid     = get_hidden_size(controller_type)
        used_net  = cls.genome_size(N_INPUTS, n_hid, N_OUTPUTS)
        full_pad  = N_BODY_GENES + get_padded_network_size(controller_type)
        full_unp  = N_BODY_GENES + used_net

        genome = np.asarray(genome, dtype=np.float32)
        # Accept either the padded length (the new default) or the v2-style
        # unpadded length (for backward compat with saved v2 champions). The
        # controller only ever sees the leading `used_net` genes; any padding
        # bytes at the tail are dummy genes that CMA-ES optimises but the
        # forward pass ignores.
        if len(genome) not in (full_pad, full_unp):
            raise AssertionError(
                f"Agent genome length {len(genome)} matches neither padded "
                f"({full_pad}) nor unpadded ({full_unp}) sizes for controller "
                f"'{controller_type}'"
            )

        body_genes    = genome[:N_BODY_GENES]
        network_genes = genome[N_BODY_GENES:N_BODY_GENES + used_net]

        traits = apply_body_constraints(parse_body_genes(body_genes, role))
        self.speed_mult   = traits['speed_mult']
        self.turn_mult    = traits['turn_mult']
        self.sensor_range = traits['sensor_range']
        self.body_size    = traits['body_size']
        self.catch_radius = traits['catch_radius']

        speed_factor    = PRED_SPEED_FACTOR if role == 'predator' else 1.0
        self.max_speed  = MAX_SPEED  * self.speed_mult * speed_factor
        self.turn_scale = TURN_SCALE * self.turn_mult

        # v4: per-replicate ESN reservoir. When PP_V4_ESN_RESEED is off we pass
        # None, which restores v3's globally-shared reservoir.
        ctrl_seed = (None if not PP_V4_ESN_RESEED else
                     (replicate_seed if replicate_seed is not None else None))
        self.network = cls(network_genes, N_INPUTS, n_hid, N_OUTPUTS,
                           replicate_seed=ctrl_seed)
        self.reset()

    def reset(self):
        lo, hi = (50, 180) if self.role == 'predator' else (220, 350)
        x, y = self._find_spawn(lo, hi)
        self.x, self.y = x, y

        self.angle   = float(np.random.uniform(0, 2 * np.pi))
        self.speed   = 0.0
        self.stamina = 1.0
        self.fitness = 0.0
        self.network.reset_state()

    def _find_spawn(self, lo: float, hi: float) -> tuple:
        """Sample a non-overlapping spawn point.

        Order of attempts:
          1. Up to 100 uniform draws from the role's spawn box.
          2. If the box is fully obstructed, fall back to up to 200 draws
             from the broader arena (avoids the spawn-inside-obstacle bug
             when randomized obstacles happen to cover the spawn box).
          3. If still nothing works, raise — this signals an arena that's
             genuinely too crowded to play in and should not be silently
             allowed to spawn an agent inside a rock.
        """
        for _ in range(100):
            x = float(np.random.uniform(lo, hi))
            y = float(np.random.uniform(lo, hi))
            if not point_in_obstacle(x, y, pad=8.0, obstacles=self.obstacles):
                return x, y
        for _ in range(200):
            x = float(np.random.uniform(10.0, ARENA - 10.0))
            y = float(np.random.uniform(10.0, ARENA - 10.0))
            if not point_in_obstacle(x, y, pad=8.0, obstacles=self.obstacles):
                return x, y
        raise RuntimeError(
            f"Could not place {self.role} after 300 attempts — obstacle "
            f"layout leaves no clear spawn point. Check obstacle radii / "
            f"PP_RANDOMIZE_OBSTACLES seeding."
        )

    def get_sensors(self, other: 'Agent') -> np.ndarray:
        dx   = other.x - self.x
        dy   = other.y - self.y
        dist = float(np.sqrt(dx * dx + dy * dy))

        # Sensor range gene scales how far the agent's own eyes can see.
        # Effective visibility = base visibility radius * sensor_range gene.
        # In 'full' mode the cap is effectively the arena diagonal.
        # In 'partial' mode the opponent is also occluded behind obstacles
        # (line-of-sight blocked) — the agent must then remember its last seen
        # state. 'full' mode keeps X-ray vision so the only added difficulty in
        # 'partial' is the memory demand.
        if self.observability == 'partial':
            visible = dist <= VISIBILITY_RADIUS * self.sensor_range
            if visible and segment_blocked(self.x, self.y, other.x, other.y,
                                           obstacles=self.obstacles):
                visible = False
        else:
            visible = True

        if visible:
            perceived = np.clip(dist / (ARENA * self.sensor_range), 0.0, 1.0)
            abs_angle = np.arctan2(dy, dx)
            rel_angle = abs_angle - self.angle
            sin_b, cos_b = float(np.sin(rel_angle)), float(np.cos(rel_angle))
        else:
            # Occluded: saturated "far" reading, no bearing information.
            perceived    = 1.0
            sin_b, cos_b = 0.0, 0.0

        ns_wall = min(self.y, ARENA - self.y) / ARENA
        ew_wall = min(self.x, ARENA - self.x) / ARENA

        return np.array([
            perceived,
            sin_b,
            cos_b,
            ns_wall,
            ew_wall,
            abs(self.speed) / max(self.max_speed, 1e-6),
            self.stamina,
        ], dtype=np.float32)

    def step(self, sensors: np.ndarray):
        out         = self.network.forward(sensors)
        left, right = float(out[0]), float(out[1])

        # Fatigue throttles top speed; stamina then drains with exertion and
        # refills at rest.
        cap         = self.max_speed * (STAMINA_FLOOR + (1.0 - STAMINA_FLOOR) * self.stamina)
        self.speed  = (left + right) / 2.0 * cap
        turn        = (right - left) * self.turn_scale
        self.angle += turn

        # v4: optional body-noise (PP_V4_HEADING_NOISE_STD). Disrupts the
        # body-as-integrator that lets a memoryless controller piggyback on
        # heading persistence. Applied symmetrically to predator and prey.
        if PP_V4_HEADING_NOISE_STD > 0.0:
            self.angle += float(np.random.normal(0.0, PP_V4_HEADING_NOISE_STD))

        self._update_stamina()

        nx = self.x + self.speed * np.cos(self.angle)
        ny = self.y + self.speed * np.sin(self.angle)
        nx, ny = resolve_obstacle_collision(nx, ny, obstacles=self.obstacles)
        self.x, self.y = nx, ny

        if self.x < 0:     self.x = 0.0;   self.angle = np.pi - self.angle
        if self.x > ARENA: self.x = ARENA; self.angle = np.pi - self.angle
        if self.y < 0:     self.y = 0.0;   self.angle = -self.angle
        if self.y > ARENA: self.y = ARENA; self.angle = -self.angle

    def _update_stamina(self):
        exertion = abs(self.speed) / max(self.max_speed, 1e-6)
        self.stamina = float(np.clip(
            self.stamina + STAMINA_RECOVER * (1.0 - exertion)
                         - STAMINA_DEPLETE * exertion,
            0.0, 1.0))

    @property
    def effective_catch_dist(self):
        return CATCH_DIST * self.catch_radius


# ── Trial ─────────────────────────────────────────────────────────────────────

def run_trial(pred_genome, prey_genome, n_steps=300, render=False,
              pred_controller=DEFAULT_CONTROLLER,
              prey_controller=DEFAULT_CONTROLLER,
              observability: str = 'full',
              record_diagnostics=False,
              trial_seed: int | None = None,
              sensor_flip_step: int | None = None,
              replicate_seed: int | None = None,
              pred_replicate_seed: int | None = None,
              prey_replicate_seed: int | None = None):
    """
    Run one predator-prey trial. Returns a dict with fitnesses, catch info,
    and (optionally) per-step diagnostics for the lesion / utilization analysis.

    Args:
        trial_seed: Used by per-episode obstacle randomization
            (PP_RANDOMIZE_OBSTACLES) to produce a reproducible layout.
        sensor_flip_step: If set, at this step the sensor wiring is permuted
            (v3 non-stationarity experiment). Overrides PP_SENSOR_FLIP_STEP.
    """
    obstacles = get_obstacles(trial_seed)
    # Per-agent replicate seeds — needed for cross-architecture tournament
    # where predator (rep i) plays prey (rep j) and each agent's ESN
    # reservoir must match its own training. When unset, fall back to the
    # shared `replicate_seed` (the common case: self-play or single rep).
    p_seed = pred_replicate_seed if pred_replicate_seed is not None else replicate_seed
    y_seed = prey_replicate_seed if prey_replicate_seed is not None else replicate_seed
    predator = Agent(pred_genome, 'predator', pred_controller,
                     observability=observability, obstacles=obstacles,
                     replicate_seed=p_seed)
    prey     = Agent(prey_genome, 'prey',     prey_controller,
                     observability=observability, obstacles=obstacles,
                     replicate_seed=y_seed)

    # Resolve sensor-flip step: explicit arg > env var > none.
    flip_step = sensor_flip_step if sensor_flip_step is not None else PP_SENSOR_FLIP_STEP
    flip_ramp = PP_SENSOR_FLIP_RAMP
    sensor_perm = _flip_perm_for_trial(trial_seed)

    caught       = False
    catch_step   = -1
    min_dist_seen = float('inf')   # v4 fitness shaping — see PP_V4_FITNESS_SHAPING
    frames       = [] if render else None
    diag         = ({'dist': [], 'pred_probe': [], 'prey_probe': []}
                    if record_diagnostics else None)

    for step in range(n_steps):
        # Within-episode non-stationarity: permute sensor channels mid-trial.
        # The controller's input layer now sees a different mapping; only a
        # controller that can adapt (Hebbian plasticity, or to some extent the
        # ESN's reservoir dynamics) recovers within the remaining steps.
        #
        # If PP_SENSOR_FLIP_RAMP > 0, we linearly interpolate between original
        # and permuted readings instead of cliff-flipping. α grows from 0 → 1
        # over [flip_step, flip_step + ramp].
        if flip_step and step >= flip_step:
            if flip_ramp > 0:
                alpha = min(1.0, (step - flip_step + 1) / float(flip_ramp))
            else:
                alpha = 1.0
        else:
            alpha = 0.0

        ps = predator.get_sensors(prey)
        ys = prey.get_sensors(predator)
        if alpha > 0.0:
            ps = (1.0 - alpha) * ps + alpha * ps[sensor_perm]
            ys = (1.0 - alpha) * ys + alpha * ys[sensor_perm]
        predator.step(ps)
        prey.step(ys)

        if render:
            frames.append(((predator.x, predator.y), (prey.x, prey.y)))

        dist = float(np.sqrt((predator.x - prey.x) ** 2 + (predator.y - prey.y) ** 2))
        if dist < min_dist_seen:
            min_dist_seen = dist

        if record_diagnostics:
            diag['dist'].append(dist)
            diag['pred_probe'].append(_probe(predator))
            diag['prey_probe'].append(_probe(prey))

        if dist < predator.effective_catch_dist:
            caught     = True
            catch_step = step
            predator.fitness = 1.0 + 0.5 * (1.0 - step / n_steps)
            prey.fitness     = step / n_steps
            break

    if not caught:
        if PP_V4_FITNESS_SHAPING:
            # Symmetric continuous shaping (v4 phase 1.1 + 1.1b). Without
            # this, the predator side has gradient {0} ∪ [1.0, 1.5] (1.1
            # fixed it) and the prey side has gradient [0, 1) ∪ {1.0} (1.1b
            # fixes it): every prey escape scored exactly 1.0 regardless of
            # separation, so CMA-ES had no signal to differentiate "barely
            # escaped" from "stayed comfortably far" and the prey selection
            # collapsed to drift once any policy could escape.
            #
            # proximity ∈ [0, 1]: 1 when min_dist=0 (almost caught),
            # 0 when min_dist=DIAGONAL (impossibly far apart).
            proximity = 1.0 - min(min_dist_seen, ARENA_DIAGONAL) / ARENA_DIAGONAL
            predator.fitness = PP_V4_FITNESS_SHAPING_ALPHA * proximity
            # Prey ∈ [1.0, 1.0 + α] — strictly above caught range [0, 1).
            # High when min_dist large (safe escape), low (≈1.0) when barely.
            prey.fitness     = 1.0 + PP_V4_FITNESS_SHAPING_ALPHA * (1.0 - proximity)
        else:
            predator.fitness = 0.0
            prey.fitness     = 1.0

    result = {
        'pred_fitness': predator.fitness,
        'prey_fitness': prey.fitness,
        'caught':       caught,
        'catch_step':   catch_step,
    }
    if render:             result['frames'] = frames
    if record_diagnostics: result['diag']   = diag
    return result


def _probe(agent: Agent) -> float:
    """Per-step memory-utilization probe — controller-specific."""
    net = agent.network
    if hasattr(net, 'plasticity_magnitude'):
        return net.plasticity_magnitude()
    if hasattr(net, 'state_entropy'):
        return net.state_entropy()
    return 0.0


def evaluate_against_set(genome, role, opponents, n_steps=300, n_trials=2,
                         controller=DEFAULT_CONTROLLER,
                         opponent_controller=DEFAULT_CONTROLLER,
                         observability='full'):
    """Mean fitness across opponent × trial combinations."""
    scores = []
    for opp in opponents:
        for _ in range(n_trials):
            if role == 'predator':
                res = run_trial(genome, opp, n_steps,
                                pred_controller=controller,
                                prey_controller=opponent_controller,
                                observability=observability)
                scores.append(res['pred_fitness'])
            else:
                res = run_trial(opp, genome, n_steps,
                                pred_controller=opponent_controller,
                                prey_controller=controller,
                                observability=observability)
                scores.append(res['prey_fitness'])
    return float(np.mean(scores)) if scores else 0.0
