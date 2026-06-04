"""
echo_state_network.py

Echo State Network controller (Jaeger, 2001) for predator-prey
evolutionary robotics. The reservoir is a fixed sparse random
recurrent layer; only the output weights and the spectral radius
are evolved.

State update:
    x(t+1) = (1 - leak) * x(t)
           + leak * tanh(W_in @ [u; 1] + W_res_eff @ x(t))

Output:
    y(t)  = tanh(W_out @ [x(t+1); u; 1])

W_in and W_res are drawn once from a fixed seed and shared across
all individuals — evolution rescales W_res by the evolved spectral
radius gene rather than searching the recurrent matrix directly
(Jaeger's standard recipe; matches the report's design).

Genome layout (flat float vector):
    [rho_gene (1) | W_out_flat ((n_hidden + n_inputs + 1) * n_outputs)]

The first gene is sigmoid-squashed into [SPECTRAL_LO, SPECTRAL_HI].
"""

import numpy as np


# ── Reservoir hyperparameters (fixed; only spectral radius is evolved) ───────
RESERVOIR_SEED = 0xE5C0_5EED      # deterministic — same reservoir for all agents
RESERVOIR_SPARSITY = 0.1          # fraction of non-zero recurrent connections
LEAK_RATE = 0.3                   # state update smoothing
SPECTRAL_LO, SPECTRAL_HI = 0.5, 1.5
INPUT_SCALE = 1.0                 # scale of W_in entries before reservoir nonlinearity


def _sigmoid_squash(v, lo, hi):
    s = 1.0 / (1.0 + np.exp(-float(np.clip(v, -10.0, 10.0))))
    return lo + s * (hi - lo)


def _build_base_reservoir(n_inputs: int, n_hidden: int, seed: int = RESERVOIR_SEED):
    """
    Construct a (W_in, W_res_base) pair from `seed`.

    W_res_base is rescaled so its spectral radius is exactly 1.0;
    each agent then multiplies it by its evolved spectral radius.
    """
    rng = np.random.default_rng(seed)

    # Dense W_in including bias column
    w_in = rng.uniform(-INPUT_SCALE, INPUT_SCALE,
                       size=(n_hidden, n_inputs + 1)).astype(np.float32)

    # Sparse recurrent matrix
    w_res = rng.standard_normal(size=(n_hidden, n_hidden)).astype(np.float32)
    mask  = rng.random(size=(n_hidden, n_hidden)) < RESERVOIR_SPARSITY
    w_res *= mask

    # Normalise to spectral radius 1.0
    eigs = np.linalg.eigvals(w_res)
    rho  = float(np.max(np.abs(eigs)))
    if rho > 0:
        w_res /= rho

    return w_in, w_res.astype(np.float32)


class EchoStateNetwork:
    """
    Architecture:
        Input     (n_inputs)
        Reservoir (n_hidden) — fixed sparse random recurrent, leaky tanh
        Output    (n_outputs) — evolved linear readout, tanh-squashed

    Genome layout:
        [rho_gene (1) | W_out_flat ((n_hidden + n_inputs + 1) * n_outputs)]
    """

    # Cache reservoirs keyed by (n_inputs, n_hidden, seed) — built once per
    # unique seed. In v3 the seed was fixed (RESERVOIR_SEED) so every individual
    # across every replicate searched the same recurrent structure, confounding
    # "ESN inter-replicate variance" claims with "all ESN replicates share the
    # exact same dynamical core." v4 derives the seed from `replicate_seed`
    # (None falls back to v3 behaviour) so each replicate gets its own reservoir.
    _RESERVOIR_CACHE: dict = {}

    def __init__(self, genome: np.ndarray, n_inputs: int, n_hidden: int, n_outputs: int,
                 replicate_seed: int | None = None):
        self.n_inputs  = n_inputs
        self.n_hidden  = n_hidden
        self.n_outputs = n_outputs

        expected = self.genome_size(n_inputs, n_hidden, n_outputs)
        assert len(genome) == expected, (
            f"Genome length {len(genome)} != expected {expected}"
        )

        # ── Spectral radius gene → bounded rho ────────────────────────────────
        rho_gene = float(genome[0])
        self.spectral_radius = _sigmoid_squash(rho_gene, SPECTRAL_LO, SPECTRAL_HI)

        # ── Output weights ────────────────────────────────────────────────────
        readout_dim = n_hidden + n_inputs + 1   # reservoir + input + bias
        w_out_flat  = np.asarray(genome[1:1 + readout_dim * n_outputs], dtype=np.float32)
        self.W_out  = w_out_flat.reshape(n_outputs, readout_dim).copy()

        # ── Fixed reservoir (cached per seed) ─────────────────────────────────
        # replicate_seed=None reproduces v3 (single global reservoir). Any int
        # gives that replicate its own reservoir. Cache key includes the seed
        # so the multiprocessing workers don't keep rebuilding it.
        seed = RESERVOIR_SEED if replicate_seed is None else int(replicate_seed)
        key  = (n_inputs, n_hidden, seed)
        if key not in EchoStateNetwork._RESERVOIR_CACHE:
            EchoStateNetwork._RESERVOIR_CACHE[key] = _build_base_reservoir(
                n_inputs, n_hidden, seed)
        self.W_in, self._W_res_base = EchoStateNetwork._RESERVOIR_CACHE[key]

        # Effective recurrent matrix for this individual
        self.W_res = (self.spectral_radius * self._W_res_base).astype(np.float32)

        # Reservoir state
        self.x = np.zeros(n_hidden, dtype=np.float32)

        # Lesion control (off by default). When True, the reservoir state
        # is re-randomised every forward() call — destroys temporal
        # integration but preserves the readout's instantaneous mapping.
        # Used by the post-hoc lesion analysis.
        self.lesion_scramble_state = False
        self._lesion_rng = np.random.default_rng(0)

    @staticmethod
    def genome_size(n_inputs: int, n_hidden: int, n_outputs: int) -> int:
        readout_dim = n_hidden + n_inputs + 1
        return 1 + readout_dim * n_outputs

    def forward(self, u: np.ndarray) -> np.ndarray:
        """
        One timestep update + readout. Returns motor outputs in [-1, 1].
        """
        u   = np.asarray(u, dtype=np.float32)
        u_b = np.append(u, 1.0)                              # (n_inputs+1,)

        pre = self.W_in @ u_b + self.W_res @ self.x          # (n_hidden,)
        self.x = (1.0 - LEAK_RATE) * self.x + LEAK_RATE * np.tanh(pre)

        if self.lesion_scramble_state:
            # Replace reservoir state with iid noise — kills temporal memory
            self.x = self._lesion_rng.standard_normal(self.n_hidden).astype(np.float32) * 0.5

        readout = np.concatenate([self.x, u_b])              # (n_hidden+n_inputs+1,)
        return np.tanh(self.W_out @ readout)                 # (n_outputs,)

    def reset_state(self):
        """Clear reservoir state — call between trials."""
        self.x[:] = 0.0

    # ── Diagnostics for post-hoc analysis ─────────────────────────────────
    def state_entropy(self) -> float:
        """Shannon entropy of the binned reservoir state — used as a
        memory-utilization probe (reservoir richness) in the analysis."""
        bins = np.histogram(self.x, bins=16, range=(-1.0, 1.0))[0]
        p = bins / max(bins.sum(), 1)
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())
