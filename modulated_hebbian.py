"""
modulated_hebbian.py — v4 controller (project_companion.md §13.2 follow-up).

Plain Hebbian (HebbianNetwork) updates weights every step using only local
pre/post activity. With no error signal and no neuromodulation, the rule is
unsupervised: it cannot distinguish "this weight change helped" from "this
weight change hurt." For the sensor-flip experiment specifically, that means
plasticity has nothing telling it which direction to move the weights when
the channel mapping changes mid-trial.

This controller adds a single global modulation signal derived from the
distance sensor (input channel 0):

    R(t) = tanh( modulation_scale · (dist(t-1) − dist(t)) )

`dist(t-1) − dist(t)` is positive when the opponent appears closer than last
step. For a predator, "closer" is good; for prey, "closer" is bad. Rather
than hand-code the sign by role (which would break role-symmetry of the
controller contract), we let evolution choose the sign through the evolved
`modulation_scale` gene (sigmoid-squashed to [−MOD_LIMIT, MOD_LIMIT]).

Plasticity update is then:

    Δw_ij = R(t) · η_j · (A_j · pre_i · post_j
                        + B_j · pre_i
                        + C_j · post_j
                        + D_j)

When `modulation_scale ≈ 0`, R(t) ≈ 0 and plasticity is silenced — evolution
can effectively choose to disable the rule entirely if it isn't helping.
When `modulation_scale` is non-zero, weight changes are gated by the
distance-change signal, giving the rule something like a fitness gradient
without needing an explicit reward.

Genome layout (extends HebbianNetwork by one scalar at the tail):
    [W1_init | W2 | eta | A | B | C | D | mod_scale_gene]

Interface (shared with HebbianNetwork, EchoStateNetwork, FeedforwardNetwork):
    __init__(genome, n_inputs, n_hidden, n_outputs, replicate_seed=None)
    genome_size(n_inputs, n_hidden, n_outputs)    — staticmethod
    forward(x)            — returns (n_outputs,) in [-1, 1]
    reset_state()         — restores W1 and clears the distance-delta state
"""

import numpy as np


MOD_LIMIT = 2.0       # sigmoid range for modulation_scale gene
DIST_SENSOR_IDX = 0   # input channel 0 is `dist` (see simulation.py:get_sensors)


def _sigmoid_squash(v: float, lo: float, hi: float) -> float:
    s = 1.0 / (1.0 + np.exp(-float(np.clip(v, -10.0, 10.0))))
    return lo + s * (hi - lo)


class ModulatedHebbianNetwork:
    N_HEBB_COEFFS = 4   # A, B, C, D — same as HebbianNetwork
    N_EXTRA_GENES = 1   # modulation_scale

    def __init__(self, genome: np.ndarray, n_inputs: int, n_hidden: int, n_outputs: int,
                 replicate_seed: int | None = None):
        del replicate_seed   # initial weights come from genome, no random init
        self.n_inputs  = n_inputs
        self.n_hidden  = n_hidden
        self.n_outputs = n_outputs

        w1_size    = (n_inputs + 1) * n_hidden
        w2_size    = (n_hidden + 1) * n_outputs
        eta_size   = n_hidden
        hebb_size  = n_hidden * self.N_HEBB_COEFFS

        expected = w1_size + w2_size + eta_size + hebb_size + self.N_EXTRA_GENES
        assert len(genome) == expected, (
            f"Genome length {len(genome)} != expected {expected}"
        )

        genome = np.asarray(genome, dtype=np.float32)

        idx = 0
        self.W1 = genome[idx:idx + w1_size].reshape(n_inputs + 1, n_hidden).copy()
        idx += w1_size
        self.W2 = genome[idx:idx + w2_size].reshape(n_hidden + 1, n_outputs).copy()
        idx += w2_size

        eta = genome[idx:idx + eta_size]
        idx += eta_size
        hebb = genome[idx:idx + hebb_size].reshape(self.N_HEBB_COEFFS, n_hidden)
        idx += hebb_size

        mod_gene = float(genome[idx])
        self.modulation_scale = _sigmoid_squash(mod_gene, -MOD_LIMIT, MOD_LIMIT)

        self.eta = np.clip(eta, -0.05, 0.05).astype(np.float32)[np.newaxis, :]
        self.A   = hebb[0].astype(np.float32)[np.newaxis, :]
        self.B   = hebb[1].astype(np.float32)[np.newaxis, :]
        self.C   = hebb[2].astype(np.float32)[np.newaxis, :]
        self.D   = hebb[3].astype(np.float32)[np.newaxis, :]

        self.W_CLIP = 5.0
        self._W1_init = self.W1.copy()
        self._last_dist = None       # set on first forward() call

        # Lesion controls (parallel to HebbianNetwork):
        # - freeze_plasticity stops weight updates entirely
        # - freeze_modulation pins R=1 (plain Hebb), used to test whether the
        #   modulation specifically is what's helping vs the underlying rule
        self.lesion_freeze_plasticity = False
        self.lesion_freeze_modulation = False

    @staticmethod
    def genome_size(n_inputs: int, n_hidden: int, n_outputs: int) -> int:
        w1   = (n_inputs + 1) * n_hidden
        w2   = (n_hidden + 1) * n_outputs
        eta  = n_hidden
        hebb = n_hidden * ModulatedHebbianNetwork.N_HEBB_COEFFS
        return w1 + w2 + eta + hebb + ModulatedHebbianNetwork.N_EXTRA_GENES

    def forward(self, x: np.ndarray) -> np.ndarray:
        x   = np.asarray(x, dtype=np.float32)
        x_b = np.append(x, 1.0)
        h   = np.tanh(x_b @ self.W1)
        h_b = np.append(h, 1.0)
        out = np.tanh(h_b @ self.W2)

        if not self.lesion_freeze_plasticity:
            # Modulation: R(t) = tanh(scale · (last_dist − current_dist)).
            # Sign of `scale` is evolved — predators tend to evolve positive,
            # prey negative, but we don't enforce.
            current_dist = float(x[DIST_SENSOR_IDX])
            if self._last_dist is None or self.lesion_freeze_modulation:
                R = 1.0
            else:
                R = float(np.tanh(
                    self.modulation_scale * (self._last_dist - current_dist)
                ))
            self._last_dist = current_dist

            pre  = x_b[:, np.newaxis]
            post = h[np.newaxis, :]
            dW = R * self.eta * (
                self.A * pre * post
              + self.B * pre
              + self.C * post
              + self.D
            )
            self.W1 = np.clip(self.W1 + dW, -self.W_CLIP, self.W_CLIP)

        return out

    def reset_state(self):
        self.W1 = self._W1_init.copy()
        self._last_dist = None

    # ── Diagnostics ───────────────────────────────────────────────────────────
    def plasticity_magnitude(self) -> float:
        return float(np.linalg.norm(self.W1 - self._W1_init))
