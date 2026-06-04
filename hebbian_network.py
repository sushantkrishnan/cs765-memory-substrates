"""
hebbian_network.py

Plastic Hebbian controller with per-neuron learning rules.

Each hidden unit j has its own evolved (A_j, B_j, C_j, D_j, η_j).
The same coefficients are tiled across all incoming synapses w_ij,
so the update is:

    Δw_ij = η_j * (A_j * pre_i * post_j
                  + B_j * pre_i
                  + C_j * post_j
                  + D_j)

This is a compromise between per-synapse (very high-dim) and per-layer
(very low-dim) parameterisations — keeps the Hebbian genome size in
the same ballpark as the ESN's W_out for a fair architectural comparison.

Only the INPUT→HIDDEN layer is plastic; HIDDEN→OUTPUT uses fixed
evolved weights.

Genome layout (flat float vector):
    [W1_init | W2 | eta | A | B | C | D]
      W1_init : (n_inputs+1) x n_hidden
      W2      : (n_hidden+1) x n_outputs
      eta     : (n_hidden,)              — per-neuron learning rate
      A,B,C,D : (n_hidden,) each         — per-neuron Hebbian coefficients

Interface (shared with EchoStateNetwork, FeedforwardNetwork):
    __init__(genome, n_inputs, n_hidden, n_outputs)
    genome_size(n_inputs, n_hidden, n_outputs)    — staticmethod
    forward(x)            — returns (n_outputs,) in [-1, 1]
    reset_state()         — restores W1 to its genome-initial value
"""

import numpy as np


class HebbianNetwork:
    N_HEBB_COEFFS = 4  # A, B, C, D

    def __init__(self, genome: np.ndarray, n_inputs: int, n_hidden: int, n_outputs: int,
                 replicate_seed: int | None = None):
        # replicate_seed unused — Hebbian's initial weights come from the genome,
        # not from a random init. Accepted to keep the controller contract
        # uniform across substrates (see v4_changes.md 1.2).
        del replicate_seed
        self.n_inputs  = n_inputs
        self.n_hidden  = n_hidden
        self.n_outputs = n_outputs

        w1_size    = (n_inputs + 1) * n_hidden
        w2_size    = (n_hidden + 1) * n_outputs
        eta_size   = n_hidden                              # per-neuron
        hebb_size  = n_hidden * self.N_HEBB_COEFFS         # per-neuron

        expected = w1_size + w2_size + eta_size + hebb_size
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

        # Per-neuron coefficients — broadcast to (1, n_hidden) so they
        # multiply along the synapse axis when applied in forward().
        self.eta = np.clip(eta, -0.05, 0.05).astype(np.float32)[np.newaxis, :]
        self.A   = hebb[0].astype(np.float32)[np.newaxis, :]
        self.B   = hebb[1].astype(np.float32)[np.newaxis, :]
        self.C   = hebb[2].astype(np.float32)[np.newaxis, :]
        self.D   = hebb[3].astype(np.float32)[np.newaxis, :]

        self.W_CLIP = 5.0

        # Pristine copy for trial reset
        self._W1_init = self.W1.copy()

        # Lesion control (off by default). When True, plasticity is suppressed
        # — W1 stays at its initial value throughout the trial. Used by the
        # post-hoc lesion analysis to check whether evolved plasticity is
        # actually being exploited.
        self.lesion_freeze_plasticity = False

    @staticmethod
    def genome_size(n_inputs: int, n_hidden: int, n_outputs: int) -> int:
        w1   = (n_inputs + 1) * n_hidden
        w2   = (n_hidden + 1) * n_outputs
        eta  = n_hidden
        hebb = n_hidden * HebbianNetwork.N_HEBB_COEFFS
        return w1 + w2 + eta + hebb

    def forward(self, x: np.ndarray) -> np.ndarray:
        x   = np.asarray(x, dtype=np.float32)
        x_b = np.append(x, 1.0)                          # (n_inputs+1,)

        h   = np.tanh(x_b @ self.W1)                     # (n_hidden,)
        h_b = np.append(h, 1.0)                          # (n_hidden+1,)
        out = np.tanh(h_b @ self.W2)                     # (n_outputs,)

        if not self.lesion_freeze_plasticity:
            pre  = x_b[:, np.newaxis]                    # (n_inputs+1, 1)
            post = h[np.newaxis, :]                      # (1, n_hidden)
            # Per-neuron coefs (1, n_hidden) broadcast across the pre axis.
            dW = self.eta * (
                self.A * pre * post
              + self.B * pre
              + self.C * post
              + self.D
            )
            self.W1 = np.clip(self.W1 + dW, -self.W_CLIP, self.W_CLIP)

        return out

    def reset_state(self):
        """Restore W1 to its genome-initial value (call between trials)."""
        self.W1 = self._W1_init.copy()

    # ── Diagnostics for post-hoc analysis ─────────────────────────────────
    def plasticity_magnitude(self) -> float:
        """Current |W1 - W1_init| Frobenius norm — used as a per-step
        plasticity-utilization probe in the analysis pipeline."""
        return float(np.linalg.norm(self.W1 - self._W1_init))
