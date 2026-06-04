"""
feedforward_network.py

Fixed-weight feedforward MLP controller — the critical baseline.

No plasticity. No recurrence. No reservoir. Just an evolved
2-layer perceptron. If the Hebbian and ESN conditions don't
beat this baseline, neither memory mechanism is doing useful
work — which is information the project needs.

A larger hidden layer is used so the total parameter count
sits in the same ballpark as the Hebbian and ESN conditions.

Genome layout (flat float vector):
    [W1 | W2]
      W1 : (n_inputs+1) x n_hidden
      W2 : (n_hidden+1) x n_outputs

Interface (shared with HebbianNetwork, EchoStateNetwork):
    __init__(genome, n_inputs, n_hidden, n_outputs)
    genome_size(n_inputs, n_hidden, n_outputs)  — staticmethod
    forward(x)            — returns (n_outputs,) in [-1, 1]
    reset_state()         — no-op (no internal state)
"""

import numpy as np


class FeedforwardNetwork:
    def __init__(self, genome: np.ndarray, n_inputs: int, n_hidden: int, n_outputs: int,
                 replicate_seed: int | None = None):
        # replicate_seed unused — MLP has no random init. Accepted to keep the
        # controller contract uniform across substrates (see v4_changes.md 1.2).
        del replicate_seed
        self.n_inputs  = n_inputs
        self.n_hidden  = n_hidden
        self.n_outputs = n_outputs

        w1_size = (n_inputs + 1) * n_hidden
        w2_size = (n_hidden + 1) * n_outputs
        expected = w1_size + w2_size
        assert len(genome) == expected, (
            f"Genome length {len(genome)} != expected {expected}"
        )

        genome = np.asarray(genome, dtype=np.float32)
        self.W1 = genome[:w1_size].reshape(n_inputs + 1, n_hidden).copy()
        self.W2 = genome[w1_size:].reshape(n_hidden + 1, n_outputs).copy()

    @staticmethod
    def genome_size(n_inputs: int, n_hidden: int, n_outputs: int) -> int:
        return (n_inputs + 1) * n_hidden + (n_hidden + 1) * n_outputs

    def forward(self, x: np.ndarray) -> np.ndarray:
        x   = np.asarray(x, dtype=np.float32)
        x_b = np.append(x, 1.0)
        h   = np.tanh(x_b @ self.W1)
        h_b = np.append(h, 1.0)
        return np.tanh(h_b @ self.W2)

    def reset_state(self):
        pass
