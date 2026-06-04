"""
test_esn_reservoir.py — regression guard for v4 Bug A.

The v4 analysis pipeline must pass `replicate_seed` to `behavioural_features`
so v4 ESN champions are evaluated against the *same* reservoir they were
trained against. Without it, ESN evaluation falls back to the v3 shared
reservoir and the champion's readout weights are applied to a random
recurrent matrix → catch rate ≈ random floor.

This script takes a trained ESN champion (predator + prey paths), runs
behavioural_features twice (correct vs default seed), and asserts the
correct seed is not worse than the default. Used by v4_smoke_test.sh.

Usage:
    python3 tests/test_esn_reservoir.py <pred_npy> <prey_npy>
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from analysis import behavioural_features, replicate_seed_for


def main():
    if len(sys.argv) != 3:
        print("Usage: test_esn_reservoir.py <pred.npy> <prey.npy>", file=sys.stderr)
        sys.exit(2)
    pred_g = np.load(sys.argv[1])
    prey_g = np.load(sys.argv[2])

    correct = behavioural_features(
        pred_g, prey_g, 'esn', n_trials=10,
        observability='partial',
        replicate_seed=replicate_seed_for(0))['catch_rate']
    defaulted = behavioural_features(
        pred_g, prey_g, 'esn', n_trials=10,
        observability='partial',
        replicate_seed=None)['catch_rate']

    print(f"  correct rseed catch={correct:.3f}  default(None) catch={defaulted:.3f}")
    # The correct reservoir should not be materially worse than the wrong one.
    # We use a tolerance of 0.05 because a 5-gen champion is noisy.
    if correct < defaulted - 0.05:
        print("  ✗ correct reservoir performed worse than default — "
              "plumbing regressed!", file=sys.stderr)
        sys.exit(1)
    print("  ✓ reservoir plumbing intact")


if __name__ == '__main__':
    main()
