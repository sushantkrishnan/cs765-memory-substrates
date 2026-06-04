#!/usr/bin/env bash
#
# v4_smoke_test.sh — fast end-to-end smoke test
#
# Runs all controllers x 5 gens x 10 pop and asserts non-zero champion fitness.
# Catches OES-style "never escapes random floor" failures in seconds rather
# than after a 40-minute training sweep.
#
# Also exercises the v4 plumbing: fitness shaping, per-replicate ESN reservoir,
# HoF, and the analysis pipeline post-hoc. Each sub-test should take ~10 s.
#
# Usage:
#     bash v4_smoke_test.sh
#
# Exit 0 = all good. Exit non-zero = something regressed; do not start a sweep.

set -euo pipefail

cd "$(dirname "$0")"
ROOT="./results_smoke"
rm -rf "$ROOT"

CONTROLLERS=("hebbian" "mod_hebbian" "esn" "mlp")
FAILED=()

echo "==> Phase A: HoF unit tests"
python3 tests/test_hof.py

echo ""
echo "==> Phase B: 5-gen training smoke test (each controller)"
for c in "${CONTROLLERS[@]}"; do
    echo "  ► training $c ..."
    python3 evolution_gym.py --controller "$c" \
        --generations 5 --pop 10 --workers 2 \
        --replicate 0 --observability partial \
        --results-root "$ROOT" > "$ROOT.${c}.log" 2>&1 || {
        echo "  ✗ $c training crashed — see $ROOT.${c}.log"
        FAILED+=("$c-train")
        continue
    }

    # Assert the champion fitness is non-zero. A random-floor result would mean
    # the controller never produced a usable predator policy — that's the
    # OES-style failure mode we want to catch before a full sweep.
    BEST=$(python3 - "$ROOT/${c}_partial_rep0/fitness_log.npy" <<'PY'
import numpy as np, sys
log = np.load(sys.argv[1])
print(f"{float(log[:, 0].max()):.4f}")
PY
)
    echo "  ► $c best predator fitness: $BEST"
    # Threshold deliberately permissive — 5 gens, 10 pop is not enough to
    # converge; we just want "above random floor" (~0.02) and "above the
    # near-miss shaping floor at α=0.3" (~0.05–0.10 for a non-learner).
    python3 - "$BEST" <<'PY'
import sys
v = float(sys.argv[1])
if v < 0.05:
    print(f"  ✗ fitness {v:.4f} too low — controller never escaped floor")
    sys.exit(1)
PY
done

echo ""
echo "==> Phase C: v3-compat reproduction (PP_V4_FITNESS_SHAPING=0)"
PP_V4_FITNESS_SHAPING=0 PP_V4_ESN_RESEED=0 python3 evolution_gym.py \
    --controller mlp --generations 3 --pop 8 --workers 2 \
    --replicate 0 --observability partial \
    --results-root "$ROOT/v3compat" > "$ROOT/v3compat.log" 2>&1 || {
    echo "  ✗ v3-compat mode crashed"
    FAILED+=("v3-compat")
}

echo ""
echo "==> Phase D: ESN reservoir-seed regression test"
# The catastrophic v4 analysis bug (Bug A in the §audit) was that analysis.py
# evaluated ESN champions on the wrong reservoir. We catch it by training a
# quick ESN, then verifying that analysis with the *correct* replicate seed
# gives a higher catch rate than analysis with the wrong seed.
if ! python3 tests/test_esn_reservoir.py \
        "$ROOT/esn_partial_rep0/pred_champion.npy" \
        "$ROOT/esn_partial_rep0/prey_champion.npy"; then
    echo "  ✗ ESN reservoir-seed regression — plumbing is broken"
    FAILED+=("esn-reservoir")
fi

echo ""
if [[ ${#FAILED[@]} -eq 0 ]]; then
    echo "✓ smoke test passed (HoF + all controllers above floor + ESN reservoir + v3-compat OK)"
    rm -rf "$ROOT" "$ROOT.hebbian.log" "$ROOT.mod_hebbian.log" "$ROOT.esn.log" "$ROOT.mlp.log"
    exit 0
else
    echo "✗ smoke test failed in: ${FAILED[*]}"
    echo "  artefacts retained in $ROOT for debugging"
    exit 1
fi
