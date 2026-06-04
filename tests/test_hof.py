"""
Regression tests for evolution_gym.HallOfFame.

Prior to 2026-05-31 the HoF was buggy: `update()` replaced `_items` with the
current generation's elites only, so the "hall of fame" was actually
"top-k of latest gen" — losing every strong historical opponent each round.
This file locks the §15 fix in place so future refactors can't reintroduce
the same regression.

Run directly:
    python3 tests/test_hof.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from evolution_gym import HallOfFame


# ── Minimal DEAP-style individual mock ────────────────────────────────────────
class _Fitness:
    def __init__(self, value: float):
        self._values = (float(value),)
    @property
    def valid(self) -> bool:
        return True
    @property
    def values(self):
        return self._values


class FakeIndividual(list):
    """Mimics a DEAP individual: list-like, has .fitness.values[0]."""
    def __init__(self, genome, fitness: float):
        super().__init__(genome)
        self.fitness = _Fitness(fitness)


def _gen(genome_value: float, fitness: float, dim: int = 8) -> FakeIndividual:
    return FakeIndividual([float(genome_value)] * dim, fitness)


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_growth_then_cap():
    """HoF size grows up to maxsize, then plateaus — does not shrink."""
    hof = HallOfFame(maxsize=5)
    assert len(hof) == 0

    hof.update([_gen(1.0, 0.1), _gen(2.0, 0.2)])
    assert len(hof) == 2, "first update should add 2 items"

    hof.update([_gen(3.0, 0.3), _gen(4.0, 0.4), _gen(5.0, 0.5)])
    assert len(hof) == 5, "second update should fill the cap"

    hof.update([_gen(6.0, 0.6), _gen(7.0, 0.7), _gen(8.0, 0.8)])
    assert len(hof) == 5, "third update should respect cap"
    print("  ✓ test_growth_then_cap")


def test_old_strong_survives_new_weak():
    """The headline regression — old strong opponents must NOT be displaced
    by a generation of weaker individuals. The pre-fix HoF would have."""
    hof = HallOfFame(maxsize=3)
    # Gen 0: very strong opponents
    strong = [_gen(0.0, 0.9), _gen(0.1, 0.85), _gen(0.2, 0.8)]
    hof.update(strong)
    assert len(hof) == 3
    items_after_gen0 = [list(g) for g in hof._items]

    # Gen 1: many weak opponents
    weak = [_gen(1.0, 0.1) for _ in range(10)]
    hof.update(weak)

    # All three original strong opponents must still be in the archive
    items_after_gen1 = [list(g) for g in hof._items]
    for orig in items_after_gen0:
        assert orig in items_after_gen1, \
            f"Strong opponent {orig[0]} was displaced by weaker generation — HoF regression!"
    print("  ✓ test_old_strong_survives_new_weak")


def test_archive_is_historical_not_per_gen():
    """If gen 0 has uniformly strong opponents and gen 1 has uniformly weak,
    the HoF should reflect the historical maxima — i.e., look like gen 0."""
    hof = HallOfFame(maxsize=4)
    hof.update([_gen(i + 10, 0.9 - 0.01 * i) for i in range(8)])
    fits_gen0 = sorted(hof._fits, reverse=True)

    hof.update([_gen(i + 100, 0.2 - 0.01 * i) for i in range(8)])
    fits_gen1 = sorted(hof._fits, reverse=True)

    assert fits_gen0 == fits_gen1, \
        f"HoF fitnesses changed under purely-weaker gen: {fits_gen0} vs {fits_gen1}"
    print("  ✓ test_archive_is_historical_not_per_gen")


def test_top_k_ordering():
    """The maxsize items kept must be the top-k by historical fitness, regardless
    of which generation each came from."""
    hof = HallOfFame(maxsize=3)
    hof.update([_gen(1, 0.5), _gen(2, 0.4), _gen(3, 0.3)])
    hof.update([_gen(4, 0.45), _gen(5, 0.35)])
    # Top 3 historically: 0.5, 0.45, 0.4
    assert sorted(hof._fits, reverse=True) == [0.5, 0.45, 0.4]
    print("  ✓ test_top_k_ordering")


def test_sample_does_not_exceed_archive():
    """sample(k) must not raise when k > len(archive)."""
    hof = HallOfFame(maxsize=10)
    hof.update([_gen(1, 0.5), _gen(2, 0.4)])
    items = hof.sample(5)
    assert 0 < len(items) <= 2
    print("  ✓ test_sample_does_not_exceed_archive")


def main():
    tests = [
        test_growth_then_cap,
        test_old_strong_survives_new_weak,
        test_archive_is_historical_not_per_gen,
        test_top_k_ordering,
        test_sample_does_not_exceed_archive,
    ]
    print(f"Running {len(tests)} HoF regression tests...")
    for t in tests:
        t()
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == '__main__':
    main()
