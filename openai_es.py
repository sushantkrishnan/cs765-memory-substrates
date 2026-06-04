"""
openai_es.py

OpenAI-ES (Salimans et al. 2017) — a natural-gradient evolution strategy that
serves as a second optimizer alongside CMA-ES.

Why a second optimizer (v3 critique #4):
    In v2 we attributed Hebbian's high inter-replicate variance ("disengagement
    outliers") to plasticity destabilising the coevolutionary process. But CMA-ES
    is itself unusually sensitive to noisy fitness signals — its covariance
    updates assume reasonably consistent rankings. So the variance pattern we
    blamed on the substrate might just be CMA-ES misbehaving with noisy fitness.
    Running the same experiment with a second optimizer disambiguates: if the
    Hebbian variance shows up under both CMA-ES and OpenAI-ES, it's substrate;
    if it shows up only under CMA-ES, it's optimizer.

OpenAI-ES is a good second choice because:
    1. It does NOT estimate a covariance matrix — uses a fixed isotropic
       Gaussian, so it's much less brittle under noisy ranks.
    2. It uses antithetic sampling (mirrored pairs) and rank-shaped utilities,
       both of which de-noise gradient estimates.
    3. It's simple enough that a from-scratch implementation is tractable and
       auditable — no extra dependency.

Interface mimics DEAP's cma.Strategy:
    strat = OpenAIESStrategy(centroid=[0.0]*N, sigma=0.5, lambda_=50)
    pop   = strat.generate(IndividualClass)   # returns list of IndividualClass
    # ... evaluate pop, populate ind.fitness.values ...
    strat.update(pop)                          # gradient step + (optional) σ decay
"""

import numpy as np


class OpenAIESStrategy:
    """OpenAI-ES with antithetic sampling and rank-based utilities.

    This is a deliberately minimal implementation — no learning-rate schedule,
    no Adam, no virtual-batch-norm — because the comparison we care about is
    "less-fancy gradient ES" vs "CMA-ES" rather than "best-tuned RL ES".
    """

    def __init__(self, centroid, sigma=0.5, lambda_=50,
                 learning_rate=0.05, sigma_decay=0.999, sigma_floor=0.05,
                 antithetic=True, seed=None):
        self.theta = np.array(centroid, dtype=np.float32)
        self.n     = len(self.theta)
        self.sigma = float(sigma)
        self.lambda_ = int(lambda_)
        self.lr    = float(learning_rate)
        self.sigma_decay = float(sigma_decay)
        self.sigma_floor = float(sigma_floor)
        self.antithetic  = antithetic
        if self.antithetic and (self.lambda_ % 2 != 0):
            raise ValueError(
                f"antithetic sampling requires even lambda_, got {self.lambda_}")
        self._rng     = np.random.default_rng(seed)
        self._last_noise = None   # (lambda_, n) — saved so update() can reuse

    # ── DEAP-compatible interface ─────────────────────────────────────────────

    def generate(self, ind_init):
        """Sample a population. `ind_init(seq)` builds an individual from a
        Python list (DEAP creator-style)."""
        if self.antithetic:
            half = self.lambda_ // 2
            eps  = self._rng.standard_normal(size=(half, self.n)).astype(np.float32)
            noise = np.concatenate([eps, -eps], axis=0)
        else:
            noise = self._rng.standard_normal(
                size=(self.lambda_, self.n)).astype(np.float32)

        self._last_noise = noise
        genomes = self.theta[np.newaxis, :] + self.sigma * noise
        return [ind_init(list(map(float, g))) for g in genomes]

    def update(self, population):
        """Apply the natural-gradient step from the evaluated population."""
        if self._last_noise is None:
            raise RuntimeError("update() called before generate()")

        fits = np.array(
            [ind.fitness.values[0] for ind in population], dtype=np.float32)

        # Rank-based utility weights (Salimans 2017): centred linear ranking.
        # Top-ranked individual gets the largest positive weight, bottom the
        # smallest negative. Robust to fitness outliers / scale changes.
        order = np.argsort(-fits)                              # best first
        utilities = np.zeros(self.lambda_, dtype=np.float32)
        for rank, idx in enumerate(order):
            utilities[idx] = float(rank)
        utilities = (utilities.max() - utilities) / (utilities.max() + 1e-12)
        utilities -= utilities.mean()                           # zero-mean

        # Natural-gradient step: g = (1 / (λ σ)) Σ u_i ε_i
        grad = (utilities[:, np.newaxis] * self._last_noise).sum(axis=0)
        grad /= (self.lambda_ * self.sigma + 1e-12)

        self.theta = self.theta + self.lr * grad
        self.sigma = max(self.sigma * self.sigma_decay, self.sigma_floor)
        self._last_noise = None


def build_strategy(name: str, centroid, sigma, lambda_, seed=None):
    """Optimizer factory used by evolution_gym.py."""
    name = name.lower()
    if name == 'cma':
        from deap import cma                                   # lazy import
        return cma.Strategy(centroid=centroid, sigma=sigma, lambda_=lambda_)
    if name == 'openai-es':
        return OpenAIESStrategy(
            centroid=centroid, sigma=sigma, lambda_=lambda_, seed=seed)
    raise ValueError(
        f"Unknown optimizer '{name}'. Choose from: cma, openai-es")
