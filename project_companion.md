# Project Companion — Memory Substrates in Predator–Prey Co-evolution

A comprehensive brief for teammates. Pairs with `presentation_v2.md`. Read this once and you should be able to defend any slide, answer any reasonable Q&A question, and know which file to open to verify a claim.

---

## TL;DR (one paragraph)

We co-evolved a predator and a prey under three different neural-controller substrates — **Hebbian** plasticity, **echo-state networks (ESN)**, and a memoryless **MLP** baseline — in a 2D arena with stamina, obstacles, and partial observability. The question: *does the kind of memory select for different bodies and behaviours?* At **n=20 partial replicates** (the talk's headline grid), the answer splits: **morphology is null** (PERMANOVA BH=0.54, variance ratio collapsed from 0.20 at n=10 → 0.04 at n=20), but **behaviour is significantly different** (PERMANOVA BH=0.001, pseudo-F=12.86, VR=0.45) — **the substrates share bodies but hunt differently.** Four follow-up experiments explain *what* differs and *why* it doesn't show up morphologically: (1) **lesion** tests prove memory is causally load-bearing — freezing Hebbian plasticity or scrambling ESN state collapses the predator to the random-genome floor. (2) **Opponent-identity** tests show the memory is *opponent-agnostic* — swapping the prey's controller mid-trial does not disrupt the predator (Δ ∈ [−0.02, +0.04]). (3) **Kinematic features** reveal that ESN evolves a distinct evasion style — fast directional darting with high turn rate and high path straightness — and **pairwise Mann-Whitney U on path straightness clears 3-test BH correction** (ESN vs Hebbian p=0.005, ESN vs MLP p=0.028). (4) **Hebbian inter-replicate variance** is a substrate-level finding: plasticity destabilises coevolutionary dynamics — at n=20, ~10/20 Hebbian runs disengage (CI [0.40, 0.58] vs MLP [0.71, 0.83]). One additional surprise: **MLP wins partial mode** (catch 0.77 vs ESN 0.75 vs Hebbian 0.49), falsifying the proposal's prediction that MLP would fall behind. The synthesis: *evolution will not differentiate substrates on a capability the environment never tests. We built a harder arena, not a different problem — and memory in this task is a crutch the controllers depend on, not a capability they need to compete.*

---

## 1. The question and why it matters

### The biology that motivates the question
Predator–prey arms races are the canonical example of coevolution. They shape *bodies* (gazelle speed vs cheetah burst, owl talons vs mouse erratic dashes) **and** *brains* (attention, working memory, prediction). The **embodied-cognition thesis** holds that body and brain co-evolve as one cognitive system, not as separable modules. If that's true, the *kind* of brain — specifically, the kind of memory mechanism — should plausibly select for different bodies.

### Three substrates, one fair fight
We picked three controllers that look interchangeable in textbooks but commit to fundamentally different things mechanically:

- **Hebbian network** (Hebb, 1949). Per-neuron plasticity rules with parameters (A, B, C, D, η) that modify weights *during the episode*. Adaptive on a within-lifetime timescale.
- **Echo state network** (Jaeger, 2001). Fixed sparse recurrent reservoir; only the linear readout is evolved. Recurrent state carries information through time without weight changes.
- **Feedforward MLP** (control). No plasticity, no recurrence. Memoryless.

The MLP is the decisive control. With it, we can decompose the question:

- *Does memory matter at all?* (Hebbian or ESN > MLP under partial observability?)
- *Does the **kind** of memory matter?* (Hebbian vs ESN cluster differently in trait/behaviour space?)

### What the proposal originally asked
The preliminary report was framed as a *two-way* Hebbian-vs-ESN comparison. We added MLP, partial observability, the lesion suite, and the balance machinery later as the study scope crystallised. The original "Mann–Whitney U + effect sizes on final-generation fitness" framing has been replaced by a three-way PERMANOVA omnibus — we should still report MWU on final-gen fitness in the final write-up since the proposal promised it, but the omnibus + post-hoc structure is more rigorous.

---

## 2. Predictions

Each prediction has a falsifiable observable so the headline null has something concrete to disagree with:

| Controller | Prediction | Observable |
|---|---|---|
| Hebbian | Individually flexible — *higher within-replicate behavioural variance* | std of per-trial catch outcomes; behavioural trajectory diversity |
| ESN | Stereotyped but **energetically consistent** — low exertion, hard sustained turning | mean prey exertion; realised turn rate; path straightness |
| MLP | Ceiling-limited under partial observability — *should fall behind* | catch rate; lesion-like collapse in partial mode |

---

## 3. System architecture

### 3.1 Arena (`simulation.py`)
2D continuous square arena, `ARENA = 400` units, no wraparound (walls bounce the angle). Three circular obstacles at `(200, 200, r=46)`, `(110, 300, r=34)`, `(300, 110, r=34)`. Obstacles both block movement (positions resolved out of circles) and, in partial mode, block line-of-sight for sensing. The two agents — a predator and a prey — spawn at opposite corners (`predator (50, 180)`, `prey (220, 350)`, random within those rectangles, resampled until clear of cover). The trial runs for up to `TRIAL_STEPS = 300` ticks or until the predator gets within `CATCH_DIST * catch_radius` of the prey.

### 3.2 Morphology — the body genome
Every controller's genome is prefixed by **5 body genes**, sigmoid-squashed to the trait ranges:

| Gene | Range | Meaning |
|---|---|---|
| `speed_mult` | [0.4, 2.0] | top-speed multiplier |
| `turn_mult`  | [0.3, 2.5] | turn-rate multiplier |
| `sensor_range` | [0.3, 1.8] | scales how far the agent's distance sensor reaches |
| `body_size` | [0.5, 1.8] | bigger ⇒ tankier, but penalises realised speed and turn |
| `catch_radius` | [0.5, 1.5] | predator's effective grab distance (capped to prevent free wins) |

A **body-size penalty** scales `effective_speed = speed * (1/size)^0.6` and `effective_turn = turn * (1/size)^0.4`. So body size is a real tradeoff, not a free buff.

### 3.3 Genome layout
A full genome is a flat `float32` vector:
```
[ 5 body genes | controller network genes ]
```
The controller-specific portion is sized so the *total* genome dimensionality is comparable across substrates — the CMA-ES is solving a similarly-sized search problem for everyone:

| Controller | Hidden size | Network genes | Full genome |
|---|---|---|---|
| Hebbian | 10 | 142 | 147 |
| ESN | 100 (reservoir) | 215 | 220 |
| MLP | 16 | 146 | 151 |

These sizes shift if `N_INPUTS` (currently 7) changes — every controller's input layer scales with it. Don't normalise the hidden sizes; the deliberately unequal hidden sizes are what make total dimensionality fair.

### 3.4 The controller contract (`simulation.py`)
Three architectures, **one duck-typed interface**, no base class:

```python
class HebbianNetwork:
    def __init__(self, genome, n_in, n_hid, n_out): ...
    def forward(self, x) -> np.ndarray: ...          # (n_out,) in [-1, 1]
    def reset_state(self): ...                       # between trials
    @staticmethod
    def genome_size(n_in, n_hid, n_out) -> int: ...
```
Controllers are registered in `CONTROLLER_REGISTRY = {name: (class, hidden_size)}`. To add a controller: implement the contract, register it, pick a hidden size so total genome dimensionality lands near the others. Everything else — the arena, the evolution loop, the analysis — is controller-agnostic.

### 3.5 Sensors (7-dim observation)
The controller receives:
```
[ dist, sin(bearing), cos(bearing), NS_wall, EW_wall, own_speed, stamina ]
```
- `dist`, `bearing` → opponent location in agent-relative frame
- wall proximities → boundary avoidance
- own speed → kinematic state
- stamina → energy reserve (7th sensor; load-bearing for pacing)

In **partial observability**, sensors 0–2 are *occluded* when the opponent is beyond `0.30 × ARENA × sensor_range` *or* when an obstacle blocks the line of sight (`segment_blocked()`). Occluded readings saturate: `dist=1.0`, `sin_b=cos_b=0`. The controller has to *remember* the last-seen bearing — this is where memory pays.

In **full** observability, the opponent is always sensed (X-ray vision). The *only* added difficulty in partial mode is the memory demand. This is deliberate: it isolates the "does memory matter" axis.

### 3.6 Balance mechanisms (why catch rate isn't pegged at 1.0)
A walled arena with symmetric top speed makes the predator catch the prey almost every time, which saturates the fitness signal and starves the prey of a gradient (**coevolutionary disengagement**). Several constants in `simulation.py` — all env-var-overridable so multiprocessing workers stay consistent during sweeps — counter this:

| Mechanism | Env var | Effect |
|---|---|---|
| `PRED_SPEED_FACTOR = 0.9` | `PP_PRED_SPEED_FACTOR` | scales predator max speed below prey's — escape is physically reachable. **Dominant lever.** |
| `STAMINA_DEPLETE / RECOVER / FLOOR` | `PP_STAMINA_*` | finite reserve that drains with sprinting, refills at rest, throttles to `FLOOR` (0.45) of nominal when empty. Removes the "sprint forever" dynamic. |
| `OBSTACLES` + `CATCH_RADIUS_MAX = 1.5` | `PP_CATCH_RADIUS_MAX` | obstacles provide cover (movement + LOS); catch-radius cap stops the predator evolving a free oversized grab zone. |

The balance is **bistable near the transition** — small changes in `PRED_SPEED_FACTOR` flip dominance — so don't assume a fixed value transfers across env changes. Re-tune via short sweeps.

### 3.7 Realised dynamics (corrected from the proposal)
The evolved predator is *faster*, not the prey: it maxes out at `speed_mult ≈ 2.0` (realised ≈ 5.40 px/step including the 0.9 handicap), while the prey settles to `speed_mult ≈ 1.1` (realised ≈ 3.30). The prey's strategy is **slow tight circling**: lower speed but 2–8× the predator's per-step turning, low path straightness, and low exertion (paces to conserve stamina). The predator is a fast near-straight-line interceptor — see §5.4 below for what this implies.

---

## 4. The evolution loop (`evolution_gym.py`)

### 4.1 Algorithm
**CMA-ES** (DEAP), σ₀ = 0.5, population 50, 200 generations. **Separate predator and prey strategies**, each with their own CMA distribution. Each generation:

1. Sample new predator candidates from the predator CMA.
2. Sample new prey candidates from the prey CMA.
3. Build an opponent pool (current population + a **hall-of-fame** archive of strong past opponents, à la Rosin & Belew 1997).
4. Evaluate each predator vs a sample from the opponent pool; same for prey.
5. Update each CMA distribution from its evaluated population.

Hall-of-fame prevents disengagement-by-forgetting: a prey that evolves around the *current* predator generation still has to handle older opponents. Without HoF, the populations chase each other's blind spots in cycles.

### 4.2 Paired seeds — the load-bearing protocol
`seed = 1000 + replicate` unless `--seed` overrides. **Replicate k uses the same seed across all controllers.** This is what enables paired statistical tests in `analysis.py` — replicate 0's Hebbian, ESN, and MLP runs all start from the same initial body distribution and the same spawn-position RNG stream, so cross-controller comparisons aren't contaminated by initial-condition noise. Don't break this coupling.

### 4.3 Multiprocessing — the spawn requirement
The pool uses `multiprocessing.spawn` (default on macOS, required for clean isolation). Every spawned worker re-imports the module, so DEAP's `creator.create(...)` calls **sit at module level behind `hasattr` guards** specifically to survive the re-import. `_eval_worker` is top-level (picklable) and constructs its own `PredatorPreyEnv`. If you move the DEAP setup into a function or make the worker a closure, training will crash on workers with `KeyError`.

### 4.4 Two parallel simulation paths
Fitness gets computed via **two independent implementations** of the same physics. Both must be kept in sync or training and analysis silently diverge:

1. **`simulation.run_trial` / `evaluate_against_set`** — used by `analysis.py` and (in practice) by the evolution loop's `_eval_worker`. The kinematics live in `Agent.step`.
2. **`predator_prey_env.PredatorPreyEnv` (Gymnasium wrapper)** — used by the RL-style code path (if/when we wire PPO in). `_apply_action` duplicates the wheel/turn/wall-bounce math, the predator speed handicap, stamina, and obstacle collisions. The catch-distance check duplicates `Agent.effective_catch_dist`.

If you change arena physics, sensor encoding, stamina, or obstacles, change it in **both** `Agent.step`/`get_sensors` **and** the corresponding `PredatorPreyEnv` methods.

### 4.5 What each run produces
Each replicate writes `results/<controller>(_partial)?_rep<N>/`:
- `pred_champion.npy`, `prey_champion.npy` — best genomes
- `fitness_log.npy` — `(n_gen, 2)` shape `(pred_mean, prey_mean)`
- `time_log.npy` — seconds per generation
- `config.txt` — run config
- `results.png`, `creatures/` — plots and creature cards
- `tb/` — TensorBoard event files

Time budget: ~20 min/run on an M4 Pro; full 3×2×5 grid ~10 h.

---

## 5. The analysis pipeline (`analysis.py` + `make_extras.py`)

The pipeline reads champion `.npy` files plus `config.txt` and runs eight discrete experiments. Outputs go to `results/analysis/<observability>/`.

### 5.1 Trait PERMANOVA — the headline test
For each role, we collect a 5-dim trait vector per champion (the body genes, expanded through `parse_body_genes` + `apply_body_constraints`). Then **PERMANOVA on squared Euclidean distances** with `n_perm = 999` permutations, BH-corrected across the test family. The accompanying **variance ratio** `trace(B)/trace(W)` is the effect size — the README's "non-trivial" threshold is > 0.5.

We also do PERMANOVA on a 3-dim *behavioural* vector (catch rate, time-to-catch, mean separation) — for completeness. **Prey behaviour is omitted from the test family** because it's a deterministic reflection of predator behaviour (catch_rate → 1−catch_rate, other features shared), so including it would double-count and inflate the FDR denominator.

**Result (partial, BH-corrected) at n=20:**

| Test | n=5 *p* (BH) | n=10 *p* (BH) | **n=20 *p* (BH)** | n=20 variance ratio |
|---|---|---|---|---|
| Predator morphology | 0.121 | 0.054 | **0.540** | **0.04** (collapsed) |
| Prey morphology | 1.000 | 1.000 | 1.000 | 0.01 |
| **Behaviour (3 features)** | 0.339 | 0.010 | **0.001** ✓ | **0.45** (just shy of README's 0.5 threshold) |

**Same bodies, different hunters.** Morphology is solidly null — the variance ratio *shrank* with N (0.27 → 0.20 → 0.04), the classic small-sample-noise signature, indicating the true effect is approximately zero. The marginal n=10 morphology PERMANOVA (BH=0.054) **did not replicate** at n=20. Behaviour, in contrast, *grew* in effect size: pseudo-F tripled (4.11 → 12.86), variance ratio rose to 0.45. Full mode is even more saturated (all VRs < 0.08, all BH-adjusted p ≥ 0.38).

Compelling visualisation: **PCA panels with 95% covariance ellipses** (`trait_pca_pred.png` / `trait_pca_prey.png`) show the morphology groups overlapping by eye.

### 5.2 Random-genome floor
For each controller condition, we play an untrained predator (genome ~ 0.5·N(0, 1)) against every prey champion for 30 trials. This is the absolute baseline: any architecture-evolved catch rate must beat this floor to claim the controller is doing useful work. *Partial-mode floors are ~0.00–0.03; the evolved predators clear it by 0.6–0.8.*

### 5.3 Lesion analysis — does memory matter?
For each (Hebbian, ESN) champion, we run an `intact` version vs a `lesion` version:
- **Hebbian lesion:** `lesion_freeze_plasticity = True` → weights stop updating after the trial starts. Kills within-episode learning.
- **ESN lesion:** `lesion_scramble_state = True` → reservoir state is randomized every step. Kills temporal memory.

(MLP has nothing to lesion.) The lesion mechanism is **duck-typed**: `analysis.lesion_eval` just sets these flags on the controller object; nothing in the analysis pipeline knows what they do. A new memory-bearing controller should expose an analogous flag to participate.

**Result (partial, n=20):** Hebbian Δ = +0.44 (intact 0.49 → lesioned 0.05), ESN Δ = +0.71 (intact 0.75 → lesioned 0.04). The lesioned predator collapses to **~0.04–0.05** catch rate — *indistinguishable from the random-genome floor (0.01–0.02)*. The third bar in `lesion_results.png` shows this visually. **Memory is causally load-bearing — evolution found and exploited it.** Important nuance: because MLP (no memory) catches at 0.77 with no lesion, this proves "the memory-bearing controllers *use* their memory," not "memory is *necessary* to compete in this task." Memory is a *crutch* the substrate becomes dependent on, not a capability advantage.

### 5.4 Opponent-identity test (`make_extras.py` drives `opponent_identity_test`)
This is the most novel finding and the one that *explains* the null.

For each champion pair, we play two conditions:
- **`no_swap`** — the predator faces its co-evolved prey, full episode.
- **`swapped`** — at `TRIAL_STEPS / 2` (step 150 of 300), we **replace the prey's controller network in place** with a different replicate's prey network. The prey *body* (position, heading, speed, stamina) is preserved.

The logic: if the predator's memory were used to *model this specific opponent's policy*, a mid-trial swap should be confusing. **Δ ≈ 0 means the memory is opponent-agnostic.**

**Result (partial, n=20):** controller-averaged Δs are Hebbian −0.020, ESN +0.038, MLP −0.013 — all within ±0.04 of zero. Per-replicate Δs are noisy (range −0.36 to +0.19) but the means are flat. Robust across n=5, n=10, n=20.

**Interpretation:** the evolved memory does **occlusion-bridging**, not opponent-modelling. It holds *"last-seen bearing → keep going that way, sweep when hidden."* A short-term, opponent-agnostic state estimator. All three substrates solve that equally well — and Hebbian's plasticity is never demanded.

This is *why* the substrates share morphology: the task only rewards a capability all three solve trivially. (The behavioural PERMANOVA's positive result lives in *how* each substrate solves it — see §5.7.)

### 5.5 Cross-architecture round-robin tournament
Every predator champion (controller A) plays every prey champion (controller B) for 10 trials. Produces a 3×3 catch-rate heatmap. **Home advantage** = (catch vs own-arch prey) − (mean catch vs other-arch prey).

**Result (partial, n=20):** home advantages are tiny (all |Δ| ≤ 0.005, all slightly positive). Strategies generalise across opponent type — consistent with the opponent-identity finding (predators don't specialise to the opponent they trained against). Mean cross-arch catch rates: ESN predator 0.69, Hebbian predator 0.47, MLP predator 0.73 — MLP predators are the strongest hunters across architectures, Hebbian predators the weakest.

### 5.6 Body-vs-controller swap (`swap_analysis`)
Per (controller, replicate), evaluate three predator variants vs the co-evolved prey:
- `intact`: champion body + champion controller
- `random_body`: random body + champion controller
- `random_controller`: champion body + random network genes

The drop tells you which component is doing the work. **Result (partial, n=20):** randomising the *controller* hurts more than randomising the *body* for all three architectures (Hebbian Δctrl 0.45 / Δbody 0.32; ESN 0.68 / 0.57; MLP 0.69 / 0.55). **The brain does more work than the body in this task.** This is the cleanest evidence we have *against* the strong embodied-cognition thesis for this particular arena.

### 5.7 Kinematic features (added in `make_extras.py`)
The behavioural feature vector (catch rate, time-to-catch, separation) is too coarse to surface substrate differences. Kinematic features computed from prey trajectories are sharper:

- **Exertion** = mean `|speed| / max_speed` per step.
- **Realised turn rate** = mean `|Δangle|` per step (angles wrapped to [−π, π]).
- **Turn autocorrelation** = Pearson r between consecutive Δangle samples. *High (≈1) = smooth predictable arcs; low/negative = protean reversals.*
- **Path straightness** = `|final − start| / total path length`.

**Result (partial, n=20 means ± std):**

| Controller | Exertion | Turn rate | Turn autocorr | Path straightness |
|---|---|---|---|---|
| **ESN** | **0.24 ± 0.16** | **0.19 ± 0.13** | 0.78 ± 0.13 | **0.49 ± 0.18** |
| Hebbian | 0.34 ± 0.11 | 0.10 ± 0.09 | 0.74 ± 0.30 | 0.32 ± 0.17 |
| MLP | 0.29 ± 0.12 | 0.12 ± 0.09 | 0.77 ± 0.16 | 0.36 ± 0.14 |

**Pairwise Mann-Whitney U (3-test BH-corrected):**

| Feature | ESN vs Heb | ESN vs MLP | Heb vs MLP |
|---|---|---|---|
| Exertion | p=0.19 | p=0.51 | p=0.13 |
| Turn rate | p=0.020 | p=0.13 | p=0.33 |
| **Path straightness** | **p=0.005** ✓ | **p=0.028** ✓ | p=0.42 |

**Path straightness is the formally-significant substrate difference** (both ESN comparisons survive 3-test BH at α=0.05).

**Reframing — important correction.** The proposal's original prediction was that ESN would be "energetically consistent" and "tight-circling." The first half (low exertion) is directionally right but doesn't clear pairwise FDR. The "tight-circling" framing is **wrong**: tight circling would mean low straightness + high turn rate, but ESN actually shows *high turn rate **and** high straightness*. The accurate description is **high-frequency micro-steering with directional commitment — fast darting along a chosen escape line, not curving in place**.

### 5.8 Fitness bands across replicates
For each controller, we overlay all 5 replicates' predator-mean fitness curves and shade a ±1 std band around the mean. **Hebbian's band is visibly the widest** — the substrate-level variance finding made visual.

---

## 6. Results and what they mean

### 6.1 What's robust (large, clean effects, stable across n)
- **Lesion finding.** Freezing/scrambling the memory drops the predator to the random floor in both modes. Memory is causally load-bearing in this task. Δ ≈ 0.4–0.9 catch rate; lesioned bars collapse to ~0.04 ≈ random floor 0.01–0.02.
- **Body-vs-controller swap.** Controller matters more than body for all three substrates. Body is not what's doing the cognitive work.
- **Observability gating.** Full mode saturates at ~0.98 catch rate; partial mode is contestable at ~0.70. The contrast confirms the partial-mode memory demand is real.
- **Opponent-identity test.** Mid-trial controller swap produces Δ ∈ [−0.02, +0.04] across all three substrates → memory is opponent-agnostic.
- **Tournament home advantage.** All within ±0.005 at n=20 — predators don't specialise to the prey they trained against.

### 6.2 The headline finding is a SPLIT, not a null
At n=20 (the talk's headline grid), the morphology PERMANOVA is solidly null but the **behavioural PERMANOVA is significant (BH=0.001, pseudo-F=12.86, VR=0.45)**. **The substrates share bodies but hunt differently.**

The morphology null is **not** "memory doesn't matter" — the lesion proves it does. The morphology null is:

> *This task doesn't separate substrates **morphologically** because evolution converges to the same body for all three. The substrate differences are in **how** each body is driven, not in what the body looks like.*

The opponent-identity result explains why morphology converges: the task rewards occlusion-bridging — a short-term state estimator — and all three substrates solve it equally well, so there's no body-side selection pressure for substrate-distinct morphology. The kinematic differences (§5.7) live in *controller policy*, not in body shape.

### 6.3 Substrate signals that survive FDR
- **Path straightness (kinematic).** ESN vs Hebbian MWU p=0.005, ESN vs MLP p=0.028, **both survive 3-test BH**. ESN evolves a fast-darting evasion style; Hebbian and MLP do not.
- **Behavioural PERMANOVA.** p=0.001 BH-corrected, variance ratio 0.45 — the three substrates occupy different points in (catch_rate, time_to_catch, mean_separation) space, mostly driven by Hebbian's lower catch rate.

### 6.4 What did NOT replicate from n=10 → n=20
**The marginal predator-morphology PERMANOVA (BH=0.054 at n=10) failed to replicate** at n=20: BH=0.540, variance ratio collapsed 0.196 → 0.037. Effect-size estimates *converge* with more data, so a shrinking VR across n=5/10/20 (0.27 → 0.20 → 0.04) is the classic signature of small-sample noise inflating a not-real effect. **There is no morphological substrate difference.** The honest report: pushing to n=20 was the right call partly because it revealed which finding wasn't real.

### 6.5 Hebbian variance as a substrate-level finding
Inter-replicate std of partial-mode catch rate at n=20: **Hebbian 0.209, ESN 0.128, MLP 0.138** — Hebbian's std is ~1.5× the others'. The pattern is **right-skewed with a heavy left tail**: 10/20 Hebbian runs catch below 0.50 (range 0.15–0.45 — the disengagement regime), 10/20 above (range 0.50–0.85). Mean Hebbian catch trajectory across n: 0.61 (n=5) → 0.57 (n=10) → **0.49** (n=20) — *widens* the gap from MLP as more replicates expose more disengagement runs.

This is *not* a stats footnote. It's a substrate-level claim: **plasticity destabilises the *evolutionary* process even though it's meant to make individual brains more adaptive.** Within-episode weight changes mean the fitness signal is noisier per evaluation, which makes CMA-ES's covariance updates less reliable, which makes lineages more prone to disengagement traps. Confirmed at n=20: this is a *regime*, not an outlier rate.

### 6.6 The MLP-wins-partial surprise
**At every n, MLP is the strongest controller in partial mode** by catch rate: MLP 0.77 (CI [0.71, 0.83]) > ESN 0.75 [0.69, 0.80] > Hebbian 0.49 [0.40, 0.58]. The proposal's slide-3 prediction that "MLP should fall behind under partial observability" is **falsified**. Memory-bearing controllers *use* their memory (lesion proves it) but don't outperform a pure-reactive baseline.

Interpretation: **memory in this task is a crutch, not a capability.** Evolution found the memory mechanism and built a policy that depends on it (hence the lesion collapse), but a purely reactive policy works at least as well. This actually *strengthens* the synthesis: not just "we built a harder arena, not a different problem" — but "we built an arena where memory is something evolution finds, depends on, and yet doesn't pay for over the memoryless baseline."

### 6.7 The realised predator/prey roles (corrected, important)
The proposal said the prey would be the faster one. **It's the opposite.** With `MAX_SPEED = 3.0` and `PRED_SPEED_FACTOR = 0.9`:

- **Predator:** evolves max `speed_mult` ≈ 2.0 → realised ≈ 5.40. Low realised turning, high path straightness. **Fast near-straight-line interceptor.**
- **Prey:** evolves low `speed_mult` ≈ 1.1 → realised ≈ 3.30. 2–8× the predator's per-step turning. **Substrate-specific evasion style:** ESN = fast directional darting (high turn rate + high path straightness); Hebbian = sprint-heavier, curvier paths; MLP = middle ground.

So the predator simply maxes speed to overcome the 0.9 handicap. The realised dynamic looks like a cheetah/gazelle template *kinematically* — but with a critical mismatch: the prey is **not erratic** (turn-autocorr ≈ 0.75 across all three). See §7.

### 6.8 Follow-up iteration — the stat-budget experiment

While reviewing the baseline n=20 sweep we identified a fatal-flaw-shaped problem: **catch is deterministic on engagement.** Empirically, `P(catch | min_dist ≤ 1× catch_radius) = 100%` (134/134 trials) and `P(catch | min_dist ≤ 2× catch_radius) = 95%`. The trial outcomes are bimodal — *either* the predator never closes (median min-dist = 10.33× catch radius) *or* it touches (median 0.95× catch radius). The "chase-evasion" middle ground that defines real predator-prey dynamics essentially doesn't exist in the baseline arena.

**Cause:** all five body genes are independent. Evolution sets every gene to its cap. Predators become "max speed (2.0) + max turn (2.5) + max sensor (1.8) + max catch_radius (1.5) + min body_size" simultaneously. There's no trade-off, so the predator is uniformly dominant once it locates the prey. What we called "escapes" are mostly detection-avoidance, not chase-evasion.

#### The fix: an opt-in stat budget

We added `PP_STAT_BUDGET` (env-var, default 0.0 = disabled) to `simulation.py`. When set to a value T > 0, the sum of normalised stat fractions across `{speed_mult, turn_mult, sensor_range, catch_radius}` (max possible sum = 4.0) is constrained to ≤ T via **soft proportional scaling**:

```python
fracs[k] = (trait[k] - lo) / (hi - lo)   # ∈ [0, 1]
total    = sum(fracs.values())
if total > target:
    scale = target / total
    trait[k] = lo + fracs[k] * scale * (hi - lo)   # for each k
```

Body size is excluded — it already has its own penalty mechanism. Soft scaling (rather than hard clipping) keeps the fitness landscape smooth so CMA-ES gets a usable gradient. Default 0.0 preserves backward compatibility — saved baseline champions are interpreted identically when the env var isn't set.

#### Calibration: T=2.0 over-handicaps, T=2.5 lands

We ran two iterations to dial in T:

| Setting | Predators specialise? | Catch rate | Real near-miss escapes (≤2× catch_r) |
|---|---|---|---|
| Baseline (no budget) | No — all maxed | 0.55–0.77 | **5%** (7/141) |
| T = 2.0 (smoke, 50 gens) | Yes (heavily) | 0.17–0.27 | **17%** (10/59) — but predator too weak |
| **T = 2.5 (100 gens calibration)** | **Yes** | **0.32–0.47** | **13%** (14/108) |

T=2.0 made the predator genuinely too weak (catch rate collapsed). T=2.5 hit the calibration target: catch rates in the contestable range, near-miss escape rate ~13% (vs 5% baseline), and predators evolve diverse specialisations rather than a single max-stat champion.

#### Full sweep at T=2.5 (n=10, 200 generations, partial)

Stored in `results_budget25_full/`. Did **not** overwrite any of the baseline or smoke runs.

**What the budget preserved (robust findings):**
- **Behavioural PERMANOVA still significant** at the new dynamic: BH=0.005, pseudo-F=5.56, variance ratio 0.41 (baseline: BH=0.001, F=12.86, VR=0.45). Same story.
- **Lesion still load-bearing**: Hebbian Δ=+0.34, ESN Δ=+0.61. Memory still collapses to floor when disabled.
- **Opponent-identity still ≈ 0**: Hebbian +0.033, ESN +0.004, MLP +0.000. Memory remains opponent-agnostic.
- **Hebbian disengagement persists**: catch rate 0.40 vs MLP 0.62 — substrate-level not arena-saturation artifact.
- **MLP wins the catch-rate ordering**: MLP 0.62 ≈ ESN 0.61 > Hebbian 0.40. Memoryless still ties for top — memory remains a *crutch*, not a *capability*.
- **Controller > body for all three** (swap analysis): still true.
- **ESN kinematic distinctness** (vs Hebbian) persists: path-straightness MWU p=0.011, survives 3-test BH. ESN's "fast directional darting" profile is robust to the setup change.

**What the budget revealed (new findings):**
- **Predator morphology PERMANOVA effect size tripled.** Variance ratio: baseline 0.04 (collapsing with N — true effect ≈ 0) → budget=2.5 **0.14** (and rising). BH p went 0.540 → 0.192. Not yet FDR-significant at n=10 but trending in the right direction. **Interpretation:** in a saturated arena, substrates don't *need* to differ morphologically (everyone maxes out). In a constrained arena where the predator must choose its specialisation, substrate-specific morphological niches start to emerge.
- **Predators evolved a shared Pareto strategy:** all 30 budget champions hit speed_mult ∈ [1.56, 2.00] (median ~1.90 — speed still dominates). The trade-off they made was sensor and catch-radius (catch_r 0.70–1.21 vs baseline ~1.40 average). Smaller catch zone → real interception required → real chase-evasion window opens.
- **MLP home advantage flipped negative** (-0.062): MLP predators do *better* against other-architecture prey than against their own. First time the cross-architecture asymmetry shifted.

#### Headline interpretation

The budget experiment **strengthens the talk's central thesis**: *evolution will not differentiate substrates on a capability the environment never tests*. In the saturated baseline, evolution doesn't test specialisation either — it tests "find the max". With the budget forcing trade-offs, substrate-level morphological differences begin to appear *even though the behavioural and lesion findings remain unchanged*. The environment doesn't just shape *which capability matters* — it shapes *whether the substrate's biases are even visible*.

#### Recommended next iteration

1. **Extend to n=20 at T=2.5.** Pushes the predator-morphology PERMANOVA toward FDR-significance and gives the talk a formal positive result on the headline test (not just on the behavioural one). ~8 h compute.
2. **T=2.2 sweep at n=10.** Tighter specialisation pressure; if morphology PERMANOVA clears FDR at n=10, you avoid the full n=20 cost. ~4 h compute.
3. **Asymmetric budget** (prey gets a larger budget than predator). If the chase-evasion window still isn't wide enough at T=2.5, this is the next lever.

---

## 7. Reality check vs biology

### Where the model matches life
- Catch rates land in the **mammalian-carnivore band** (~0.7 in partial mode is realistic for an active predator).
- Prey evolves **slower but more maneuverable** than predator — the gazelle template.
- The "energetically consistent" ESN prey style mirrors animals that win by economy rather than burst.

### Where the model breaks (and why)
- **Prey never evolve unpredictability.** Turn-autocorrelation ≈ 0.75 → smooth predictable arcs, not protean jinks. Real prey (impala, hare, sparrow) win partly by being *unpredictable*. Our prey aren't.
- **Why not?** The same principle that explains the substrate null:
  > *Unpredictability only pays against a predictor.*

  Our evolved predators are simple last-bearing trackers (the opponent-identity test confirms it). They don't predict — they extrapolate. So there's no selection pressure on the prey for erratic behaviour. **Add a predicting predator and you'd get protean prey.**

### Other gaps
- Single predator vs single prey — no group dynamics, no flocking/herding, no mobbing.
- No lifetime learning across generations (epigenetics, parental teaching).
- 2D kinematics — no jump, no altitude, no 3D body axis.
- Catch is binary — no wounding, no escape after first contact.

The model captures **kinematics**, not arms-race **psychology**. That's not a bug per se — it's the scope. But future work should narrow that gap.

---

## 8. Limitations

1. **Power is solved at n=20 partial.** What remains: pairwise MWU on final-gen *fitness* (we ran it on kinematics; haven't run it on fitness specifically — the proposal's promised analysis). Full mode is permanently saturated; no number of replicates moves it.
2. **One arena.** All numbers are conditional on this arena, these obstacles, this stamina curve. Some findings (the balance bistability) explicitly depend on it.
3. **Champion-only analysis.** We analyse only the final-generation champion per run. The *evolutionary trajectory* is mostly discarded (we have `fitness_log.npy` but don't analyse intermediate diversity).
4. **The opponent-identity test uses other replicates' prey controllers as the "swap" pool.** A swap to a fully random network or to a known-distinct strategy would be a stronger test. The current swap is conservative — and still produces Δ ≈ 0 robustly at n=20.
5. **No generalisation test on novel arenas.** Champions may overfit to obstacle positions.
6. **CMA-ES has no diversity preservation.** The Hebbian disengagement regime is partly an artifact of CMA-ES collapsing to a single basin per replicate. A Quality-Diversity algorithm (MAP-Elites) would illuminate the *space* of viable strategies rather than the *optimum* — see `map_elites_gym.py` for a complementary follow-up.

---

## 9. What we'd do next (in priority order)

**Iterations already taken** (cross-reference §6.8):
- ✅ **Stat budget at T=2.5, n=10, 200 gens partial.** Done. Behavioural findings replicated, predator-morphology effect size tripled (VR 0.04 → 0.14), chase-evasion window opened (5% → 13% near-miss escape rate). Saved to `results_budget25_full/`.

**Highest-leverage remaining steps:**

1. **Extend the stat-budget sweep to n=20.** Pushes the predator-morphology PERMANOVA toward FDR-significance — would convert the "trending" result from §6.8 into a formal positive headline. ~8 h compute.
2. **Build a task that *demands* a longer memory horizon.** Two concrete options:
   - **Occlusion-duration sweep.** Force occlusions of varying duration; if Hebbian's plasticity is "for" within-episode adaptation, it should outperform ESN/MLP at long occlusion durations.
   - **Within-episode non-stationarity.** Change the prey's policy partway through (the opponent-identity test, made into a training pressure). Re-evolve under this. *Re-evolve* is critical — generalising existing champions doesn't change selection pressure.
3. **A predicting predator.** If we replace the last-bearing tracker with something that extrapolates motion, we should see the *prey* evolve unpredictability. Closes the biggest reality-check gap and tests the unpredictability-only-pays-against-predictors claim.
4. **Pairwise MWU + Cohen's d on final-gen fitness.** Closes the literal remaining gap with the proposal's promised analyses (we've done MWU on kinematics; haven't done it on fitness).
5. **Quality-Diversity follow-up via `map_elites_gym.py`.** Already implemented; preliminary runs suggest the substrate-invariant viable-niche structure holds across MAP-Elites archives too. Worth a full sweep across multiple predator seeds.
6. **Generalisation arena.** Train champions in obstacle-pattern A, evaluate in pattern B. Tests overfitting.
7. **Run the analysis pipeline on intermediate generations**, not just the final champion. Lets us track *when* the substrate divergence (in behaviour) appears across the evolutionary trajectory.

---

## 10. File / code map

| File | What's in it |
|---|---|
| `simulation.py` | 2D arena, Agent, `run_trial`, controller registry, balance constants. **The hub.** |
| `hebbian_network.py` | Per-neuron plastic controller. Exposes `lesion_freeze_plasticity`. |
| `echo_state_network.py` | Shared-seeded reservoir + evolved readout. Exposes `lesion_scramble_state`. |
| `feedforward_network.py` | Memoryless MLP baseline. |
| `predator_prey_env.py` | Gymnasium env wrapper. Duplicates `Agent.step` physics for the RL path. |
| `evolution_gym.py` | CMA-ES + hall-of-fame coevolution loop. CLI entry point for training. |
| `analysis.py` | The full post-hoc pipeline: PERMANOVA, lesion, tournament, swap, opponent-identity, kinematics, fitness bands, PCA. |
| `make_extras.py` | Driver for the *new* presentation figures from existing champions. |
| `make_chase_gif.py` | Chase animation GIFs per (controller, replicate). |
| `make_annotated_still.py` | Single annotated chase still showing occlusion-bridging visually. |
| `make_gym_snapshot.py` | Runtime view (grid, obstacles, trails, heading arrows) as a PNG. |
| `map_elites_gym.py` | **Quality-Diversity follow-up.** Reuses the simulation; fixed predator, evolves prey across a (body × exertion) archive. Complementary to CMA-ES. |
| `analyze_map_elites.py` | Loads MAP-Elites archives + CMA-ES champions, overlays them on the BD plane, writes summary. |
| `make_escape_gif.py` | Sweeps spawn seeds, picks dramatic chase-evasion trials by min-dist + mid-trial timing, renders as GIF. Surfaced the catch-saturation bug that motivated §6.8. |
| `analyze_stat_budget.py` | Compares stat-budget sweep results against baseline: stat distributions, catch rates, min-dist histograms. Takes `--budget-root` and `--budget-value`. |
| `presentation_outline.md` | Slide-by-slide outline of the 10-min talk. |
| `presentation_v2.md` | Marp-flavored deck (the actual slides). |
| `project_companion.md` | **This document.** |

### Results directory layout
```
results/                                        n=20 partial / n=10 full
                                                BASELINE SWEEP — no stat budget
├── <controller>(_partial)?_rep<N>/             one per run
│   ├── pred_champion.npy, prey_champion.npy
│   ├── fitness_log.npy, time_log.npy
│   ├── results.png, config.txt
│   ├── creatures/, tb/
│
└── analysis/
    ├── full/, partial/                         one per observability
    │   ├── summary.txt                         master report (text)
    │   ├── story_figure.png                    canonical 3-panel
    │   ├── trait_pca_pred.png, trait_pca_prey.png   PCA + 95% ellipses
    │   ├── lesion_results.png                  intact / lesioned / floor
    │   ├── tournament.png                      cross-arch heatmap
    │   ├── swap.png                            body-vs-controller bars
    │   ├── opponent_identity.png               no-swap vs swapped bars
    │   ├── kinematics.png                      4-panel kinematic bars
    │   ├── fitness_bands.png                   mean ± std curves
    │   ├── behaviour.csv, kinematics.csv, opponent_identity.csv
    │   └── chases/<controller>_rep<N>.gif      animations
    │
    ├── gym_snapshot.png                        runtime view
    └── partial/occlusion_bridging.png          annotated still

# Stat-budget follow-up iterations (§6.8) — kept ISOLATED from baseline
results_budget/                                 SMOKE TEST (T=2.0, n=3, 50 gens)
results_budget25/                               CALIBRATION (T=2.5, n=3, 100 gens)
results_budget25_full/                          FULL SWEEP (T=2.5, n=10, 200 gens)
    ├── <controller>_partial_rep<N>/            same layout as baseline
    └── analysis/partial/                       full pipeline output rerun
                                                with PP_STAT_BUDGET=2.5

# Quality-Diversity (MAP-Elites) follow-up
results/map_elites/<ctrl>(_partial)?_seed<S>/
    archive.npz, coverage.png, progress.npy, config.txt
results/analysis/map_elites/                    cross-substrate comparison plots
```

**Reproducing the budget follow-up:**
```bash
PP_STAT_BUDGET=2.5 python3 evolution_gym.py --controller hebbian \
    --observability partial --replicate 0 --generations 200 \
    --results-root ./results_budget25_full
PP_STAT_BUDGET=2.5 python3 analysis.py --observability partial \
    --results-root ./results_budget25_full
PP_STAT_BUDGET=2.5 python3 make_extras.py --observability partial \
    --results-root ./results_budget25_full
```

---

## 11. Glossary

- **CMA-ES** — Covariance Matrix Adaptation Evolution Strategy. The optimisation algorithm. Maintains a multivariate Gaussian over the search space and updates its covariance to follow the descent direction.
- **Coevolutionary disengagement** — Failure mode where one side dominates so completely that the other gets no usable fitness gradient. Both sides then stop improving.
- **Echo state network (ESN)** — Recurrent network with a fixed sparse random reservoir; only the linear readout is trained. Memory comes from reservoir state dynamics, not weight changes.
- **Embodied cognition** — Thesis that intelligent behaviour emerges from body+brain+environment jointly, not from the brain alone. Predicts that body and brain co-evolve as one cognitive system.
- **FDR / Benjamini–Hochberg** — False discovery rate correction for multiple-testing inflation. Adjusts p-values so the *expected fraction of false positives among rejections* is bounded.
- **Hall-of-fame** — Archive of past strong opponents preserved across generations. Combats coevolutionary disengagement and intransitive cycles. (Rosin & Belew 1997.)
- **Hebbian plasticity** — Weight update driven by pre-/post-synaptic activity. Here parametrised by per-neuron (A, B, C, D, η) coefficients evolved by CMA-ES.
- **HoF** — Hall of fame (see above).
- **Lesion analysis** — Disable a specific mechanism (here, the memory) and see if behaviour degrades. If Δ is large, evolution was exploiting it.
- **PERMANOVA** — Permutational multivariate analysis of variance. Tests whether group centroids differ in distance-matrix space, using permutation for the null distribution. Doesn't assume Gaussian.
- **Partial observability** — Opponent sensors saturate beyond a distance cutoff or when blocked by an obstacle. The memory pressure of the experiment.
- **Variance ratio** — `trace(B)/trace(W)`. Effect size analogue to a univariate F-ratio; magnitude of between-group vs within-group dispersion.

---

## 12. Likely Q&A — quick answers

- *Why is the predator the fast one if you handicapped it?* The handicap is 0.9× on the predator's `MAX_SPEED`, but the predator evolves a higher `speed_mult` gene to compensate. Realised predator speed ≈ 5.40, prey ≈ 3.30.
- *Why use CMA-ES instead of PPO/REINFORCE?* CMA-ES is gradient-free, handles co-evolution natively (separate strategies per role), and works on a non-differentiable fitness over joint body+brain genomes. Gradient methods don't co-evolve cleanly without extra machinery and can't optimise the body alongside the policy.
- *Are you really using evolutionary computation, or just optimisation?* Four genuinely EA features: parallel-population search, coevolution with hall-of-fame, gradient-free optimisation over a discrete-event fitness, and joint body+controller evolution. We don't use crossover, niching, or QD methods in the main study — but `map_elites_gym.py` is a complementary QD follow-up that confirms the null is substrate-deep, not algorithm-shallow.
- *Why is the headline split between morphology and behaviour?* The substrates converge to the same body because the task rewards a capability all three solve equally (occlusion-bridging). They differ in *policy* — specifically in evasion kinematics — but those policy differences don't push body shape in different directions.
- *The n=10 marginal morphology PERMANOVA looked promising. Why did it disappear?* Effect-size estimates *converge* to the true value with more data. The variance ratio for predator morphology went 0.27 (n=5) → 0.20 (n=10) → 0.04 (n=20). That's a shrinking-with-N pattern — classic small-sample-noise signature. There was no real effect to find.
- *MLP beats the memory-bearing controllers in partial mode — doesn't that contradict the lesion result?* No, but it's subtle. Lesion proves the memory-bearing controllers *use* their memory; if you take it away, they collapse to the random floor. But MLP — which never had memory — performs *better* than Hebbian (and ties ESN). So memory is causally important *to the controllers that have it*, but isn't a competitive advantage over a reactive baseline. **The memory is a crutch, not a capability.**
- *Is the opponent-identity test fair? You're swapping to another replicate's prey, not a random adversary.* It's conservative — a more-different prey would be a stronger test. The fact that Δ ≈ 0 even under this conservative swap is the point. Robust across n=5, n=10, n=20.
- *Why didn't pairwise MWU on kinematics show all the differences you described?* Only path-straightness clears 3-test BH correction (ESN vs Hebbian p=0.005, ESN vs MLP p=0.028). Exertion and turn rate are directionally consistent but the within-group variance is too high to clear FDR. Honest reporting: one formally-significant kinematic feature, two directional ones.
- *Is the null universal or arena-specific?* Arena-specific. The opponent-identity finding tells you *why* — the arena doesn't demand opponent-modelling. Change the arena to demand it (occlusion-duration sweep, within-episode non-stationarity), and the substrate differences might emerge.
- *Did you try changing the arena? What happened?* Yes — see §6.8. We added a stat budget (`PP_STAT_BUDGET=2.5`) that forces the predator to trade off speed/turn/sensor/catch_radius instead of maxing them all. The 1×–2× catch-radius near-miss escape rate went from 5% (baseline) to 13% — real chase-evasion appeared. All the behavioural and lesion findings replicated. And the predator-morphology PERMANOVA effect size tripled (VR 0.04 → 0.14), trending toward significance — supporting the central thesis that *substrate differences appear when the environment forces specialisation*.
- *Why does the catch-saturation issue invalidate "escape" trials?* Empirically `P(catch | min_dist ≤ 1× catch_radius) = 100%`. There's no middle ground — either the predator never closes (median escape min-dist = 10× catch radius) or it touches. So the baseline 30% "escape rate" in partial mode mostly means "the predator never engaged," not "the prey out-juked a closing predator." This is why we ran the §6.8 follow-up.

---

*Last updated: 2026-05-30 (n=20 baseline partial / n=10 full / n=10 stat-budget T=2.5 partial). Pair with `presentation_v2.md`.*

---

## 13. v3 critique-driven fork (added 2026-05-31)

The v2 study has eight critique-shaped weaknesses; v3 implements code-level fixes for all of them. The fix list is below; **for the actual experimental results obtained under these mechanisms, see §14.** §13 documents what's now possible to run; §14 documents what has been run, what was found, and what gaps remain.

### 13.1 Critique inventory and v3 fix

| # | Critique | v3 fix | Where to look |
|---|---|---|---|
| 1 | Unequal CMA-ES search dimensionality (Hebbian 147 / ESN 220 / MLP 151) was falsely framed as "equal genome search" | `PP_GENOME_PADDING=1` (default) pads Hebbian/MLP genomes with dummy genes to the ESN size. Padding bytes are optimised by CMA-ES but ignored by the controller. | `simulation.py` — `get_padded_network_size`, `Agent.__init__` slice |
| 2 | Parameter-count matching ≠ capacity matching (ESN 100-reservoir vs MLP 16-hidden have very different state dimension) | Documentation only — a true capacity-matched comparison would require restructuring the substrate registry; out of scope for this fork. **TODO_BIO_CITE** marker placed in §3.3. | TODO marker |
| 3 | Behavioural PERMANOVA significance was driven by Hebbian's disengagement, not by genuinely distinct hunting styles | `analysis.py --exclude-controller hebbian` reports the ESN-vs-MLP-only PERMANOVA. Output writes to `analysis/<obs>_no_hebbian/` so it doesn't clobber the three-way analysis. | `analysis.py main()` |
| 4 | Hebbian disengagement may be a CMA-ES artifact (noisy fitness breaks covariance updates) rather than a substrate property | `--optimizer openai-es` runs from-scratch OpenAI-ES (Salimans 2017). Fixed isotropic σ + rank-shaped utilities — much less brittle under noisy ranks. Compare Hebbian inter-replicate std under both. | `openai_es.py` (new); `evolution_gym.py --optimizer` |
| 5 | Champion-only analysis throws away ~99% of the data (intermediate-gen population, trajectory diversity) | `--snapshot-every N` saves the full population every N gens to `populations/gen_NNNN.npz`. `analysis_trajectory.py` runs PERMANOVA at each checkpoint to track *when* behavioural divergence appears. | `evolution_gym.py` snapshot block; `analysis_trajectory.py` (new) |
| 6 | No held-out arena — champions evaluated on the same obstacle layout they trained on, overfitting invisible | `PP_RANDOMIZE_OBSTACLES=1` randomizes layout per trial during training; `PP_EVAL_ARENA_SEED=<seed>` evaluates champions on a *different* layout entirely. | `simulation.py` — `get_obstacles`, `_sample_obstacles` |
| 6b | Dead Gymnasium env (`predator_prey_env.py`) duplicated physics for a PPO comparison that never ran | Deleted. Sole physics path is now `Agent.step` / `run_trial`. | `predator_prey_env.py` removed |
| 7 | Stat budget T=2.5 was tuned anecdotally on n=3 runs | `calibrate_stat_budget.py` sweeps T values and picks the one maximizing the chase-evasion engagement-window fraction (1× < min_dist ≤ 3× catch_radius). Uses random genomes so it characterizes the *arena*, not the policy. | `calibrate_stat_budget.py` (new) |
| 8 | Biology comparison is vibes-based ("matches mammalian carnivore band" with no citations) | Documentation TODO markers placed where citations should go — see §13.5 below. | TODO_BIO_CITE markers |

### 13.2 Substrate-separation experiment (the missing positive)

The v3 fix list also enables the experiment v2 needed but never ran: **within-episode non-stationarity** via `PP_SENSOR_FLIP_STEP=<step>`. At the specified trial step, the 7 sensor channels are permuted with a fixed deterministic permutation. A reactive controller (MLP) must wait for evolution to refit the new mapping across generations; Hebbian's per-neuron plasticity has within-episode adaptation as its *whole point* and should outperform here.

**Two parameters matter for giving plasticity a fair shot:**

- `PP_SENSOR_FLIP_RAMP=N` — interpolate between original and permuted readings over N steps instead of cliff-flipping. A hard flip is the worst-case challenge for an unsupervised local learner because pre/post correlations after the cliff edge are unrelated to anything evolution saw. Gradual perturbation lets the local Hebbian rule track the shift through plausible intermediate states.
- `--max-steps M` — total trial length. With `M=300` and flip at step 150, plasticity has 150 unsupervised steps to refit a 7→2 sensorimotor mapping with no error signal. That's tight even with a generous rule. **Recommended: `--max-steps 600 PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80`** — 300 pre-flip steps to settle the policy, an 80-step transition window, 220 steps post-ramp for adaptation.

**The critical rule: re-evolve under this pressure, don't just generalise v2 champions.** Selection has to actually see the non-stationarity for substrate biases to matter — and the rule coefficients (A,B,C,D,η) selected under the unchanged task are unlikely to be the right ones for an adaptation task.

Headline question to be answered: *Does Hebbian beat MLP (Mann-Whitney U, BH-corrected) under the recommended sensor-flip configuration?* If yes, v3 produces v2's missing positive result and the talk gets a different ending. If no, the project's conclusion strengthens further: plasticity in this class of arena is not just unused but unusable even when explicitly given a task that calls for it.

**Honest caveat**: Hebbian here is unsupervised — no reward signal, no neuromodulation. Modern plastic-network literature (Soltoggio et al., Najarro & Risi 2020, Pedersen & Risi 2021) typically uses reward-modulated plasticity or much longer adaptation horizons. A negative result on this experiment partially confounds "this arena doesn't reward plasticity" with "vanilla Hebb without modulation isn't enough." A follow-up that adds a modulatory signal to the rule (e.g. fitness proxy as a global gate) would clarify which is doing the limiting.

### 13.3 What v3 does NOT fix

- **Cross-controller capacity normalization** (critique #2 beyond gene count): a true comparison would equalize FLOPs/inference or working-state dimension. Out of scope for a fork; would need a substrate registry rewrite.
- **A predicting predator** (closes the protean-evasion biology gap from §7): the opponent-identity result says the v2 predator is a last-bearing tracker, not a predictor. Need a fitness term that specifically rewards extrapolation.
- **Multi-trial lifetime learning** (Hebbian's true home turf): defining N consecutive trials as a "lifetime" without `reset_state()` between them, evaluating on lifetime fitness. Conceptually clean but breaks symmetry with ESN/MLP.
- **PPO/gradient-method comparison**: v3 deleted the Gymnasium env. Adding back a PPO sanity check ("does a gradient method find the same null?") would require re-introducing the env or a separate one — punted.

### 13.4 Reproducing v2 from v3

```bash
# Exact v2 reproduction: disable padding, default optimizer, no obstacle randomization.
PP_GENOME_PADDING=0 python3 evolution_gym.py --controller hebbian \
    --observability partial --replicate 0 --generations 200
```

Saved v2 champions (`pred_champion.npy` of unpadded length) are still loadable by v3 because `Agent.__init__` accepts both padded and unpadded lengths.

### 13.5 Biology citation gaps — TODO_BIO_CITE

The following claims in this document and the README need real references. Each is currently asserted without sourcing. The `TODO_BIO_CITE` prefix lets a future pass grep them all in one go.

- **TODO_BIO_CITE §7.1 carnivore catch rates** — "catch rates land in the mammalian-carnivore band". Cite cheetah (Hilborn et al. 2012, ~58% per chase), lion (~25%), wolf (~14%) — pick a comparison study or meta-analysis with explicit effect sizes.
- **TODO_BIO_CITE §7.1 pursuit kinematics** — "prey evolves slower but more maneuverable than predator (gazelle template)". Wilson et al. 2013 on cheetah hunting is the canonical reference.
- **TODO_BIO_CITE §7.2 protean evasion** — "prey never evolve unpredictability". Humphries & Driver 1970 foundational; Domenici et al. 2011 on fish escape responses for modern work.
- **TODO_BIO_CITE §1 embodied cognition** — Pfeifer & Bongard 2006 for the framing; pick the version that matches your scope claim.
- **TODO_BIO_CITE §3.3 capacity-vs-parameter fairness** — cite a parameter-count-vs-effective-capacity argument for neural ES; Risi & Stanley 2010 on indirect encodings touches the issue from a different angle.

---

## 14. v3 experimental status (added 2026-05-31)

This section records what has actually been run under v3 mechanisms, distinct from §13 which describes the *capabilities* added. Headline interpretations from §6 (v2 findings) remain authoritative for the v2 dataset; the v3 numbers below are early reads on a different experimental regime.

### 14.1 The flip experiment — `results_v3_flip/` (n=10, partial, 600-step trials)

Config:
- `--max-steps 600` (twice the v2 length, to give plasticity adaptation budget)
- `PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80` (sensor channels permute over an 80-step window starting at step 300)
- `--snapshot-every 25` (enables `analysis_trajectory.py`)
- CMA-ES, `PP_GENOME_PADDING=1` (default), **no obstacle randomization** (see §14.5)
- 10 paired-seed replicates × 3 controllers (30 runs total, ~40 min compute on M4 Pro)

**Per-replicate catch rate (predator role)**:

| | mean | std | sorted reps |
|---|---|---|---|
| ESN | 0.725 | 0.123 | [0.50, 0.55, 0.65, 0.70, 0.70, 0.75, 0.85, 0.85, 0.85, 0.85] |
| MLP | 0.690 | 0.213 | [0.15, 0.60, 0.60, 0.65, 0.70, 0.70, 0.80, 0.90, 0.90, 0.90] |
| Hebbian | 0.510 | 0.219 | [0.10, 0.15, 0.45, 0.50, 0.55, 0.55, 0.55, 0.75, 0.75, 0.75] |

Pairwise Mann-Whitney U (uncorrected): heb vs esn p=0.032; heb vs mlp p=0.048; esn vs mlp p=1.000. With 3-test BH: neither pair clears α=0.05 (BH ≈ 0.097, 0.097, 1.00). The strongest formal claim is **ESN > Hebbian, BH-borderline**.

**Three-way PERMANOVA (n=10, BH across 3 tests)**:

| Test | pseudo-F | p (raw) | p (BH) | variance ratio |
|---|---|---|---|---|
| Predator morphology | 0.48 | 0.66 | 0.99 | 0.04 |
| Prey morphology | 0.05 | 1.00 | 1.00 | 0.00 |
| Behaviour (3 features) | 2.84 | 0.054 | 0.054 | 0.21 |

**With Hebbian excluded** (ESN vs MLP only): behavioural pseudo-F = 0.057, p = 0.95, VR = 0.003. **The behavioural-PERMANOVA significance is entirely Hebbian's failure dragging its centroid away from ESN/MLP.** ESN and MLP are statistically indistinguishable on behaviour. Re-frame: this is not "substrates hunt differently"; it is "Hebbian fails distinctively under non-stationarity."

**Lesion (replicates v2's load-bearing finding cleanly)**:

| | intact | lesioned | Δ |
|---|---|---|---|
| ESN | 0.725 | 0.005 | +0.720 |
| Hebbian | 0.510 | 0.120 | +0.390 |

ESN lesioned catch rate drops to the random floor (≈0.013–0.030). Hebbian lesion only drops to 0.12 — **the frozen-plasticity Hebbian predator still functions decently**, suggesting plasticity in this regime is partial-credit (used, but not as essential as reservoir state is for ESN).

**Tournament — Hebbian's policy is systematically weaker** (~0.20 worse than ESN/MLP across all opponents):

| pred → \ prey | esn | hebbian | mlp |
|---|---|---|---|
| esn | 0.72 | 0.73 | 0.68 |
| **hebbian** | **0.46** | **0.52** | **0.39** |
| mlp | 0.71 | 0.73 | 0.66 |

### 14.2 Trajectory PERMANOVA (new v3 finding — most defensible result)

`analysis_trajectory.py` runs PERMANOVA at saved population checkpoints (gens 0/25/50/…/199). At n=10, partial, flip:

```
Predator morphology:
  gen  25:  F=2.54  p=0.047  VR=0.19   ← significant
  gen 100:  F=1.97  p=0.140  VR=0.15
  gen 199:  F=1.21  p=0.290  VR=0.09   ← collapsed by end

Prey morphology:
  gen  25:  F=3.49  p=0.017  VR=0.26
  gen  50:  F=5.50  p=0.003  VR=0.41   ← clearly significant
  gen 199:  F=1.68  p=0.103  VR=0.12   ← collapsed
```

**Substrates DO produce different morphologies — transiently, around gen 25–50. CMA-ES then converges everyone to the same Pareto-optimal body.** The v2 final-champion analysis was structurally unable to see this because it only examined gen 199. This is the cleanest novel v3 result and is robust at n=10 (gen-50 prey p=0.003 is borderline after Bonferroni across all 18 checkpoint tests, p≈0.054).

The story: **substrate biases shape early evolution; convergence erases them.** That reframes the v2 morphology null from "substrates don't matter" to "the v2 analysis window was wrong."

### 14.3 OpenAI-ES disambiguation — `results_v3_flip_oes/` (incomplete)

The disambiguation question (is Hebbian's high variance a CMA-ES artifact?) is **unresolved** because the OpenAI-ES sweep failed to converge:

| | mean catch | std | range |
|---|---|---|---|
| Hebbian CMA-ES | 0.60 | 0.22 | [0.25, 0.90] |
| Hebbian OpenAI-ES | 0.15 | 0.10 | [0.00, 0.30] |

Fitness trajectories show OES predator means stuck at 0.011–0.012 from gen 0 through gen 199 — **the population never escaped the random-genome floor** (0.013). The Salimans-tuned default learning rate (`lr=0.05`) is almost certainly too cautious for a 222-dim noisy co-evolutionary fitness; on a smoke-test quadratic the same optimizer needed `lr=2.0` to converge in 60 generations.

**Don't read substrate conclusions from `results_v3_flip_oes/`.** The lesion (Δ=+0.15) and swap numbers there are post-hoc evaluations on essentially-random predators. To resolve this:

1. **MLP+OES sanity check** (3 min): if `python3 evolution_gym.py --controller mlp --optimizer openai-es --observability partial --replicate 0 --generations 200 --max-steps 600 --results-root ./results_v3_oes_sanity` produces predator catch >0.4, OpenAI-ES works on this task and the Hebbian failure is real.
2. **If sanity check fails**, retune `lr` (default 0.05 → try 0.5–2.0) and `sigma_decay` (default 0.999 → 0.9995). Currently the only way to tune is editing `openai_es.py` directly; CLI flags are not exposed.

### 14.4 What does and doesn't replicate from v2

Replicated under v3 (flip experiment, n=10):
- **MLP-wins-or-ties pattern**: MLP 0.69 ≈ ESN 0.73 > Hebbian 0.51 (catch rate). Memory is still a crutch, not a capability.
- **Lesion load-bearing**: ESN reservoir is essential (lesioned → floor); Hebbian plasticity is used.
- **Hebbian high inter-replicate variance**: σ = 0.22 (Hebbian) vs 0.12 (ESN). Same pattern as v2 partial (Hebbian 0.21, ESN 0.13).

Did NOT replicate or substantially shifted:
- **Behavioural-PERMANOVA significance**: v2 had p=0.001 at n=20 partial (driven mainly by Hebbian disengagement). v3 has p=0.054 at n=10 partial under flip. The new `--exclude-controller hebbian` analysis shows it was always Hebbian-driven.
- **Hebbian lesion delta**: v2 +0.44 → v3 +0.39 — slightly weaker, lesioned catch 0.05 (v2) → 0.12 (v3). Hebbian plasticity does less work under flip than v2 reported.

New under v3:
- **Trajectory-PERMANOVA finding** (§14.2). Did not exist in v2.

### 14.5 Known unaddressed gaps from v3 critique inventory

These are open from the §13 fix list:

- **Critique #6 (overfitting) is only half-addressed in `results_v3_flip/`.** The mechanism exists (`PP_RANDOMIZE_OBSTACLES`) but the n=10 flip sweep did not use it — champions were trained on the fixed v2 obstacle layout and may have memorized geometry. Two recovery paths:
  - Cheap: held-out arena re-evaluation (`PP_EVAL_ARENA_SEED=N python3 analysis.py …`) — diagnostic only.
  - Principled: retrain with `PP_RANDOMIZE_OBSTACLES=1` under a new `--results-root` (~40 min compute).
- **Critique #4 (CMA-ES artifact) is open** — see §14.3.
- **Critique #7 (stat-budget calibration) not run for v3** — the v3 flip sweep used the default `PP_STAT_BUDGET=0.0` (no budget). Whether the §14 results would change under a calibrated budget hasn't been tested.
- **No 600-step no-flip control.** We don't yet know whether the §14 results reflect the *flip* specifically or just the longer trial length. The control would cost the same as the flip sweep (~40 min).

### 14.6 Honest synthesis

The v3 experiment was designed to give Hebbian's plasticity its first fair test. The clean reading at n=10 is: **adding within-episode non-stationarity did not give Hebbian an advantage; it made Hebbian worse in catch rate while leaving ESN and MLP statistically indistinguishable.** Combined with the still-open OES disambiguation and the obstacle-randomization gap, the strongest defensible v3 claim is:

> *Substrate biases shape morphology transiently early in evolution but are erased by CMA-ES convergence by gen 200 — and the morphology-null v2 finding was an artifact of analysing only the final champion. Adding the non-stationarity intended to demand Hebbian's plasticity did not produce a positive substrate signal: Hebbian still under-performs the memoryless MLP baseline.*

If §14.5's open gaps are closed (controls + randomized-obstacle retrain + working OES), the story may change. As of 2026-05-31 those have not been run.

---

## 15. Analysis-pipeline bugs and refit (added 2026-05-31)

Two of §14.5's open gaps were closed and the analysis pipeline was audited for the first time. Four bugs were found in `analysis.py`. The post-fix numbers materially change several headlines from §6 and §14. Treat §15 as authoritative wherever it contradicts earlier sections; later passes should fold the revisions back into §6/§14.

### 15.1 The four bugs

1. **`TRIAL_STEPS = 300` hard-coded with no CLI override.** Every `run_trial` call in `analysis.py` (and the manual-loop functions) used 300-step trials regardless of training length. The n=20 sweep was trained at `--max-steps 600` with the sensor flip at step 300, so the *entire post-flip period was invisible to analysis*. Trials ended exactly when the non-stationarity began. Any catch that would naturally happen in steps 300–600 was scored as "escape," biasing catch rates downward and `mean_catch_step` upward.

2. **`trial_seed` never passed to `run_trial`.** Without it, `get_obstacles(None)` falls through to the fixed v2 layout regardless of `PP_RANDOMIZE_OBSTACLES`. Champions trained on randomized obstacles were being evaluated only on the v2 fixed arena. Same root-cause bug appeared in `make_chase_gif.py` for the gif renderer.

3. **`opponent_identity_test` and `kinematic_features_per_replicate` were dead code.** Both functions (and their plotters) were defined but never called from `main()`. The companion's §5.4 calls the opp-id test "the most novel finding" and §5.7 calls path-straightness "the formally-significant substrate difference" — but neither had ever been computed by the standard `analysis.py` pipeline for the n=20 sweep. `make_extras.py` was supposed to drive these per CLAUDE.md but it wasn't being run.

4. **No pairwise post-hoc tests on catch rate.** The companion repeatedly noted this as a gap with the original proposal's promised MWU-with-effect-size analysis; it had still not been wired in.

Smaller issues found but not fully addressed: `mean_catch_step` is reported as a single mean that conflates catch-time with failures (failures contribute `TRIAL_STEPS`); the modest trial counts (15–30 per cell) produce noisy per-replicate point estimates; `SPAWN_SEED=777` is intentionally shared across comparisons (correct for paired manipulations, slightly understates between-replicate noise).

### 15.2 Fixes applied

- Added `--max-steps` CLI flag; module patches `TRIAL_STEPS` at startup so all existing references pick up the override.
- Added `TRIAL_SEED_BASE = 200_000`; every trial loop in `behavioural_features`, `lesion_eval`, `random_floor`, `cross_tournament`, `swap_analysis`, `opponent_identity_test`, and `kinematic_features_per_replicate` now passes a unique `trial_seed` so `PP_RANDOMIZE_OBSTACLES=1` actually samples per-trial layouts.
- The manual-loop functions (`lesion_eval`, `opponent_identity_test`, `_kinematic_trial`) now construct `Agent`s with the right `obstacles=` kwarg and implement the sensor-flip ramp via two new helpers `_flip_alpha` / `_apply_flip` that mirror `run_trial`'s logic exactly.
- `opponent_identity_test` now correctly slices the *used* network bytes (`get_network_genome_size(ctrl)`) when constructing the swap-in network; it had been passing the full padded network into the controller's constructor, which fails its length assertion when padding is enabled.
- `main()` now calls `opponent_identity_test`, `kinematic_features_per_replicate`, `plot_opponent_identity`, `plot_kinematics`; results are written to `summary.txt`, plus `opponent_identity.csv` and `kinematics.csv`.
- New `pairwise_mwu_catch` helper produces BH-corrected pairwise MWU on per-replicate catch rate (3 pairs for the 3-way analysis). A second pairwise MWU on `path_straightness` is included in the kinematics block.
- `behavioural_features` now additionally returns `mean_catch_step_caught` (catch-step mean over *caught* trials only) for honest reporting. Not yet used in the PERMANOVA matrix — that still uses the conflated `mean_catch_step`. See §15.5 #2.

The fixes do not change the training pipeline. Champions are unchanged; only their evaluation is.

### 15.3 Post-fix numbers (n=20 partial, randomized obstacles + budget T=2.5 + flip @ 300/ramp 80 + 600 steps)

**Catch rates rose for everyone — most dramatically for Hebbian — because most "escapes" in the buggy eval were just catches that happened after step 300:**

| | Buggy (300 steps, fixed arena, no flip) | Fixed (600 steps, randomized, flip active) |
|---|---|---|
| MLP catch rate | 0.613 | **0.780** |
| ESN catch rate | 0.585 | **0.693** |
| Hebbian catch rate | 0.370 | **0.655** |
| Hebbian lesion Δ | +0.297 | **+0.498** |
| ESN lesion Δ | +0.562 | +0.627 |
| Behavioural PERMANOVA F (3-way) | 5.15 | 4.01 |
| Behavioural PERMANOVA VR (3-way) | 0.181 | 0.141 |
| ESN-vs-MLP-only behavioural PERMANOVA F | 0.292 | 0.575 |
| ESN-vs-MLP-only behavioural PERMANOVA VR | 0.008 | 0.015 |

**Pairwise Mann-Whitney U on per-replicate catch rate (BH-corrected, 3-way):**

| pair | mean A | mean B | p (raw) | p (BH) |
|---|---|---|---|---|
| ESN vs Hebbian | 0.693 | 0.655 | 0.870 | 1.000 |
| ESN vs MLP | 0.693 | 0.780 | 0.307 | 0.461 |
| Hebbian vs MLP | 0.655 | 0.780 | 0.276 | 0.276 |

**None survive correction. None survive even uncorrected α=0.05.** The "Hebbian fails distinctively / MLP wins clearly" framing from §6.4–§6.6 does not hold at n=20 under training-conditions evaluation.

**Opponent-identity test (finally evaluated under proper conditions):** ESN Δ=+0.000, Hebbian Δ=+0.009, MLP Δ=+0.024. The companion's "memory is opponent-agnostic" claim **confirmed ironclad** at n=20 with randomization + flip active.

**Kinematic features — pairwise MWU on path-straightness (BH-corrected):**

| pair | p (raw) | p (BH) |
|---|---|---|
| ESN vs Hebbian | 0.012 | **0.012 ✓** |
| ESN vs MLP | 0.379 | 0.379 |
| Hebbian vs MLP | 0.041 | 0.062 |

**Only ESN vs Hebbian survives BH.** The v2-era claim that ESN-vs-MLP also separated on path-straightness (§5.7 reported p=0.028 BH-significant) **does NOT hold under the v3 stress test.** That distinction was regime-dependent. ESN vs Hebbian persists — ESN's "fast-darting" evasion style is distinct from Hebbian's, but not from MLP's.

### 15.4 What each §6 / §14 claim looks like post-fix

| Claim (where it lives) | Status |
|---|---|
| Lesion is causally load-bearing (§6.1, §5.3, §14.4) | **Stronger.** Both lesion Δs rose under proper eval; Hebbian almost doubled. |
| Memory is opponent-agnostic (§6.1, §5.4) | **Confirmed** — finally measured at n=20 under flip + randomization. All Δ ≤ 0.024. |
| Behavioural PERMANOVA significant (§6.3) | **Weaker.** F dropped 5.15 → 4.01; VR 0.181 → 0.141. Still p=0.022 BH-corrected, but largely driven by `mean_catch_step` conflating failures with late catches. |
| ESN-vs-MLP indistinguishable behaviourally (§14.1) | **Strongly confirmed.** Behavioural PERMANOVA VR=0.015; pairwise MWU BH=0.461. ESN and MLP separate on no measured axis. |
| MLP wins catch-rate ordering (§6.6) | **Means yes, statistics no.** MLP 0.78 > ESN 0.69 > Hebbian 0.66 by mean; no pairwise MWU survives BH (or even uncorrected). |
| Hebbian disengagement as substrate-level finding (§6.5) | **Weaker.** Under proper eval Hebbian catches at 0.66, not 0.37. The "disengagement regime" was mostly the analysis cutting trials at step 300. Per-replicate std still high (0.27 vs MLP 0.16) so there's still a noisier-lineage signal, but the magnitude is much smaller. |
| Path straightness — ESN evolves a distinct kinematic profile (§5.7) | **Partially survives.** ESN vs Hebbian still BH-significant (p=0.012). ESN vs MLP no longer significant (BH=0.379) — that v2-era pairwise was regime-dependent. |
| Morphology PERMANOVA null (§6.2, §14.1) | **Ironclad.** VR shrinks further to 0.015 (3-way) and 0.004 (no-Hebbian) under fixed eval. |
| Controller > body in swap (§6.1, §5.6) | **Unchanged.** Δctrl > Δbody for all three controllers. |
| Trajectory-PERMANOVA early-divergence finding (§14.2) | **Unchanged** — it operates on saved population genes, not on `run_trial`, so the bugs didn't affect it. The gen-25 prey spike survives; the predator transient did not. |
| Tournament home advantages tiny (§5.5, §6.1) | **Unchanged.** All within ±0.04 post-fix. |

### 15.5 Open follow-ups from the audit

1. **Re-render gif outputs.** `make_chase_gif.py` was fixed in the same pass (passes `trial_seed`, draws actually-used obstacles). Highlight gifs in `results_v3_full_n20/analysis/partial/highlights/` have been regenerated under correct conditions.
2. **Switch the behavioural PERMANOVA to `mean_catch_step_caught`.** Currently the omnibus uses `mean_catch_step`, which mixes "predator catches late" with "predator never catches" (the latter contributes `TRIAL_STEPS`). This partially redundantly encodes the catch-rate axis, inflating the omnibus statistic. The post-fix BH=0.022 may not survive if this is cleaned up. **Cheap rerun, high information.**
3. **Confirm training did honor `PP_RANDOMIZE_OBSTACLES`.** I verified this separately via `check_randomization.py` (champions are arena-invariant — fixed-vs-random Δ ≈ +0.033 averaged across reps, no systematic direction). Training was randomized; only the analysis evaluation was on the fixed arena.
4. **`SPAWN_SEED=777` sharing is conservative for between-replicate noise.** Worth adding an alternate "independent spawns" mode and confirming the headline conclusions don't shift.
5. **The opp-id test's `swap_step` is now `TRIAL_STEPS * 0.5 = 300` — coincident with the sensor flip onset.** Both arms see the flip equally so the Δ comparison stays valid, but a clean post-fix run would also evaluate at `swap_frac=0.25` (step 150, well pre-flip) to confirm.

### 15.6 Honest synthesis post-audit

The v3 n=20 sweep under the strongest available evaluation regime supports a simpler and weaker claim than either v2 or pre-audit v3:

> *Across three memory substrates with randomized obstacles, stat-budget constraints, sensor-flip non-stationarity, and 600-step trials at n=20: morphology is identical; behaviour shows no statistically significant pairwise differences in catch rate; the memoryless MLP baseline ties or wins on the mean. The substrates that have memory use it (lesion collapses them to the random floor); the memory they use is opponent-agnostic (mid-trial opponent swap produces Δ ≤ 0.024); ESN evolves a path-straightness profile distinct from Hebbian (but not from MLP). The previously-headline claim of "behavioural substrate separation" survives in a weakened form, mostly driven by a partially-redundant time-to-catch statistic, and disappears entirely when Hebbian is excluded.*

The talk's framing should now be: **null on bodies, null on behaviour-when-properly-tested, robust on memory-as-crutch.** The substrate differences that *did* survive (lesion Δ, ESN-vs-Hebbian kinematics, Hebbian-variance regime) are real but smaller than the pre-audit framing suggested.


---

## 16. v4 status (added 2026-06-01) — n=10 partial after Phase 1 + audit fixes

v4 is a fork that addresses six methodological concerns the §15 audit surfaced and the additional bugs that emerged during its first analysis. The complete list with status flags is in `v4_changes.md`. This section summarises what's *experimentally* different from §15.

### 16.1 What changed under the hood (vs the §15 v3 numbers)

Phase 1 mechanical changes (all opt-out via `PP_V4_*`):

1. **Symmetric fitness shaping** (1.1 + 1.1b). Predator gets a continuous near-miss credit on top of the catch-step bonus; prey gets a continuous separation bonus on top of the escape baseline. Total range: pred ∈ [0, α] ∪ [1.0, 1.5], prey ∈ [0, 1) ∪ [1.0, 1.0+α]. α=0.3. 1.1b was added mid-sweep after the running n=10 showed `prey_mean ≡ 1.0` from gen 0 — the v4 fix on predator alone introduced a *new* ceiling-saturation regime on prey.
2. **Per-replicate ESN reservoir** (1.2). Reservoir seeded by `replicate_seed = 1000 + rep`. Cache keyed by `(n_in, n_hid, seed)`. Controllers now accept `replicate_seed: int | None = None`; Hebbian/MLP accept-and-ignore.
3. **N_EPISODES bumped 1→3** (1.3). Per-individual SE roughly halved.
4. **MAP-Elites promoted to Phase 2 second-optimizer** (1.4 cut); OpenAI-ES tuning scope-cut.
5. **HoF regression test added** (1.5). v3 §15's "top-k of latest gen" bug locked behind `tests/test_hof.py`.
6. **Body-noise opt-in perturbation** (1.6). `PP_V4_HEADING_NOISE_STD` adds Gaussian noise to agent heading per step. Same controllers, paired manipulation — disambiguates body-as-memory from controller-as-memory. Replaces the originally-planned MarkovMLP class.
7. **ModulatedHebbianNetwork** (1.7). One extra evolved gene `modulation_scale` gates Δw by `tanh(scale · Δdist)`. Controller name: `mod_hebbian`. Provides reward-modulated plasticity in the spirit of Soltoggio et al. without requiring an externally-supplied error signal.
8. **PERMANOVA feature matrix uses `mean_catch_step_caught`** (1.8). The v3 conflated `mean_catch_step` partially aliased catch rate, inflating the omnibus.

Post-results audit bugs (caught while reading the first v4 analysis output, all fixed):

- **1.9 (Bug A)** `replicate_seed` not plumbed into `analysis.py`. v4 ESN champions were being evaluated against the v3 shared reservoir → readout weights tuned to reservoir A applied to reservoir B → catch rate ≈ random floor. *Smoking gun*: same ESN champion scored 0.500 with correct seed, 0.000 with default. Locked behind `tests/test_esn_reservoir.py` (Phase D of smoke test).
- **1.10 (Bug B)** `lesion_eval` only checked for `'hebbian'`/`'esn'`; mod_hebbian fell through silently → intact == lesion → Δ = 0. Added mod_hebbian handling plus `'lesion_modulation'` mode for the v4-specific decomposition.
- **1.11 (Bug G)** `_RUN_DIR_RE` regex used `[a-zA-Z0-9]+` for the controller name, silently dropping `mod_hebbian` from `discover_runs`. First analysis output showed 30 runs / 3 controllers despite 40 directories existing on disk. Fixed by building the alternation dynamically from `CONTROLLER_REGISTRY`.

The v4 audit pass produced more bugs than any single v3 pass. Pattern: each bug was a silent failure that produced numerically plausible output. The §15 lesson — "the experimental pipeline is part of the experiment" — generalises.

### 16.2 v4 n=10 experimental results (`results_v4_headline/`)

Config: 4 controllers × 10 paired-seed reps × 200 generations × 600 steps × N_EPISODES=3, CMA-ES, partial mode, randomized obstacles + stat-budget T=2.5 + sensor-flip @ step 300 / ramp 80. Total compute ~7 h on an M4 Pro.

**Catch-rate distribution (per replicate, sorted):**

| Controller | mean | std | min | max | 10 sorted values |
|---|---|---|---|---|---|
| ESN | 0.865 | 0.125 | 0.70 | 1.00 | 0.70, 0.70, 0.75, 0.75, 0.90, 0.95, 0.95, 0.95, 1.00, 1.00 |
| Hebbian | 0.875 | 0.148 | 0.55 | 1.00 | 0.55, 0.70, 0.85, 0.85, 0.90, 0.95, 0.95, 1.00, 1.00, 1.00 |
| MLP | 0.855 | 0.126 | 0.65 | 1.00 | 0.65, 0.75, 0.75, 0.80, 0.80, 0.85, 0.95, 1.00, 1.00, 1.00 |
| **mod_hebbian** | **0.920** | (~0.07) | — | — | (highest mean of the four) |

**Pairwise Mann-Whitney U on per-replicate catch rate (BH-corrected):**

| pair | p (raw) | p (BH) |
|---|---|---|
| esn vs hebbian      | 0.8174 | 0.9388 |
| esn vs mlp          | 0.9388 | 0.9388 |
| esn vs mod_hebbian  | 0.2455 | 0.7741 |
| hebbian vs mlp      | 0.6445 | 0.9388 |
| hebbian vs mod_hebbian | 0.6410 | 0.9388 |
| mlp vs mod_hebbian  | 0.2580 | 0.7741 |

**Nothing survives correction.** Nothing survives even raw α=0.05.

**PERMANOVA (n=10, BH across 3 tests, 4-way unless noted):**

| Test | pseudo-F | p (raw) | p (BH) | VR |
|---|---|---|---|---|
| Predator morphology | 1.628 | 0.133 | 0.200 | 0.136 |
| Prey morphology     | 0.553 | 0.886 | 0.886 | 0.046 |
| **Behaviour (3 features)** | 2.742 | 0.040 | **0.120** | 0.229 |

Behavioural PERMANOVA is **borderline non-significant** after BH. The 2-way ESN vs MLP only (`partial_no_hebbian_mod_hebbian/`) drops to F=0.71, p=0.502 — what little signal exists is driven by the Hebbian variants.

**Lesion analysis (n=10):**

| Controller | Intact | Lesion | Δ |
|---|---|---|---|
| Hebbian | 0.875 | 0.020 | **+0.855** |
| ESN | 0.865 | 0.040 | **+0.825** |
| **mod_hebbian** | **0.920** | **0.860** | **+0.060** ⚠ |

The mod_hebbian Δ is the most surprising number in the entire v4 dataset (see §16.4).

**Opponent-identity test (4-way):** Δ ∈ [-0.019, +0.024]. Occlusion-bridging across all substrates. Replicates v2/v3 cleanly.

**Body-vs-controller swap (4-way):** controller > body for all four. Δctrl ∈ [0.70, 0.82] vs Δbody ∈ [0.37, 0.57]. Embodied-cognition strong form remains falsified.

**Tournament home advantages (4-way):** all in [-0.003, +0.019]. Predator policies generalise.

**Kinematics:**

| Controller | exertion | turn rate | turn autocorr | path straightness |
|---|---|---|---|---|
| ESN | 0.293 ± 0.114 | 0.188 ± 0.089 | +0.620 ± 0.338 | **0.471 ± 0.192** |
| Hebbian | 0.135 ± 0.096 | 0.255 ± 0.099 | +0.649 ± 0.348 | 0.340 ± 0.093 |
| MLP | 0.207 ± 0.136 | 0.182 ± 0.124 | +0.838 ± 0.198 | 0.363 ± 0.158 |
| mod_hebbian | 0.212 ± 0.114 | 0.141 ± 0.082 | +0.755 ± 0.243 | 0.343 ± 0.146 |

ESN-prey-evades-by-darting profile persists (highest path straightness). But no pairwise MWU clears BH at n=10 (all p ≥ 0.24, all BH ≥ 0.61). The v3 n=20 ESN-vs-Hebbian path-straightness BH=0.012 finding *does not replicate* at n=10. Whether this is the smaller sample or the v4 saturation regime washing out kinematic signal is open.

### 16.3 What v4 changed about the v3 story

**Hebbian disengagement: vanished.** The single largest qualitative shift between v3 and v4. v3 partial n=20: Hebbian min=0.15, mean=0.49, std=0.21 (heavy-left-tail with 10/20 reps below 0.50 — the "disengagement regime"). v4 partial n=10: Hebbian min=0.55, mean=0.875, std=0.148 — *zero disengagement runs*, all 10 catch above 0.55.

This puts the v3 "Hebbian variance is a substrate-level finding" claim on much weaker ground. The v3 framing required ruling out "the variance is an optimizer artifact" — but the variance regime *disappears entirely* when you give CMA-ES a continuous fitness signal on both sides. The v3 §6.5 paragraph claiming plasticity destabilises the *evolutionary* process is contradicted at the level of the binary phenomenon it was based on.

The honest revision: **Hebbian inter-replicate variance was a binary-fitness-cliff artifact, not a substrate property.** v3 underestimated how badly rank-noise from a 1-unit fitness gap distorted CMA-ES covariance updates when individual trial outcomes are themselves noisy. With shaping, plastic individuals get a usable gradient and disengagement evaporates.

**MLP no longer wins partial mode.** v3 n=20: MLP 0.77, ESN 0.69, Hebbian 0.66 (the "memory is a crutch" framing). v4 n=10: mod_hebbian 0.92, Hebbian 0.875, ESN 0.865, MLP 0.855 — MLP is now *last* by mean, though no pairwise difference is significant. The v3 slide-3 falsification ("MLP should fall behind under partial observability") gets re-falsified — but the new ordering isn't statistically defensible either. The cleanest claim is **substrates are indistinguishable on catch rate**, full stop.

**Behavioural PERMANOVA: weakened.** v3 n=20 had BH=0.022 (later revised to BH=0.066 after the BH bug fix). v4 n=10 4-way has BH=0.120. Some of this is n shrink; some is that the behavioural signal v3 was detecting was largely Hebbian's catch-rate gap pulling its centroid away. With that gap closed under shaping, the omnibus weakens.

**Morphology PERMANOVA: directionally up.** v3 partial n=20 predator-morphology VR=0.04. v4 partial n=10 4-way VR=0.136 (3.4× higher). p=0.133 — not significant but VR is moving the right direction with the v4 controls. n=20 is the test.

**Lesion: stronger.** v3 Hebbian Δ=+0.498 → v4 Δ=+0.855. v3 ESN Δ=+0.627 → v4 Δ=+0.825. Both close to maximal. With catch rates near 0.87 and lesioned floors at 0.02-0.04, the load-bearing-ness of memory is even more decisive in v4 than v3.

**Opp-id, swap, tournament: unchanged.** Robust findings that survived v2 → v3 audit → v4 substrate-set expansion. These are the project's most defensible claims.

### 16.4 The mod_hebbian puzzle — RESOLVED 2026-06-01

After wiring `lesion_modulation` into the analysis main loop and adding `probe_modulation_scale`, the puzzle decomposes cleanly. n=10 partial, `results_v4_headline/`:

| Manipulation | mod_hebbian catch | Δ |
|---|---|---|
| Intact                                                          | 0.920 | — |
| Freeze plasticity (W1 frozen, R unused)                         | 0.860 | +0.060 |
| Pin R=1 (modulation gate disabled, plasticity rule still runs)  | 0.200 | **+0.720** |

**Modulation_scale probe**: |scale| mean = 0.745, range −1.349…+1.296 across 10 reps; only 2/10 have |scale|<0.2. Gates are *not* silenced.

This rejects Reading B and refines Reading A. The clean reading:

> mod_hebbian evolved policies where (i) the *initial weights* alone are already sufficient as a static MLP-like policy (freezing plasticity drops catch only to 0.86, near the actual MLP baseline of 0.855), and (ii) the modulation gate is *structurally* relied upon to keep plasticity quiet most of the time. Pinning R=1 lets plasticity run at full unmodulated strength and destroys the working initial weights, dropping catch to 0.20. The modulation gate's evolved job is to *suppress drift*, not to *drive* learning. Evolution found a "plasticity is a hazard, modulation suppresses the hazard" attractor.

Contrast plain Hebbian (Δ=+0.855 on plasticity-freeze): there evolution assumes plasticity is always on at full strength, so the initial weights *alone* don't work — within-trial weight changes are integral to the policy. Two qualitatively different adaptation strategies emerge from substrates that differ only by a single gating gene.

This is now the strongest single v4 finding. The fact that a one-gene change in the substrate produces two distinct evolutionary attractors (plasticity-as-driver vs plasticity-as-hazard-and-modulation-as-suppressor) is a real positive — and arguably the only formally-significant qualitative substrate distinction in the entire dataset.

Implementation notes: `analysis.py:lesion_eval(mode='lesion_modulation')` sets `pred.network.lesion_freeze_modulation = True`, which makes `forward()` pin R=1 while still computing dW. `probe_modulation_scale(pred_g)` instantiates the controller from the genome and reads the sigmoid-squashed gate value. Both are now called from `main()` and reported in `summary.txt`. CSV is `modulation_scale.csv` per analysis run.

### 16.5 The new problem — saturation regime

v3 partial: catch rate ≈ 0.69, contestable middle visible. v4 partial: catch rate ≈ 0.87, predator dominant. The fitness shaping that fixed the Hebbian variance bug also tipped the predator/prey balance — predators get a continuous gradient *everywhere*, prey gradient only kicks in once they're escaping, so predators learn faster.

At 0.87 catch, the substrate signal lives in the small differences between near-ceiling catch rates, and at n=10 the noise on those differences swamps any real effect. This is why every pairwise test is BH-non-significant. The v3 "0.49 vs 0.77" gap (which was misleading per §16.3) had at least the merit of being measurable; the v4 "0.855 vs 0.920" gap is below the noise floor for n=10.

**The cleanest recovery is `PP_PRED_SPEED_FACTOR=0.85` recalibration.** v3 used 0.9. At 0.85 the predator's handicap deepens, catch rate should drop toward 0.65-0.70, and the substrate signal becomes detectable. Smoke: 5 reps per controller at 0.85, look at the resulting catch-rate distribution before committing to a full n=20 sweep. **(Superseded by §16.7: the 0.85 smoke did *not* de-saturate — mean ~0.85, MLP/mod still ~0.90 — so the n=20 headline ran at 0.9.)**

The lesson generalises: **fixing one balance lever (fitness) tipped another (catch rate).** This is exactly the "bistable near the transition" pattern CLAUDE.md warned about. Future v5 should treat the predator handicap as something to *recalibrate after every major selection-pressure change*, not as a fixed constant.

### 16.6 Honest synthesis post-v4-n=10

The cleanest read of the v4 dataset, stripped of optimism:

> *Across four memory substrates (Hebbian, modulated Hebbian, ESN, MLP) under continuous-gradient fitness shaping, per-replicate ESN reservoirs, 3-episode evaluation, randomized obstacles, stat-budget T=2.5, and sensor-flip non-stationarity at n=10 partial: catch rate is saturated near 0.87 and statistically indistinguishable across all four controllers. Morphology is null at n=10. Behavioural PERMANOVA is borderline non-significant (BH=0.120). The v3 "Hebbian disengagement" regime has vanished — that variance was a binary-fitness-cliff artifact, not a substrate property. The robust v2/v3 findings (memory is causally used per lesion, opponent-agnostic per opp-id, controller > body per swap, predators generalise per tournament) replicate cleanly across all four substrates. The novel v4 finding is that modulated-Hebbian's plasticity lesion barely hurts (Δ=+0.060 vs plain Hebbian's +0.855) — the modulation gate or the evolved initial weights are doing the work, not the within-trial plasticity, and the differential requires the lesion_modulation probe (implemented but not yet wired into the analysis main loop) to disambiguate.*

What this leaves open:
- Whether the catch-rate saturation is masking a real substrate signal (requires `PRED_SPEED_FACTOR` recalibration + n=20 to test; `results_v4_recal085/` 5-rep smoke at `PP_PRED_SPEED_FACTOR=0.85` is running).
- ~~Whether mod_hebbian's plasticity-lesion-resilience is reading A or B~~ — **resolved 2026-06-01**, Reading A refined; see §16.4.
- ~~Whether the trajectory-PERMANOVA gen-25 prey spike from v3 §14.2 replicates under v4 controls~~ — **yes, replicates cleanly** (prey gen-25 F=5.72, p=0.001, VR=0.477) *and* shows a novel predator gen-25 / gen-50 spike (F=3.04/2.83, p=0.002/0.007). Bug H (analysis_trajectory regex) fixed in passing.
- ~~Whether the v3 ESN-vs-Hebbian path-straightness MWU finding re-appears at v4 n=20~~ — **yes (2026-06-02): ESN vs Hebbian BH=0.004 at v4 n=20** (it was absent at v4 n=10). See §16.7.

The talk's framing for v4 should now be:

> **null on bodies-at-saturation, null on behaviour-at-saturation, robust on memory-as-causal-but-opponent-agnostic, transient morphology divergence at gen 25 for both prey and predator (trajectory PERMANOVA), *and* a novel finding that a single gating gene (modulation_scale) flips evolution between two qualitatively distinct adaptation attractors — plain Hebbian self-organises into "plasticity drives the policy, within-trial weight updates are integral" (lesion Δ=0.86), while modulated Hebbian self-organises into "plasticity is a hazard, the gate suppresses it, and static initial weights do the work" (lesion Δ=0.06, but pinning R=1 unleashes plasticity and catastrophically drops catch to 0.20).**

### 16.7 n=20 update (2026-06-02) — supersedes §16.2–§16.6 where they conflict

The reps 10–19 extension landed (still `PP_PRED_SPEED_FACTOR=0.9`; the `results_v4_recal085/` n=5 smoke at 0.85 showed 0.85 does **not** de-saturate — mean catch ~0.85, MLP/mod_hebbian still ~0.90 — so the headline stayed at 0.9). The full canonical pipeline was re-run at n=20 (`analysis/partial`; n=10 preserved at `analysis/partial_n10`). All PERMANOVAs use standardized features (change 1.12).

**Replicates cleanly from n=10 (the robust spine):**
- **Catch rate, three core substrates indistinguishable:** ESN 0.845, Hebbian 0.832, MLP 0.872; all pairwise MWU BH > 0.69. mod_hebbian 0.925 is now *raw*-significant above ESN/Hebbian (p≈0.045) but does **not** survive BH (0.136).
- **Lesion:** Hebbian 0.832→0.092 (Δ +0.74), ESN 0.845→0.025 (Δ +0.82). mod_hebbian freeze-plasticity 0.925→0.887 (Δ +0.04); modulation pinned (R=1) → 0.140. Memoryless MLP ties the intact memory substrates (0.872) ⇒ memory *used* by the evolved policy, not *required* by the task.
- **Opp-id ≈ 0** (all |Δ| ≤ 0.014, tighter than n=10). **Controller > body** (Δctrl 0.70–0.84 > Δbody 0.40–0.50). **Tournament home advantage tiny** (|Δ| ≤ 0.026). **Morphology null** (prey p=0.70).

**Two genuine shifts at n=20:**
1. **Path-straightness (kinematics) is now significant.** ESN 0.453 vs Hebbian 0.252, Mann–Whitney **BH=0.004** — the v3 n=20 ESN-vs-Hebbian finding *re-appears* (absent at v4 n=10). ESN-vs-MLP remains ns (BH=0.10). The surviving substrate signal is in *how* the prey moves, not *whether* it is caught.
2. **Behavioural PERMANOVA tightened from null to borderline.** 4-way standardized: F=2.48, p=0.011, **BH=0.033 (significant)** — but substantially mod_hebbian-driven (its catch-rate edge). The **3-way (ESN/Hebbian/MLP)** is F=2.31, raw p=0.047, **BH≈0.13 (not significant)**, and what little separation exists is **time-to-catch** (MLP 226 < ESN 257 < Hebbian 276 steps), not catch rate or separation (both near-identical). "Behaviour converges" survives BH for the three core substrates, but as a *borderline non-significant* result, not the clean n=10 null.

**Predator morphology PERMANOVA**: standardized p=0.088 at n=20 (was 0.178 at n=10) — trending with power but still not significant.

**Trajectory PERMANOVA at n=20** (still **un-standardized** — `analysis_trajectory.py:_permanova`; treat magnitudes as provisional): predator transient divergence at gen 25 (F=5.19, p=0.001) and gen 50 (F=5.05, p=0.001), gone by gen 75; prey very strong at gen 25 (F=9.15, p=0.001, VR=0.36) **plus a new sustained low-level divergence gen 75–175** (p=0.004–0.019) that the n=10 data did not show. Per-checkpoint p-values are not multiplicity-corrected; the gen-25 spike and the prey cluster look robust regardless.

**Net:** the headline story is unchanged and slightly *stronger* — convergence on body and catch performance, memory causally load-bearing, opponent-agnostic — with the trajectory/kinematics difference now a BH-significant result (ESN vs Hebbian) rather than a hint. The one honest softening: behaviour is no longer a pristine null (borderline at n=20, in chase timing). Open follow-up: standardize `analysis_trajectory.py` to confirm the sustained-prey divergence isn't a single-trait scaling artifact.

