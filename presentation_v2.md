---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section { font-size: 24px; padding: 40px 60px; }
  h1 { font-size: 38px; color: #1a3a52; }
  h2 { font-size: 30px; color: #1a3a52; }
  .small { font-size: 18px; color: #555; }
  .tiny  { font-size: 15px; color: #777; }
  .punch { color: #b03030; font-weight: bold; }
  .good  { color: #2a7a3a; font-weight: bold; }
  img[alt~="center"] { display: block; margin: 0 auto; }
  table { font-size: 20px; }
  pre   { font-size: 16px; line-height: 1.25; }
  footer { font-size: 14px; }
footer: "Memory substrates in predator–prey co-evolution · CS765"
---

# When the brain doesn't matter
## Memory substrates in predator–prey co-evolution

A null result, earned — and what it taught us about building the right environment.

<span class="small">CS765 · *Modelling Minds* · Hebbian vs ESN vs MLP under coevolutionary selection</span>

---

# Background & motivation

**The biological precedent.** Predator–prey arms races are *the* canonical example of coevolution — cheetah↔gazelle, owl↔mouse. The arms race shapes *bodies* (speed, maneuverability) **and** *brains* (attention, memory, prediction) *together*. Embodied-cognition thesis: body and brain co-evolve as one cognitive system.

**Why memory substrate is a real question.** Different memory mechanisms make different commitments:

- **Hebbian** plasticity *(Hebb, 1949)* — adapts within a lifetime; potentially flexible.
- **Echo state networks** *(Jaeger, 2001)* — fixed reservoir, evolved readout; recurrent state without plasticity.

These look interchangeable in textbooks. Are they interchangeable under *evolutionary* selection?

**Why MLP (the control we added):** lets us decompose "does memory matter?" from "does the *kind* of memory matter?" — a clean ablation against a memoryless baseline.

<span class="small">Coevolution loop draws on hall-of-fame archives (Rosin & Belew, 1997) to prevent disengagement.</span>

---

# The question and the setup

<div style="display:flex; gap:30px;">
<div style="flex:1.1;">

**Three controllers, equal-sized CMA-ES search**

| Controller | Memory mechanism |
|---|---|
| **Hebbian** | Per-neuron plasticity (within-episode) |
| **ESN** | Fixed reservoir, recurrent state |
| **MLP** | None — memoryless control |

**Setup, 30 seconds:** 2D arena · separate predator & prey populations · CMA-ES + hall-of-fame · **paired seeds across architectures** for paired stats.

**Predictions** (so the null has something to land against):
- Hebbian → higher *within-replicate* variance
- ESN → lowest, steadiest exertion + hardest turning
- MLP → fall behind under partial observability

</div>
<div style="flex:0.9;">

![w:430 center](results/analysis/full/chases/esn_rep0.gif)

<span class="tiny">Live chase · ESN predator (red) vs prey (blue) · full observability</span>

</div>
</div>

---

# Implementation

<div style="display:flex; gap:25px;">
<div style="flex:1.15;">

**Stack:** Python 3 · NumPy · **DEAP** (CMA-ES) · **Gymnasium** (env wrapper) · multiprocessing (`spawn`) · TensorBoard

**Genome** (flat `float32`, ~150-dim across all three architectures):
```
[ 5 body genes | controller network genes ]
   speed, turn,    Hebbian: 142  (W1 + plasticity rule per neuron)
   sensor range,   ESN:     215  (sparse reservoir + readout)
   body size,      MLP:     146  (two-layer weights + biases)
   catch radius
```

**Duck-typed controller contract** (registry in `simulation.py`):
```python
class HebbianNetwork:
    def __init__(self, genome, n_in, n_hid, n_out): ...
    def forward(self, x) -> np.ndarray:             ...
    def reset_state(self):                          ...
    @staticmethod
    def genome_size(n_in, n_hid, n_out) -> int:    ...
```
Drop in a new controller → register `(class, hidden_size)` → joins the comparison.

</div>
<div style="flex:0.95;">

![w:450 center](results/analysis/gym_snapshot.png)

<span class="tiny">Runtime view · ESN champions, partial obs · grid + obstacles + trails + heading arrows + HUD</span>

</div>
</div>

<span class="small">**Scale:** 30 runs (3 controllers × 2 modes × 5 paired replicates) · ~20 min each · ~10 h on an M4 Pro.</span>

---

# Bump #1 · "The predator just always wins"

Symmetric chasers in a walled arena → catch rate pegged at 1.0, no fitness gradient, coevolution *disengages*.

**Fix — four levers, all needed:** observability occlusion · stamina (sprint/recover floor) · obstacles for cover · predator speed handicap (`PRED_SPEED_FACTOR = 0.9`).

**Payoff:**

- **Full mode:** catch ≈ **0.98** — still saturated (perfect info means the predator always corners the prey).
- **Partial mode:** catch ≈ **0.70** — a fitness gradient exists. Still predator-favored (ideal ~0.5), but workable.

![h:280 center](results/analysis/full/story_figure.png)

> **Lesson:** coevolution needs a game that's winnable for *both* sides. Partial mode is the only condition with variance to detect.

---

# Bump #2 · Hebbian's variance *is* a signal (n=20)

![h:280 center](results/analysis/partial/fitness_bands.png)

Hebbian's std-band is visibly the widest. Bootstrap 95% CI at n=20: Hebbian **[0.40, 0.58]** · ESN [0.69, 0.80] · MLP [0.71, 0.83]. Per-replicate std: Hebbian **0.21**, ESN 0.13, MLP 0.14. With more replicates the disengagement regime became unmistakable: **10/20 Hebbian runs catch below 0.50** (range 0.15–0.45 — predator body = elite, policy = lazy); the other 10 catch 0.50–0.85.

> **Substrate-level finding, not a stats footnote:** plasticity makes the *evolutionary* process noisier. The feature meant to make Hebbian more adaptive **destabilises coevolutionary dynamics** — disengagement is a **regime**, not an outlier rate.

<span class="small">Mean Hebbian partial catch: 0.61 (n=5) → 0.57 (n=10) → **0.49** (n=20). The gap from MLP **widened** as more replicates exposed more disengagement runs.</span>

---

# Same bodies, different hunters (n=20, partial mode)

<div style="display:flex; gap:20px;">

![h:280](results/analysis/partial/trait_pca_pred.png)
![h:280](results/analysis/partial/trait_pca_prey.png)

</div>

| Test (BH-corrected) | n=5 *p* | n=10 *p* | **n=20 *p*** | Variance ratio (n=20) |
|---|---|---|---|---|
| Predator morphology | 0.12 | 0.054 | **0.540** | **0.04** (collapsed) |
| Prey morphology | 1.00 | 1.00 | **1.00** | 0.01 |
| **Behaviour (3 features)** | 0.34 | 0.010 | **0.001** ✓ | **0.45** |

**Morphology: solid null** — VR shrank with n, classic small-sample-noise signature. **Behaviour: solid positive** — F-stat tripled (4.1 → 12.9), p < 0.001.

> <span class="punch">The substrates share bodies. They hunt differently.</span> And the most surprising line in the catch-rate table: **MLP 0.77 > ESN 0.75 > Hebbian 0.49** — the memoryless baseline *wins* partial mode.

---

# Bump #3 · So we asked *what's actually shared* (n=20)

## Test A — Lesion the memory

Freeze Hebbian plasticity / scramble ESN reservoir state. **Third bar shows the random-predator floor:**

![h:300 center](results/analysis/partial/lesion_results.png)

| Controller | Intact | Lesioned | Random-pred floor |
|---|---|---|---|
| ESN | 0.75 | **0.04** | 0.02 |
| Hebbian | 0.49 | **0.05** | 0.01 |

The lesioned bar **collapses to the random floor.** Without memory, the rest of the controller does almost nothing.

<span class="good">Memory IS causally load-bearing</span> — even though MLP (no memory) reaches comparable catch rates. The memory-bearing controllers *use* their memory; they just don't *need* it to compete.

---

# Bump #3 · Test B — The opponent-identity test (n=20)

> Mid-episode, swap the prey's *evasion controller* for a different replicate's. **Body held fixed.**

![h:280 center](results/analysis/partial/opponent_identity.png)

**Logic:** if memory were used to *model the specific opponent*, swapping the opponent should be confusing. **Result:** mean Δ ∈ [−0.02, +0.04] across all three controllers, error bars overlap completely.

> **Occlusion-bridging,** not opponent-modelling. The memory holds "last-seen bearing → sweep when hidden." A short-term, **opponent-agnostic** state-estimator. All three substrates solve it equally well — and Hebbian's plasticity is never *demanded*.

---

# The synthesis — what the memory actually does

<div style="display:flex; gap:25px; align-items:center;">
<div style="flex:1.05;">

![w:520 center](results/analysis/partial/occlusion_bridging.png)

</div>
<div style="flex:0.95;">

<br>

# <span class="punch">Evolution won't differentiate on a capability the environment never tests.</span>

<br>

# <span class="punch">We built a harder arena, not a different problem.</span>

<br>

<span class="small">Lesion → memory is causal. Opponent-identity test → memory is *opponent-agnostic*. The image: predator with prey hidden behind cover, steering toward the **last-seen bearing**. That's all three substrates do — equally well.</span>

</div>
</div>

---

# Reality check — and the substrate signal that survives FDR

![h:240 center](results/analysis/partial/kinematics.png)

**Matches life:** catch rates in mammalian-carnivore band · prey slower + more maneuverable than predator — **gazelle template**. **One prediction lands at n=20:** ESN prey evolve a distinct evasion style — *low exertion, high turn rate, **and** high path straightness*. **Mann-Whitney U on path straightness:** ESN vs Hebbian p=0.005, ESN vs MLP p=0.028 — **both survive 3-test BH correction.**

> Not "tight circling" (the original framing) — **high-frequency micro-steering with directional commitment.** Fast darting along a chosen escape line, not curving in place.

**Where it breaks — same logic as the synthesis:** turn-autocorrelation ≈ 0.75 across all three (panel 3) — smooth predictable arcs, not protean jinks. Unpredictability only pays against a *predictor.* Our predators are simple last-bearing trackers. **No predictor → no selection pressure for erratic prey.**

---

# What we'd do differently — and the takeaway

**We pushed to n=20.** The marginal n=10 morphology PERMANOVA (BH=0.054) did **not replicate** — at n=20 it's BH=0.54 with VR collapsing to 0.04. Honest report: the n=10 signal was noise. The behavioural PERMANOVA *did* replicate (BH=0.001) and grew in effect size. **Power was the right call; one of the findings it bought us was discovering which finding wasn't real.**

**Real fix going forward:** a task that *demands* a longer memory horizon — occlusion-duration sweep, or within-episode non-stationarity — and **re-evolve** under that demand. Generalising trained champions is not enough; we need selection pressure that asks the question.

<br>

# <span class="punch">A null isn't a failure.</span>
# <span class="punch">It told us the *environment*, not the *brain*, was the bottleneck.</span>

<span class="small">To make evolution reveal a capability, you must build an environment that *demands* it — not just one that's harder.</span>

---

<!-- _paginate: false -->

# Thank you · Questions?

<span class="small">References: Hebb (1949) · Jaeger (2001) · Rosin & Belew (1997) · Wilson et al. (2018) on cheetah/impala kinematics. Back-pocket figures: tournament, body-vs-controller swap, fitness curves, evolution montages — all in `results/analysis/`.</span>

---

<!-- _paginate: false -->
<!-- _class: lead -->

# Appendix

---

# Appendix · Sensor encoding (how the controller "sees")

Every controller receives **7 sensors** per step:

| # | Sensor | Range |
|---|---|---|
| 0 | Distance to opponent | [0, 1] (1 = max range / occluded) |
| 1 | sin(bearing to opponent) | [-1, 1] |
| 2 | cos(bearing to opponent) | [-1, 1] |
| 3 | NS wall proximity | [0, 1] |
| 4 | EW wall proximity | [0, 1] |
| 5 | Own speed | [0, 1] |
| 6 | Stamina reserve | [0, 1] |

**Partial mode** zeros out sensors 0–2 beyond a distance cutoff *and* whenever an obstacle blocks the line of sight (`segment_blocked`). The controller has to *remember* the last-seen bearing — this is where memory pays off.

---

# Appendix · Per-replicate variance breakdown (partial, n=20)

| Controller | Mean catch | Bootstrap 95% CI | Pattern |
|---|---|---|---|
| Hebbian | **0.49** | [0.40, 0.58] | right-skewed: 10/20 disengaged (0.15–0.45), 10/20 normal (0.50–0.85) |
| ESN | 0.75 | [0.69, 0.80] | unimodal (range 0.50–1.00) |
| MLP | **0.77** | [0.71, 0.83] | unimodal (range 0.45–0.95) — *highest* in partial |

**The marginal n=10 morphology PERMANOVA (BH=0.054) did not replicate at n=20** (BH=0.540, variance ratio collapsed 0.20 → 0.04). Classic small-sample-noise signature.

<span class="small">Source: `results/analysis/partial/{summary.txt, behaviour.csv}`</span>

---

# Appendix · Kinematic features — raw per-replicate (partial, n=20)

| Controller | Exertion | Turn rate | Turn-autocorr | Path-straightness |
|---|---|---|---|---|
| **ESN (n=20)** | **0.24** ± 0.16 | **0.19** ± 0.13 | 0.78 ± 0.13 | **0.49** ± 0.18 |
| Hebbian (n=20) | 0.34 ± 0.11 | 0.10 ± 0.09 | 0.74 ± 0.30 | 0.32 ± 0.17 |
| MLP (n=20) | 0.29 ± 0.12 | 0.12 ± 0.09 | 0.77 ± 0.16 | 0.36 ± 0.14 |

**Pairwise Mann-Whitney U (3-test BH corrected):**

| Feature | ESN vs Heb | ESN vs MLP | Heb vs MLP |
|---|---|---|---|
| Exertion | p=0.19 | p=0.51 | p=0.13 |
| Turn rate | p=0.020 | p=0.13 | p=0.33 |
| **Path straightness** | **p=0.005** ✓ | **p=0.028** ✓ | p=0.42 |

**Path straightness is the formally-significant substrate difference.** ESN evolves *straighter* escape paths than Hebbian or MLP — fast directional darting, not circling.

<span class="small">Source: `results/analysis/partial/kinematics.csv`. Computed from 12 trials per champion.</span>

---

# Appendix · Cross-architecture tournament (partial)

![h:480 center](results/analysis/partial/tournament.png)

Home-advantage Δ near zero across the board: predators do about as well against other architectures as their own. Strategies generalise — further evidence the substrate isn't being differentially exploited.

---

# Appendix · Body vs controller swap (partial)

![h:480 center](results/analysis/partial/swap.png)

Randomising the *controller* hurts ~2× more than randomising the *body* — across all three architectures. The brain does more work than the body in this task.

---

# Appendix · Full-mode story figure

![h:520 center](results/analysis/full/story_figure.png)

---

# Appendix · Partial-mode story figure

![h:520 center](results/analysis/partial/story_figure.png)

---

# Appendix · Evolution montage (Hebbian rep 0)

![h:480 center](results/hebbian_rep0/creatures/evolution_montage.png)

Champion creature cards every 25 generations — morphology drift over the run.
