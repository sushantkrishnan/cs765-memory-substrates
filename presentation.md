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
  .punch { color: #b03030; font-weight: bold; }
  .good { color: #2a7a3a; font-weight: bold; }
  img[alt~="center"] { display: block; margin: 0 auto; }
  table { font-size: 20px; }
  footer { font-size: 14px; }
footer: "Memory substrates in predator–prey co-evolution · CS765"
---

# When the brain doesn't matter
## Memory substrates in predator–prey co-evolution

A null result, earned — and what it taught us about building the right environment.

<span class="small">CS765 · *Modelling Minds* · Hebbian vs ESN vs MLP under coevolutionary selection</span>

---

# The question (and the setup)

**Three controllers, equal-sized CMA-ES search problems**

| Controller | Memory mechanism | Role |
|---|---|---|
| **Hebbian** | Per-neuron plasticity — *within-episode* weight changes | "Adaptive memory" |
| **ESN** | Fixed sparse reservoir, evolved readout — recurrent state | "Fixed memory" |
| **MLP** | None — pure feedforward | Control: *does memory matter at all?* |

**Setup, 30 seconds:** 2D arena · separate predator & prey populations · CMA-ES + hall-of-fame coevolution · **paired seeds across architectures** so the stats are paired.

**Core question:** *does the kind of memory select for different bodies and behaviours?*

---

# Predictions (so the null has something to land against)

- **Hebbian →** higher *within-replicate* behavioural variance — individually flexible
- **ESN →** lowest, steadiest exertion + hardest sustained turning — energetically consistent
- **MLP →** ceiling-limited; should fall behind under partial observability

<br>

> Three substrates. Three falsifiable signals. Now we have to actually get the coevolution to *work*.

---

# Bump #1 · "The predator just always wins"

**Symmetric chasers in a walled arena →** catch rate pegged at 1.0, no gradient, coevolution stalls (*disengagement*).

**Fix — four levers, all needed:**
- Partial-observability occlusion (line-of-sight cutoff)
- Stamina with sprint/recovery + floor
- Obstacles for physical cover
- Predator speed handicap (`PRED_SPEED_FACTOR = 0.9`)

![h:340 center](results/analysis/full/story_figure.png)

---

# Bump #1 · Payoff (and the honest framing)

- **Full mode:** catch rate ≈ **0.98** — still saturated. Perfect information means the predator always corners the prey.
- **Partial mode:** catch rate ≈ **0.70** — a fitness gradient exists. (Still predator-favored; ideal would be ~0.5.)

**Lesson:**

> Coevolution needs a game that's winnable for *both* sides.
> **Partial observability is the only condition with variance to detect.**

---

# Bump #2 · Hebbian's variance *is* a signal

Inter-replicate standard deviation, partial mode:

| Controller | std(catch_rate) across replicates |
|---|---|
| Hebbian | **~0.24** |
| ESN | ~0.14 |
| MLP | **~0.08** |

One in five Hebbian runs is a "disengagement outlier" — predator evolves a great *body* but a lazy *policy*; prey escapes.

**This is a substrate-level finding, not a stats footnote:**
> Plasticity makes the *evolutionary* process noisier. The very feature meant to make Hebbian more adaptive *destabilises coevolutionary dynamics.*

<span class="small">(Drop the outlier and Hebbian partial catch rises 0.61 → 0.70, on par with ESN/MLP. n=5 was always tight — we'll come back to this.)</span>

---

# The null — predator morphology

![h:380 center](results/analysis/partial/trait_pca_pred.png)

**PERMANOVA, partial mode** · pseudo-F = 1.62 · *p* = 0.12 · variance ratio 0.27 · **n.s.** after BH correction.
Best signal across the whole grid — and it still doesn't clear the bar.

---

# The null — prey morphology + behaviour

![h:340 center](results/analysis/partial/trait_pca_prey.png)

| Test (partial mode) | *p* (BH-adj) | Verdict |
|---|---|---|
| Predator morphology | 0.12 | n.s. |
| Prey morphology | 1.00 | n.s. |
| Behaviour (3 features) | 0.34 | n.s. |

<span class="punch">Hebbian ≈ ESN ≈ MLP.</span> Did we waste our time?

---

# Bump #3 · So we asked *why* they're identical

## Test A — Lesion the memory

Freeze Hebbian plasticity / scramble ESN reservoir state mid-trial:

![h:340 center](results/analysis/partial/lesion_results.png)

| Controller | Intact | Lesioned | Δ |
|---|---|---|---|
| Hebbian (partial) | 0.61 | 0.05 | **+0.56** |
| ESN (partial) | 0.76 | 0.03 | **+0.73** |

<span class="good">Memory IS causally load-bearing.</span> Evolution found it. Evolution exploits it.

---

# Bump #3 · Test B — The opponent-identity test

> Mid-episode, swap the prey's *evasion controller* for a different replicate's. **Body held fixed.**

**The logic:** if memory were used to *model the specific opponent*, swapping the opponent should be confusing.

**The result:** ~0 disruption. For all three controllers.

**So what is the memory actually doing?**

> **Occlusion-bridging.** "Steer to last-seen bearing, sweep when hidden."
> A short-term state-estimator. Opponent-agnostic.
> All three substrates solve that equally well — and Hebbian's plasticity is never *demanded*.

---

# The synthesis

<br>

# <span class="punch">Evolution won't differentiate on a capability the environment never tests.</span>

<br>

# <span class="punch">We built a harder arena, not a different problem.</span>

<br>

<span class="small">The null isn't "memory doesn't matter" — the lesion proves it does. The null is: *this task doesn't separate the substrates because it doesn't ask the question their differences would answer.*</span>

---

# Reality check — where it matches life

- Catch rates land in the **mammalian-carnivore band**.
- Prey evolves slower + more maneuverable than predator — the **gazelle template**.
- And one directional signal *does* land: **ESN prey use the lowest, steadiest exertion + hardest sustained turning** — exactly our slide-2 ESN prediction. Just not at significance with n=5.

![h:300 center](results/analysis/partial/chases/esn_rep0.gif)

<span class="small">ESN prey, partial-observability chase — energetically consistent, tight circling.</span>

---

# Reality check — where it breaks (same logic as slide 9)

**Prey never evolve *unpredictability*.** Turn-autocorrelation ≈ 0.75 — smooth predictable arcs, not protean jinks.

**Why? Same principle as the substrate null:**

> Unpredictability only pays against a *predictor.*
> Our predators are simple **last-bearing trackers** (we proved this with the opponent-identity test).
> **No predictor → no selection pressure for erratic prey.**

Other gaps: single predator vs single prey · no flocking/herding · no lifetime learning across generations · simplified 2D kinematics.

> The model captures **kinematics** but not the arms-race **psychology**.

---

# What we'd do differently — and the takeaway

**Highest-leverage fix:** n ≥ 10 partial replicates. The Hebbian variance story and the ESN-exertion directional signal both deserve a real power budget.

**Real fix:** a task that *demands* a longer memory horizon — occlusion-duration sweep, or genuine within-episode non-stationarity — and **re-evolve** under that demand. Generalising trained champions is not enough; we need selection pressure that asks the question.

<br>

# <span class="punch">A null isn't a failure.</span>
# <span class="punch">It told us the *environment*, not the *brain*, was the bottleneck.</span>

<span class="small">To make evolution reveal a capability, you must build an environment that *demands* it — not just one that's harder.</span>

---

<!-- _paginate: false -->

# Thank you

Questions?

<span class="small">Back-pocket figures: tournament, body-vs-controller swap, fitness curves, evolution montages — all in `results/analysis/`.</span>

---

<!-- _paginate: false -->
<!-- _class: lead -->

# Appendix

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
