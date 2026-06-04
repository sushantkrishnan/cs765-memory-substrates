# Presentation Outline — Memory Substrates in Predator-Prey Co-evolution

**Format:** ~10 minute course/academic talk
**Frame:** Lean into the null result, told as an educational "here are the bumps we hit and how we solved them" story. Each bump peels back a layer until the null becomes understandable. Reality-check beat near the end: how the model *does* and (largely) *doesn't* match real predator-prey dynamics.

**Spine:** The bumps must *build toward the null*, not be a list of war stories. By the end the null should feel inevitable and explained — "the environment, not the brain, was the bottleneck."

**Emotional low point:** Slide 4 (the null) — tension builds through slides 1-3, releases in slide 5.

---

## Slide 1 — The question + the setup (~1.5 min)
- **Three controllers, equal-sized genome search:**
  - **Hebbian** — per-neuron plasticity, within-episode weight changes
  - **ESN** — fixed sparse reservoir, evolved readout, recurrent state
  - **MLP** — no plasticity, no recurrence (the "does memory matter at all?" control)
- **30-second methods beat:** 2D arena, separate predator & prey populations, CMA-ES + hall-of-fame coevolution, paired seeds across architectures so we can do paired stats. One arena screenshot.
- **Core question:** does the *kind* of memory select for different bodies and behaviours? MLP separates "does memory matter" from "does the *kind* matter."
- **Predictions with observable signals** (so slide 4 has something to land against):
  - Hebbian → higher *within-replicate* behavioural variance (flexible)
  - ESN → lowest, steadiest exertion + hardest sustained turning (energetically consistent)
  - MLP → ceiling-limited; should fail under partial observability

## Slide 2 — Bump #1: "the predator just always wins" (~1.5 min)
- Symmetric chasers → catch rate pegged at 1.0, no fitness gradient, coevolution stalls (disengagement).
- **Fix:** observability occlusion + stamina/pacing + obstacles for cover + predator speed handicap.
- Payoff: full mode ~0.98 (still saturated) vs partial mode ~0.70 — a gradient exists in partial mode, though it's still predator-favored (ideal would be ~0.5).
- **Lesson:** coevolution needs a game that's winnable for *both* sides, and *partial observability is the only condition with variance to detect.*

## Slide 3 — Bump #2: Hebbian's variance is itself a signal (~1 min)
- Reframe (not an apology): Hebbian shows std ~0.24 across replicates vs MLP ~0.08. One in five Hebbian runs is a "disengagement outlier" — predator evolves a great body but a lazy policy; prey escapes.
- **This is a substrate-level finding, not just a stats footnote**: plasticity destabilises the coevolutionary dynamics. The very feature meant to make Hebbian *more* adaptive makes the *evolutionary* process noisier.
- Drop the outlier and Hebbian partial catch rises ~0.61 → 0.70, on par with ESN/MLP — which sets us up for slide 4.
- **Aside:** n=5 was always going to be tight for paired stats; flag now, fix on slide 7.

## Slide 4 — The null (~1 min) — LOW POINT
- **Show the picture:** trait PCA panels (`trait_pca_pred.png` / `trait_pca_prey.png`) side by side with PERMANOVA verdicts overlaid.
- After all that machinery: **no significant** morphological/behavioural difference by memory type (permutation test, FDR-corrected, n.s. in both modes; best signal: partial predator-morphology p≈0.12, variance ratio 0.27).
- Hebbian ≈ ESN ≈ MLP on the headline measures. Sit with it. "Did we waste our time?"

## Slide 5 — Bump #3: "so we asked *why* they're identical" (~2 min) — THE HEART
- **Lesion test:** freeze Hebbian plasticity / scramble ESN reservoir state → predator collapses to near the random floor. **Memory IS causally load-bearing** — evolution found and exploited it.
- **Opponent-identity test:** mid-episode, we swap the prey's *evasion controller* for a different replicate's (body held fixed). The setup: *if memory were used to model the specific opponent, swapping it should be confusing. It isn't* — ~0 disruption for all three controllers.
- **What this means:** the evolved memory does *occlusion-bridging* ("steer to last-seen bearing, sweep when hidden"), not opponent-modelling. All three substrates solve that equally well — Hebbian's plasticity is never demanded.
- **Synthesis / payoff line:** *evolution won't differentiate on a capability the environment never tests. We built a harder arena, not a different problem.*
- *Contingency: if running long, cut the opponent-identity test — the lesion result alone carries "memory matters but the task doesn't separate substrates."*

## Slide 6 — Reality check (~2 min) — "here's how it's NOT accurate"
- **Where it matches life:** catch rates land in the mammalian-carnivore band; prey evolves slower + more maneuverable than predator (gazelle template). One directional signal *does* land: ESN prey show the lowest, steadiest exertion + hardest turning — exactly the slide-1 ESN prediction, just not at significance with n=5.
- **Where it breaks — and the callback:** prey never evolves *unpredictability* (turn-autocorrelation ~0.75 = smooth predictable arcs, not protean jinks). Same logic as slide 5: **unpredictability only pays against a *predictor*, and our predators are simple last-bearing trackers**, so there's no selection pressure for erratic prey.
- Other gaps: single predator vs single prey, no flocking/herding, no lifetime learning across generations, simplified 2D kinematics.
- **Lesson:** the model captures *kinematics* but not the arms-race *psychology* — and the same principle (no demand → no selection) explains both the null *and* the biological mismatch.

## Slide 7 — Next steps + takeaway (~1 min)
- **Highest-leverage fix:** n ≥ 10 partial replicates — the directional ESN signal and the Hebbian variance story both deserve a real power budget.
- **Real fix:** a task that *demands* a longer memory horizon — occlusion-duration sweep or genuine within-episode non-stationarity — and re-evolve under that demand.
- **Takeaway:** A null isn't a failure — it told us the *environment*, not the *brain*, was the bottleneck. **To make evolution reveal a capability, you must build an environment that *demands* it, not just one that's harder.**

---

## Open decisions (not yet settled)
- **Methods depth on slide 1:** keep at 30 sec, one arena screenshot. Do not put pseudo-F on screen anywhere; "permutation test, FDR-corrected" is enough for a 10-min talk.
- **Slide 4 visual:** PCA panels + p-values overlaid is the plan; confirm `trait_pca_pred.png` / `trait_pca_prey.png` render cleanly side by side.
- **Time risk on slide 5:** opponent-identity test is the cut candidate if running long (was previously ambiguous — the morphology-vs-controller swap from `summary.txt` is *not* on slide 5).

## Figures available to drop in (from the repo)
- Slide 1 setup: arena screenshot from `make_chase_gif.py` output, e.g. first frame of `results/analysis/full/chases/*.gif`
- Slide 2 contest: full vs partial catch-rate bars from `results/analysis/{full,partial}/story_figure.png`
- Slide 4 null: `trait_pca_pred.png` + `trait_pca_prey.png` from both `analysis/{full,partial}/`
- Slide 5 lesion + tournament: `lesion_results.png`, `tournament.png`
- Slide 6 chase: `results/analysis/partial/chases/*.gif` for the smooth-arc prey trajectory
- Per-replicate raw — `behaviour.csv` (back-pocket for Q&A)
