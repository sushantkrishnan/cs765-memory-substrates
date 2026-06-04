---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section { font-size: 24px; padding: 40px 60px; }
  h1 { font-size: 36px; color: #1a3a52; }
  h2 { font-size: 28px; color: #1a3a52; }
  .small { font-size: 18px; color: #555; }
  .tiny  { font-size: 15px; color: #777; }
  .key   { color: #1a3a52; font-weight: bold; }
  img[alt~="center"] { display: block; margin: 0 auto; }
  table { font-size: 21px; }
  footer { font-size: 14px; }
  /* Robust two-column / multi-figure layout (survives marp stripping inline styles). */
  section > div { display: flex; gap: 28px; align-items: center; }
  section > div > div { flex: 1; min-width: 0; }
footer: "Memory substrates in predator–prey co-evolution · CS765"
---

<!--
Formal slide text; the narrative/expressive delivery lives in presentation_v4_script.md.
Render: marp presentation_v4.md -o presentation_v4.html  (GIFs animate in HTML; notes via 'p').
11 content slides + 6 supplementary. Controllers: MLP / Hebbian / ESN (modulated-Hebbian is supplementary).
-->

# Memory substrates in predator–prey co-evolution

## Does the *kind* of memory shape evolved morphology and behaviour?

<span class="small">CS765 · *Modelling Minds* · feedforward (MLP) vs. Hebbian plasticity vs. echo-state recurrence</span>

![w:500 center](results_v4_headline/analysis/partial/highlights/top_prey/03_prey_hebbian_rep0_cr0.70_t368.gif)

<span class="tiny">Representative chase · evolved predator (red) vs. evolved prey (green) · partial observability</span>

<!-- A · ~25s · script S1. Plain: state the question; point at the GIF (red = predator, green = prey). -->

---

# Research question

- Predator–prey arms races co-evolve **body and brain** together (the embodied-cognition premise).
- Three controllers commit to different **memory mechanisms**:
  - **Hebbian** — within-trial synaptic plasticity
  - **Echo State Network** — fixed recurrent reservoir, evolved readout
  - **MLP** — feedforward, no memory (control)

**Hypothesis:** distinct memory substrates select for distinct morphologies and behavioural repertoires.

<span class="small">Tested specifically under partial observability, where memory is functionally relevant.</span>

<!-- A · ~1 min · script S2. Use the rewire / ripples / reflex analogies aloud; the slide stays formal. -->

---

# Task environment

<div style="display:flex; gap:30px;">
<div style="flex:1.1;">

- 2D arena; one predator, one prey; circular obstacles provide cover.
- Each agent = evolved **body** (speed, turn, sensor range, size, catch radius) + neural **controller**.
- **Partial observability:** the opponent is occluded beyond a visibility radius or behind an obstacle; the corresponding sensors saturate.

**Consequence:** tracking an occluded opponent requires memory.

</div>
<div style="flex:0.9;">

![w:430 center](results_v4_headline/analysis/partial/highlights/top_prey/06_prey_esn_rep0_cr0.75_t324.gif)

<span class="tiny">Prey breaks line-of-sight behind cover, then re-acquires</span>

</div>
</div>

<!-- A · ~1 min · script S3. Land the "memory only matters when you can't always see" point verbally. -->

---

# Controllers — three memory substrates

![w:920 center](results_v4_headline/analysis/partial/controllers_wiring.png)

Same body, arena, and selection — the **controller is the only manipulated variable**. The two memory substrates are the MLP **plus** a memory mechanism, so "memory off" (MLP) is the baseline.

- **MLP vs. {Hebbian, ESN}** → *does memory matter at all?*
- **Hebbian vs. ESN** → *does the* type *of memory matter?*

<!-- A · ~55s · script S4. Walk the diagram L→R: sensors → network → drive wheels. MLP plain; Hebbian's input weights rewire (red); ESN's reservoir loops (blue). Then the two comparison questions. -->

---

# Method — co-evolutionary optimization

<div style="display:flex; gap:25px;">
<div style="flex:1.1;">

- **CMA-ES**; population 50 × 200 generations; body and controller evolved jointly.
- Separate predator / prey populations + hall-of-fame opponent archive.
- **10 paired-seed replicates** per controller.
- Between- vs. within-group separation assessed by **PERMANOVA** (permutation test).

</div>
<div style="flex:0.9;">

![w:440 center](results_v4_headline/hebbian_partial_rep3/creatures/evolution_montage.png)

<span class="tiny">One lineage's champion across generations</span>

</div>
</div>

<!-- A · ~45s · script S5. Plain: evolve (not train) + one-line permutation-test intuition. -->

---

# Fitness function

![w:760 center](results_v4_headline/analysis/partial/fitness_function.png)

- **Predator:** rewarded for capture (graded by speed); partial credit for closest approach.
- **Prey:** rewarded for escape (graded by separation); partial credit for survival time.
- **Identical for all controllers**; continuous shaping provides a selection gradient everywhere.

<!-- A · ~35s · script S6. Plain. Key point: controller changes movement, not scoring. Then hand off to B. -->

---

# The system in action

<div style="display:flex; gap:24px; justify-content:center; align-items:flex-start; width:100%;">
<figure style="flex:1; min-width:0; margin:0; text-align:center;">
<img src="results_v4_headline/analysis/partial/highlights/top_prey/01_prey_hebbian_rep6_cr0.55_t292.gif" style="width:100%; height:auto;" />
<figcaption class="tiny">Hebbian</figcaption>
</figure>
<figure style="flex:1; min-width:0; margin:0; text-align:center;">
<img src="results_v4_headline/analysis/partial/highlights/top_prey/04_prey_esn_rep3_cr0.70_t232.gif" style="width:100%; height:auto;" />
<figcaption class="tiny">ESN</figcaption>
</figure>
<figure style="flex:1; min-width:0; margin:0; text-align:center;">
<img src="results_v4_headline/analysis/partial/highlights/top_prey/09_prey_mlp_rep5_cr0.75_t256.gif" style="width:100%; height:auto;" />
<figcaption class="tiny">MLP</figcaption>
</figure>
</div>

<span class="small">An evolved chase per controller · predator (red) vs prey (green) · partial observability.</span>

<!-- A · ~20s. End of setup: "here's the system running — one chase per brain." Then hand to B for the results. -->

---

# Result 1 — morphology and performance converge

<div style="display:flex; gap:30px;">
<div style="flex:1;">

- **Morphology:** no between-controller separation (PERMANOVA not significant).
- **Catch rate:** Hebbian 0.83 · ESN 0.85 · MLP 0.87 — pairwise differences not significant.

**No significant separation in body shape or catch performance.**

</div>
<div style="flex:0.9;">

![w:440 center](results_v4_headline/analysis/partial/trait_pca_pred_3model.png)

<span class="tiny">Predator morphology — controllers overlap</span>

</div>
</div>

<!-- B · ~1.1 min · script S7. Expressive: "we expected three creatures; we got one." -->

---

# Result 2 — memory is causally load-bearing (but not required)

<div style="display:flex; gap:30px;">
<div style="flex:1;">

- Disabling memory mid-trial (freeze plasticity / scramble reservoir) collapses catch rate toward the **random-policy floor** (Hebbian 0.83→0.09, ESN 0.85→0.03). Evolved weights are retained; only the temporal component is removed.
- The **memoryless MLP performs the same** as the intact memory substrates (0.87).

**⇒ memory is *used* by the evolved policy, though the task does not *require* it.**

</div>
<div style="flex:0.9;">

![w:430 center](results_v4_headline/analysis/partial/lesion_3model.png)

<span class="tiny">intact · memory disabled · random-policy floor</span>

</div>
</div>

<!-- B · ~1.4 min · script S8. Expressive: deliver the "you might think this is obvious — but" argument aloud. -->

---

# Result 3 — evasion kinematics

![w:830 center](results_v4_headline/analysis/partial/prey_trajectories.png)

- Body and catch rate match, yet evasion paths differ: ESN — extended, directed trajectories; Hebbian — tight, curved paths.
- **Path straightness:** ESN 0.45 vs. Hebbian 0.25.
- **ESN vs. Hebbian: significant** (Mann–Whitney, BH = 0.004, n = 20). ESN vs. MLP: not significant.

<!-- B · ~1.1 min · script S9. Now a real result: ESN vs Hebbian straightness BH=0.004. State it as a finding, not a hedge. -->

---

# Limitations — why the task under-tested the question

- **No pressure on the *kind* of memory.** The task only needs bridging brief occlusions — plasticity, a reservoir, or even the body's own momentum all suffice. Nothing to separate.
- **Partial vision makes the prey *reactive*.** It can't see the predator until close, so optimal prey sit still, conserve stamina, and burst away on contact — a freeze-and-flee that collapses the behavioural repertoire.
- **Catch rate is a saturated, insensitive measure.** Saved-champion catch rates all cluster near 0.87, so any between-controller difference sits below the noise floor (deepening the handicap to 0.85 didn't recover it).
- **Detection limits.** Even at n=20 the effects are small — "no *detectable* difference," not "no difference."

**These are limits of the *task*, not the substrates** — the null localises the bottleneck to the environment, and points to the fix: force the capability (wider vision · a reason to move · faster predator).

<!-- B · ~1.25 min · script S10. The honest core: explain WHY the null — especially the prey freeze-and-react. Land "not the brains — the task." -->

---

# Conclusions

- Distinct memory substrates → **convergent** morphology and performance under this task.
- Memory is **causally exploited** by evolved policies (lesion), yet **not required** by the task (MLP baseline).
- Substrate-specific **evasion kinematics**: ESN evades significantly straighter than Hebbian (BH = 0.004, n = 20).

<span class="small">Supplementary: catch rate over evolution · a modulated-Hebbian variant · PERMANOVA feature standardization · cross-architecture tournament · body-vs-controller ablation · sensor encoding.</span>

<!-- B · ~30s · script S11. Recap the three lines, then advance once to the demo slide and leave it up for Q&A. -->

---

# Supplementary — catch rate over evolution

<div style="display:flex; gap:30px;">
<div style="flex:1;">

- Each line = one controller's champion-vs-champion catch rate across 200 generations. The four move **together** — they don't just end the same, they *evolve* the same.
- The live arms race is **prey-favoured**: the same-generation best predator vs. best prey settles near **~0.20** catch.
- The headline **0.87** is the single *best-ever* predator vs. the *best-ever* prey (the saved champions) — not a same-generation contest.

**The substrate null holds either way** — between-controller comparison is flat whether catch is read at 0.87 or 0.20.

</div>
<div style="flex:0.9;">

![w:440 center](results_v4_headline/analysis/partial/catch_rate_over_time.png)

<span class="tiny">Champion catch rate vs. generation — four controllers track together</span>

</div>
</div>

<!-- BACKUP · for "what's the catch rate over evolution?" / "why 0.87 if the prey win?" — saved champ = best-ever-vs-best-ever; same-gen contest is prey-favoured. Null is scale-invariant. -->

---

# Supplementary — modulated-Hebbian variant

![w:740 center](results_v4_headline/analysis/partial/mod_hebbian_decomp.png)

A fourth controller: Hebbian with one additional gene gating the plasticity update. Plain Hebbian **depends** on plasticity (freeze → collapse). The modulated variant evolves to **suppress** plasticity and run on fixed weights (freeze → retained; force on → collapse). One gene; two opposite strategies.

<!-- BACKUP · for "did you try other memory mechanisms?" — this was the strongest single result; cut for time. -->

---

# Supplementary — PERMANOVA feature standardization

- The three behavioural features span heterogeneous scales (catch rate ∈ [0,1]; time-to-catch ∈ [150, 600]).
- On **raw** Euclidean distance the omnibus was ≈ 86% time-to-catch and ≈ 0% catch rate — the feature we care about was invisible.
- We **standardize** every feature (equal weight). In our first (n=10) data this turned a spurious "borderline" result (*p* = 0.04) into a clean null (*p* = 0.23).

<span class="small">All PERMANOVA results in this deck use standardized features.</span>

<!-- BACKUP · for "how robust is the null / did you p-hack?" — SAY the "the result we almost talked ourselves into" story here. -->

---

# Supplementary — cross-architecture tournament

![w:540 center](results_v4_headline/analysis/partial/tournament.png)

Every predator controller vs. every prey controller. **Home advantage ≈ 0** for all → strategies generalise across opponent type; no narrow tuning to the co-evolved opponent. <span class="tiny">(Grid includes the modulated variant.)</span>

<!-- BACKUP · "do they specialise against their own kind?" → no. -->

---

# Supplementary — body vs. controller ablation

![w:540 center](results_v4_headline/analysis/partial/swap.png)

Substituting a random controller degrades performance more than a random body across all controllers → the **controller, not the morphology, carries the policy**. (Strong-form embodied cognition not supported here.)

<!-- BACKUP · "is it the body or the brain?" → the brain. -->

---

# Supplementary — sensor encoding

Per tick the controller receives **7 inputs** → **2 outputs** (turn, speed):

`[ distance · bearing (sin, cos) · N/S wall · E/W wall · own speed · stamina ]`

Under partial observability with the opponent occluded: distance saturates to 1.0 and bearing zeroes — the gap that memory must bridge.

<!-- BACKUP · "what does the network actually see?" -->
