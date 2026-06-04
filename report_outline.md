# Final Report Outline
### *Morphological Co-Evolution in Predator–Prey Agents: A Comparative Study of Neural Memory Substrates*

> Working outline for the CS765 Final Report. Source brief: `../hepbian network v2/group_project_instructions_2025.pdf`.
> Preliminary report being referenced: `../hepbian network v2/preliminary_report_v3.docx`.

**Hard constraints from the brief:** < 3500 words · holistic grade (12 / 25) · scientific project → foreground **results & conclusions** · *must* reference the preliminary report and flag changes · *must* include a per-member Reflection · demo / video recommended. Suggested word budgets below sum to ~3,400 (references excluded).

---

## 0. Title + Abstract (~120 words)
- Update the prelim title to reflect the **expanded design**: no longer 2 controllers (Hebbian vs ESN) but **3–4 memory substrates** (Hebbian, ESN, **MLP control**, + modulated-Hebbian).
- 4–5 sentence abstract: question → method → headline result (performance converges, morphology/behaviour diverge, memory is causally load-bearing) → one-line significance.

## 1. Introduction & Background (~350 words)
- Condense the prelim's Background (the brief lets you *reference* it — don't re-run all 1000 words). Keep the strongest framing: embodied/situated cognition (Braitenberg, Brooks), competitive co-evolution (Sims 1994b), the predator–prey arms race (Dawkins & Krebs).
- State the **scientific question** crisply: *does the kind of within-lifetime memory shape the morphology and behaviour evolution produces?*
- Introduce the **three substrates** in one line each, and the key reframe vs. the prelim: MLP = "memory off" control, so the design now answers *two* questions — (a) does memory matter at all? (MLP vs rest) and (b) does the *type* matter? (Hebbian vs ESN).
- *Reuse the prelim's references — all still valid (listed at the end).*

## 2. What Changed Since the Preliminary Report (~250 words) — **brief explicitly requires this**
A short, honest "evolution of the design" subsection. The big deltas:
- **Added an MLP control** (memoryless baseline) — turned a 2-way comparison into a control-anchored one. *Most important conceptual change.*
- **Added partial observability / occlusion** as the load-bearing manipulation — memory is only functionally relevant when the opponent can be hidden.
- **Dropped the Gymnasium wrapper and the PPO stretch goal** — the dual-physics path was a correctness hazard; single physics path now. Explain *why* (honesty about a planned-but-cut feature).
- **Added balance mechanisms** (predator speed handicap, stamina, obstacles, stat-budget) to prevent catch-rate saturation / coevolutionary disengagement.
- **Scaled up**: n = 20 replicates (planned 5); 200 gens; **added a modulated-Hebbian 4th controller**.
- **Upgraded the analysis**: lesions (causal memory test), PERMANOVA (multivariate separation) — beyond the planned MWU + scatter plots.

## 3. System & Implementation (~600 words) — *brief: language, libraries, interesting algorithms, screenshots*
- **Stack:** Python; NumPy (networks from scratch), DEAP (CMA-ES + hall-of-fame), Matplotlib (creature visualiser), TensorBoard. *Emphasize "from scratch" = full parameter control — the marker wants specialist tools, not just a general-purpose language.*
- **Genome layout:** `[5 body genes | controller genes]`, padded to equal search dimensionality across all controllers (fairness — a prelim→final change worth a sentence).
- **The three substrates** (one short paragraph each, Braitenberg-vehicle "sensors → network → wheels" framing):
  - MLP — feedforward, no memory.
  - Hebbian — per-layer evolved ABCD+η plasticity rule. **Include the Δw equation / code snippet** (brief invites a snippet).
  - ESN — fixed 100-neuron reservoir, evolved readout + spectral radius; **per-replicate reservoir** (fairness fix).
- **Arena & task:** 2D kinematics, obstacles, stamina, partial-observability occlusion, the fitness function (capture/escape + shaping).
- **Co-evolution loop:** CMA-ES, separate pred/prey populations, hall-of-fame (Rosin & Belew), paired seeds, multiprocessing (~3 min/run).
- **Figure:** creature card / evolution montage (the educational visualiser — a delivered prelim promise) + one annotated chase still.

## 4. Evaluation & Results (~1000 words) — **the scientific core**
Open with **"Evaluation against our plan"** (the brief says grade yourself against the prelim's plan):
- Milestone 1 (pipeline verifies) ✓ · Milestone 2 (Hebbian+ESN, reps, metrics, tournament, MWU) ✓ **and exceeded** (4 controllers, n = 20, lesion, PERMANOVA) · Stretch (PPO) **dropped → replaced with MAP-Elites as a second optimizer**.

Then the findings, each with a one-line claim + stat + figure:
1. **Performance converges.** All substrates reach statistically indistinguishable catch rates (pairwise MWU n.s.). *Figure: catch-rate bars / trait-PCA.*
2. **Memory is causally load-bearing.** Lesion (freeze plasticity / scramble reservoir) collapses catch rate to the random-policy floor; the memoryless MLP matches the intact memory substrates → memory is *used* but not *required* by the task. *Figure: lesion bars.*
3. **The champion-selection finding (our methodological contribution).** "Best-fitness-ever" champions select the **gen-0, unevolved prey** in all 80 runs (prey fitness peaks when predators are weakest). Re-running with **late-window (gen-199) champions**: the real arms race is **prey-favoured (~0.18 catch)**, and — crucially — **prey morphology significantly diverges by substrate** (robust across window definitions), while the earlier "ESN evades straighter" kinematic result **was an artifact** that does not survive. *The most original part of the report — a confound we found and corrected.*
4. **Convergent performance, divergent morphology/behaviour.** Tie the above together: substrates reach the same outcome via different bodies and spacing behaviour.
- Briefly: opponent-identity ≈ 0 (occlusion-bridging, not opponent-modelling); controller-vs-body ablation; the modulated-Hebbian "two strategies from one gene" result (candidate for main text or supplementary).

> **Team decision point:** make the **late-window numbers the headline** (recommended — most rigorous) with saved-champion as the cautionary contrast, or present saved-champion as primary. Recommend leading with late-window.

## 5. Discussion of Significance & Limitations (~550 words) — *brief requires this*
- **Significance:** relate back to Sims/Braitenberg/Brooks — substrate shapes *morphology* even when it doesn't change *performance*; partial support for the embodied-cognition premise. Contrast with the prelim's hypothesis (we expected Hebbian-flexible / ESN-stereotyped; the real story is convergent-performance / divergent-form).
- **Limitations (be candid — the brief rewards this; "pilot study" is fine):**
  - Task under-tests the *kind* of memory (brief occlusions are bridgeable by plasticity, reservoir, *or* body momentum).
  - Partial vision makes prey **reactive** (freeze-and-flee), compressing the behavioural repertoire.
  - Catch-rate measure saturates; small effect sizes (VR ~0.08–0.12) — "no *detectable* difference," not "no difference."
  - One champion per replicate; CMA-ES is the least diversity-preserving EA.
- **Future work:** wider vision / a reason for prey to move / deeper predator handicap; MAP-Elites diversity; the late-window protocol as standard.

## 6. Conclusion (~150 words)
- Three sentences: convergent performance, divergent morphology, causally-used memory — plus the meta-finding that the study became a case study in **controlling co-evolutionary confounds** (fitness cliff, shared reservoir, champion selection).

## 7. Reflection (~400 words, **5 × ~80-word paragraphs — one per member, written independently**) — *brief requires this*
- One paragraph each: Sushant, Zijun, Aabhas, Zhenyu, Xander — what went well / what didn't. *(Placeholder per member; they write their own.)*

## References (not counted)
- Reuse the prelim's APA list verbatim (Braitenberg; Brooks; Dawkins & Krebs; Sims 1994a/b; Hebb; Jaeger; Legenstein & Maass; Rosin & Belew; Fortin et al. [DEAP]; Brockman et al. [Gymnasium]).
- Add Hansen (CMA-ES) and Anderson (2001, PERMANOVA) for the new methods.

---

## Things needed from the team before drafting prose
- **Xander's full name + student ID** (missing in the prelim).
- **Reflections** are per-person and must be written individually.
- The **late-window headline vs supplementary** decision (§4.3) — it changes which numbers are "the result."
- Whether **modulated-Hebbian** is main-text or supplementary (space is tight at 3500 words).

## Notes on fit
- The **demo/video** is recommended — reuse the existing chase GIFs and the standalone presentation.
- The report should **read as a scientific paper** (question → method → results → discussion), not an engineering walkthrough — that's how a scientific project is graded.

## Word budget summary (~3,400 + references)
| § | Section | Words |
|---|---|---|
| 0 | Title + Abstract | 120 |
| 1 | Introduction & Background | 350 |
| 2 | What Changed Since the Prelim | 250 |
| 3 | System & Implementation | 600 |
| 4 | Evaluation & Results | 1000 |
| 5 | Significance & Limitations | 550 |
| 6 | Conclusion | 150 |
| 7 | Reflection (5 × 80) | 400 |
| — | References | (excluded) |
