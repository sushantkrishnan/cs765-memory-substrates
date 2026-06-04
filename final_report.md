# Morphological Co-Evolution in Predator–Prey Agents
### A Comparative Study of Neural Memory Substrates

**COMPSCI 765 — Final Report**

Sushant Krishnan · Zijun Wang · Aabhas Girish Janbanbhu · Zhenyu Luo · Xander Barber

---

## Abstract

We co-evolve the bodies and brains of predator and prey agents in a 2D arena and ask whether the *kind* of within-lifetime memory a controller uses shapes the morphology and behaviour that evolution discovers. Three substrates compete under identical selection: a memoryless feedforward network (MLP, our control), a Hebbian-plastic network, and an echo-state reservoir; a reward-modulated Hebbian variant is examined separately. Across 20 replicates per substrate we find that **performance converges** — all substrates reach statistically indistinguishable capture rates — yet **evolved morphology and spacing behaviour diverge** by substrate, and lesioning the memory collapses performance to the random-policy floor. A confound in how co-evolutionary "champions" are selected initially masked the morphological signal and produced a spurious kinematic one; finding and correcting it is among our central contributions. The work is as much a pilot study in controlling co-evolutionary confounds as a comparison of substrates.

## 1. Introduction & Background

A foundational question in embodied AI is whether adaptive behaviour must be explicitly designed or can emerge from the interaction of simple rules, bodies, and environments. Two threads from CS765 meet here: **embodied and situated cognition**, which holds that intelligence is inseparable from the body and world it acts in (Braitenberg, 1984; Brooks, 1991), and **competitive co-evolution**, in which strategic complexity emerges from the fitness landscape rather than being specified by a designer (Sims, 1994b). The predator–prey arms race is the canonical driver of such complexity in nature, having shaped nervous systems, sensors, and locomotion across hundreds of millions of years (Dawkins & Krebs, 1979).

Following Sims (1994b), we co-evolve body and controller under competitive pressure. Unlike Sims, we fix gross body topology and evolve a handful of continuous morphological traits *alongside* the neural controller — keeping evolution tractable while preserving the body–brain interdependence that is the point of the exercise.

Our experimental variable is the controller's **memory substrate**. An MLP is purely reactive — no memory — and serves as a control. A **Hebbian** network adapts its own synapses within a trial via an evolved learning rule (Hebb, 1949). An **echo-state network** (Jaeger, 2001) holds recent history in a fixed random recurrent reservoir and evolves only the readout; its dynamics are richest near the edge of chaos (Legenstein & Maass, 2007). Synaptic plasticity and reservoir state are fundamentally different memory substrates, which lets us ask one question two ways: **does memory matter at all** (MLP vs. the rest), and **does the *kind* of memory matter** (Hebbian vs. ESN)?

Because memory is only useful when information must be carried across time, we test under **partial observability**: the opponent is occluded beyond a visibility radius or behind cover, so tracking it demands memory.

> **Research question.** Under competitive predator–prey co-evolution, do different within-lifetime memory substrates select for different morphological niches and behavioural repertoires?

## 2. Changes Since the Preliminary Report

Our preliminary report proposed a two-condition study (Hebbian vs. ESN) wrapped in a Gymnasium interface with a PPO head-to-head as a stretch goal. The design changed substantially as we engaged with the problem — the brief anticipates this, and each change was driven by a confound we had not foreseen at planning time.

- **Added a memoryless MLP control** — the most important change. Without it we could compare two memory *types* but could not say whether memory mattered *at all*. We later added a reward-modulated Hebbian variant as a fourth substrate.
- **Added partial observability.** The prelim's agents would have had no functional use for memory under full vision; occlusion is what makes the memory question meaningful.
- **Removed the Gymnasium wrapper and dropped the PPO stretch goal.** Maintaining two synchronised physics paths (wrapper + native simulation) was an error-prone correctness hazard for no benefit once PPO was cut. The study now runs on a single physics implementation.
- **Added balance mechanisms** — a predator speed handicap, stamina, obstacles, and a "stat budget." Symmetric agents in a walled arena saturate capture rate and starve the prey of a fitness gradient (coevolutionary disengagement).
- **Scaled up** from a planned 5 replicates to 20, and replaced the planned Mann–Whitney-and-scatterplot analysis with multivariate **PERMANOVA** (Anderson, 2001) and causal **lesions**.

## 3. System & Implementation

**Stack.** The simulation, both neural controllers, and the analysis are pure Python. Networks are implemented from scratch in NumPy for full parameter control; evolutionary search uses DEAP's CMA-ES (Hansen & Ostermeier, 2001) with a hall-of-fame archive (Fortin et al., 2012); the creature visualiser uses Matplotlib, and training logs to TensorBoard. Multiprocessing brings a 200-generation run to roughly three minutes on an M4 Pro.

**Genome.** Each agent is a flat float vector: **five body genes** followed by the controller's network genes. The body genes are sigmoid-squashed into five bounded traits — `speed_mult`, `turn_mult`, `sensor_range`, `body_size`, `catch_radius` — with a size penalty (bigger bodies turn and accelerate worse) that forces genuine trade-offs. Critically, **all controllers' genomes are padded to a common length of 222**, so every substrate poses CMA-ES an identically-sized search problem (network genes: Hebbian 152, modulated-Hebbian 153, ESN 217, MLP 162). Without this, "memory type" would be confounded with "search difficulty."

**Substrates.** Each maps 7 sensors → 2 motor outputs (turn, speed) — a Braitenberg-vehicle coupling of senses to wheels.
- **MLP** — a 7→16→2 feedforward network. Output depends only on the current sensors.
- **Hebbian** — the same shape (10 hidden), but the input-layer weights *change during the trial* by an evolved per-neuron rule:

  ```
  Δw = η · (A · pre · post  +  B · pre  +  C · post  +  D)
  ```

  Evolution sets `(A, B, C, D, η)` per hidden unit — a middle ground between per-synapse (high-dimensional) and per-layer (too coarse) — so it selects a *learning strategy*, not a fixed wiring.
- **ESN** — a fixed sparse random reservoir of 100 leaky neurons projects the input into a high-dimensional state; only the 100→2 readout and the reservoir's spectral radius (its dynamical regime) are evolved. The reservoir is **re-seeded per replicate** so each ESN evolves its readout against its own reservoir — a fairness fix; sharing one reservoir across replicates artificially lowered ESN variance.

**Sensors and task.** Each tick the controller reads `[distance, bearing (sin, cos), N/S wall, E/W wall, own speed, stamina]`. Under partial observability an occluded opponent saturates `distance` to 1.0 and zeroes the bearing — the gap memory must bridge. Fitness is **shaped and continuous**: a predator scores for capture (graded by how quickly) plus partial credit for closest approach; the prey mirrors this for escape and separation. Shaping replaced an earlier binary "caught/not-caught" fitness whose one-unit cliff, we found, manufactured spurious regime effects.

**Co-evolution.** Separate predator and prey populations evolve simultaneously; each is evaluated against a pool drawn from current opponents plus a hall-of-fame of past champions, which prevents the cycling pathology (Rosin & Belew, 1997). A paired-seed protocol gives replicate *k* the same seed across all substrates, enabling paired statistical tests.

**Visualiser.** A delivered prelim promise: the visualiser renders any genome as a labelled creature and stitches per-generation champions into an evolution montage, making the abstract genome legible for teaching (*Figure 1*). *Figure 2* shows an annotated chase under partial observability.

## 4. Evaluation & Results

### 4.1 Evaluation against our plan
**Milestone 1** (pipeline verification — fitness improves, visualiser renders genomes) was met early. **Milestone 2** (Hebbian and ESN, multiple replicates, with catch rate, time-to-catch, morphology, memory-utilisation, and a cross-architecture tournament, reported with effect-size-aware tests) was met **and exceeded**: we ran four substrates at *n* = 20, added causal lesions and multivariate PERMANOVA, and re-ran the entire pipeline under two champion-selection protocols (§4.4). The **PPO stretch goal** was cut with the Gymnasium wrapper; in its place we implemented **MAP-Elites** as a diversity-preserving second optimiser, leaving a full v4 sweep as future work. All numbers below are partial-observability, *n* = 20.

### 4.2 Performance converges
Our first-pass analysis evaluated each run's **saved champion** — the highest-fitness individual seen in any generation. On capture rate the substrates were statistically indistinguishable: **ESN 0.85, Hebbian 0.83, MLP 0.87** (every pairwise Mann–Whitney n.s. after Benjamini–Hochberg correction); the modulated-Hebbian variant was slightly higher at 0.93. The memoryless MLP was no worse than the memory substrates (*Figure 3*).

### 4.3 Memory is causally load-bearing
MLP parity could mean memory is simply unused. It is not. **Lesioning** memory mid-trial — freezing the Hebbian weights, scrambling the ESN reservoir, while leaving the evolved weights in place — collapsed capture rate from 0.83 to **0.09** (Hebbian) and 0.85 to **0.03** (ESN), down to the random-policy floor. A frozen Hebbian is structurally a static network of the same shape, and a static network of that shape — the MLP — scores 0.87, so a memoryless policy is demonstrably attainable; the frozen Hebbian nonetheless collapses to 0.09. Evolution built these policies to **depend on** the memory even though a memoryless solution existed. Memory is *used* but not *required* by the task (*Figure 4*).

### 4.4 A confound in champion selection — and what correcting it revealed
The "saved champion" is the argmax-fitness individual across all 200 generations, computed identically for predator and prey. In co-evolution **fitness is relative to the current opponent**, so this is unreliable: an individual scores highest against the *weakest* opponents. This bites hard on the prey. Prey fitness peaks at the *very start* of evolution, when predators are random and cannot catch anything; across all 80 runs the saved prey "champion" came from **generation ≤ 9 (median generation 1)** — essentially an unevolved genome. The predator champion, by contrast, comes from a genuinely evolved generation (median ≈ 75), so the bias is asymmetric: the headline 0.87 capture rate was an *evolved predator hunting a near-random prey*, not "best versus best."

We re-ran the entire pipeline with **late-window champions**: the best individual of the *final* generation, where both populations are fully evolved. The picture changed materially.

- **Capture rate fell to ~0.18** for every substrate (ESN 0.178, Hebbian 0.185, MLP 0.192, mod 0.183; all pairwise n.s., BH > 0.93). The genuine arms race is **prey-favoured** — prey escape ~80% of the time — and the performance convergence is, if anything, *tighter* than before.
- **The lesion result held**: disabling memory dropped capture to the random floor (Hebbian 0.185→0.008; ESN 0.178→0.000).
- **Prey morphology, null under saved champions** (PERMANOVA BH-adj *p* = 0.77), **now separates significantly by substrate** (BH-adj *p* = 0.021), and the result **stays significant under alternative late-window definitions.** The gen-0 prey were near-identical random genomes with no morphology to separate; evolved prey carry substrate-dependent body plans. The confound had *masked* the signal.
- A **behavioural PERMANOVA strengthened markedly** (pseudo-*F* 2.5→5.9; BH 0.033→0.003), driven by spacing: Hebbian prey hold a larger mean separation (≈195 units) than MLP prey (≈143).
- Conversely, an **apparent kinematic result vanished.** Under saved champions, ESN prey moved in significantly straighter paths than Hebbian (0.45 vs. 0.25, BH = 0.004); under evolved prey the two are indistinguishable (0.196 vs. 0.187, BH = 0.58). The "straighter ESN" was an artifact of near-random reservoir dynamics, not evolved evasion. We report it as a corrected non-result.

We robustness-checked the morphology claim across several late-window definitions: prey separation is significant at *every* window, but the *predator*-morphology signal was significant only at the exact final generation and not at neighbouring windows — so we do **not** claim predator-morphology divergence.

### 4.5 Convergent performance, divergent form
Two further checks were stable across both protocols. A mid-trial **opponent-identity swap** barely changed performance (|Δ| ≤ 0.05 in both protocols), so the memory bridges *occlusion* rather than modelling a specific opponent. A **body-vs-controller** ablation showed the controller carries most of the policy under saved champions; once prey were evolved the body's relative contribution rose markedly (for Hebbian the two became comparable) — consistent with morphology now carrying real signal. Finally, the **modulated-Hebbian** variant decomposed cleanly: freezing its plasticity barely hurt, but forcing its gate fully open collapsed it — it evolved to use plasticity *sparingly*, the opposite of plain Hebbian, which depends on plasticity entirely.

**Corrected synthesis:** distinct memory substrates reach the same (prey-favoured) performance, but get there with significantly different bodies and spacing behaviour, and the memory they carry is causally load-bearing.

## 5. Discussion: Significance & Limitations

**Significance.** The result lands between the two positions the prelim set up. We hypothesised either convergence on a common body plan *or* substrate-constrained morphological niches; we found *both, on different axes*: the capacity to catch converges, but evolved morphology and spacing behaviour diverge by substrate. That is a modest but genuine vindication of the embodied-cognition premise (Brooks, 1991; Sims, 1994b) — the brain's substrate leaves a fingerprint on the body even when it does not change the score. The most transferable contribution, though, is **methodological**. Three confounds each individually flipped a "finding": a binary fitness cliff manufactured a spurious Hebbian "disengagement" regime; a shared reservoir understated ESN variance; and argmax-over-generations champion selection both masked the real morphology signal *and* produced a spurious kinematic one. Each is a generic co-evolution pitfall, and the late-window champion protocol is a simple, reusable fix.

**Limitations** (this is a pilot study, and several are structural):
- **The task under-tests the *kind* of memory.** It only requires bridging brief occlusions, which plasticity, a reservoir, or even the body's own momentum can all do — so there is little pressure to separate the substrates, consistent with the catch-rate null.
- **Partial vision makes the prey reactive.** Unable to see the predator until it is close, the optimal prey sits still, conserves stamina, and bursts away on contact. This freeze-and-flee collapses the behavioural repertoire — and is why prey "don't evolve to move" much.
- **Neither protocol is a balanced contest.** Capture saturates predator-side under saved champions (0.87) and prey-side under late-window (0.18); a pilot recalibration deepening the predator speed handicap (0.9→0.85, *n* = 5) did not recentre it (capture 0.76–0.91), so the off-centre balance looks structural — arena geometry and the freeze-and-flee prey optimum — not a single tunable.
- **Effect sizes are small** (morphology variance ratios ≈ 0.03–0.08). We can claim "no *detectable* difference," not "no difference," and the morphology separation, while significant, is modest.
- **One champion per replicate, and CMA-ES** is the least diversity-preserving of the major EA families; a regime the optimiser fails to explore can masquerade as an absent regime. We implemented MAP-Elites as a diversity-preserving cross-check, but running it at scale is future work.

**Future work** follows directly: give the prey a reason to move (wider or active vision, a foraging sub-goal); deepen the predator handicap to de-saturate capture; and adopt late-window champions and diversity-preserving search as defaults. Each targets a specific bottleneck the null localised to the *environment* rather than the substrates.

## 6. Conclusion

Under competitive predator–prey co-evolution, three very different memory substrates converge on the same performance but diverge in evolved morphology and spacing behaviour, and the memory each carries is causally necessary to the policy that evolved. Equally, the study became a case study in co-evolutionary *methodology*: much of our effort, and our clearest results, came from finding and correcting confounds — a fitness cliff, a shared reservoir, and a biased champion selector — each of which had quietly produced a wrong answer. As a pilot study the work is honest about its limits: the task does not strongly force the capability it probes. But it leaves a working, instrumented platform and a set of corrected protocols on which a sharper version of the question can be asked.

## 7. Reflections

*(Each member writes their own ~80-word paragraph independently — placeholders below.)*

**Sushant Krishnan (Hebbian network & analysis).** I implemented the Hebbian controller's per-layer learning rule and ran the experiments and analysis. I'm proud that the lesion result was clean — freezing plasticity collapsed performance, proving the evolved policy genuinely leaned on the memory. What I underestimated was how easily a co-evolutionary setup manufactures false findings: the stat-budget tweak felt like p-hacking, and our "champions" turned out to be near-random prey. I learned to distrust a tidy number until it survives a control, and I had hoped to see a Red Queen arms race we never found.

**Zijun Wang (Echo State Network).** I built the echo-state controller — the fixed reservoir, the evolved readout, and the per-replicate reservoir seeding that made the comparison fair. The substrate worked: scrambling the reservoir collapsed performance, so the memory was genuinely used. My most useful lesson was a humbling one — the single ESN-specific result, straighter escape paths, dissolved once we evaluated genuinely evolved prey. That "signature" had come from the reservoir's untuned dynamics, not from evolution, and it taught me to separate a substrate's intrinsic behaviour from what selection actually shaped.

**Aabhas Girish Janbanbhu (Visualiser, integration & reporting).** I built the creature visualiser and evolution montage and led the reporting. The visualiser met its goal — it made an abstract gene vector legible as a creature and was genuinely useful for explaining the work. Two things fell short: the PPO stretch goal was cut when we removed the Gymnasium wrapper, and the morphology view ended up illustrating convergence rather than the diversity we had hoped to show. I learned that scoping honestly, and reporting a null result plainly, is itself a contribution worth presenting.

**Zhenyu Luo (Evaluation & analysis).** I owned the metrics pipeline — the statistical tests, the cross-architecture tournament, and the trajectory analysis. I'm satisfied that we could make honest, effect-size-aware claims and report a clean null rather than overselling. The hard lesson was that a faithful analysis is only as trustworthy as its inputs: the pipeline correctly reported several "findings" that were really confounds — a fitness cliff, a shared reservoir, biased champion selection. Rigour, I learned, has to reach back into the experimental design, not stop at the significance test.

**Xander Barber (Simulation & infrastructure).** I built the arena physics, the morphological trait system, and the multiprocessing that ran a 200-generation evolution in about three minutes. The infrastructure held up and let everyone iterate quickly. But the environment is exactly where the science bottlenecked: partial vision made the prey reactive, the arena was small enough that the chase became hide-and-seek rather than pursuit–evasion, and we never found the configuration that yields a rich arms race. I learned that in embodied co-evolution, designing the world is the hard part.

## Code and demonstration

All source code, the analysis pipeline, and this report are available at <https://github.com/sushantkrishnan/cs765-memory-substrates>. An animated **video demonstration** of the evolved predator–prey agents in operation is embedded in the repository's README on GitHub.

## References

Anderson, M. J. (2001). A new method for non-parametric multivariate analysis of variance. *Austral Ecology, 26*(1), 32–46.

Braitenberg, V. (1984). *Vehicles: Experiments in Synthetic Psychology.* MIT Press.

Brooks, R. A. (1991). Intelligence without representation. *Artificial Intelligence, 47*(1–3), 139–159.

Dawkins, R., & Krebs, J. R. (1979). Arms races between and within species. *Proceedings of the Royal Society B, 205*(1161), 489–511.

Fortin, F.-A., De Rainville, F.-M., Gardner, M.-A., Parizeau, M., & Gagné, C. (2012). DEAP: Evolutionary algorithms made easy. *Journal of Machine Learning Research, 13,* 2171–2175.

Hansen, N., & Ostermeier, A. (2001). Completely derandomized self-adaptation in evolution strategies. *Evolutionary Computation, 9*(2), 159–195.

Hebb, D. O. (1949). *The Organization of Behavior.* Wiley.

Jaeger, H. (2001). *The "echo state" approach to analysing and training recurrent neural networks* (GMD Report 148). German National Research Center for Information Technology.

Legenstein, R., & Maass, W. (2007). Edge of chaos and prediction of computational performance for neural circuit models. *Neural Networks, 20*(3), 323–334.

Mouret, J.-B., & Clune, J. (2015). Illuminating search spaces by mapping elites. *arXiv:1504.04909.*

Rosin, C. D., & Belew, R. K. (1997). New methods for competitive coevolution. *Evolutionary Computation, 5*(1), 1–29.

Sims, K. (1994a). Evolving virtual creatures. *Proceedings of SIGGRAPH 94,* 15–22.

Sims, K. (1994b). Evolving 3D morphology and behaviour by competition. *Artificial Life, 1*(4), 353–372.
