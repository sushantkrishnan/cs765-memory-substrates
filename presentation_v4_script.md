# Two-person speaking script — *When the brain doesn't matter*

Companion to `presentation_v4.md`. Slides are formal; this script is the spoken text.

**Split — by register (one handoff, after slide 6):**
| Slides | Speaker | Register |
|---|---|---|
| 1–6b (setup + demo) | **A** | **semi-formal / plain** — short, simple sentences, easy to read aloud |
| 7–11 (results + close) | **B** | **expressive** — narrative, with the surprise and the honesty |


**Tips:** speaker advances own slides. Present from the **HTML export** so GIFs animate. `[brackets]` = directions. ~9 min spoken; buffer for Q&A.

---

## SLIDE 1 — Title — **A** (~25s, plain)

**A:** "Our project asks one question. Does the *kind* of memory an animal has change the *kind* of animal that evolution produces? We study this with a predator–prey simulation. [point at GIF] This is one chase. The red agent is the predator. The green agent is the prey. The prey can hide behind obstacles."

---

## SLIDE 2 — Research question — **A** (~45s, plain)

**A:** "A brain can use memory in different ways. The **Hebbian** network changes its own connections during the chase. The **Echo State Network** keeps an internal echo of recent activity. The **MLP** has no memory — it only reacts to the present. Our hypothesis is simple: if memory shapes evolution, these three types should produce different bodies and different behaviours. We test this under partial vision, where memory is useful."

---

## SLIDE 3 — Task environment — **A** (~50s, plain)

**A:** "Here is the setup: a square arena, one predator, one prey, and obstacles for cover. Each agent has a **body** — speed, turning, size, and vision range — and a small **neural network** that controls it. The key feature is **partial vision**. When the opponent is far away, or behind an obstacle, the sensors go blank. [point] Here, the prey moves behind cover, and the predator loses sight of it. This is important. If the predator could always see the prey, memory would not help. Memory only matters when the target disappears."

> *(optional handoff point if sharing the setup)*

---

## SLIDE 4 — Controllers — **A** (~55s, plain)

**A:** "We compare three controllers — same sensors coming in, same two drive wheels going out, only the wiring in between differs. [point across the diagram, left to right] The **MLP** has no memory — this is our control, the 'memory off' baseline. The other two are the same kind of network, plus a memory mechanism. The **Hebbian** network rewires itself during the chase. The **Echo State Network** holds recent activity in a fixed recurrent layer. The body, the arena, and the rules are the same for all three. Only the controller changes. Comparing the MLP to the other two tests whether memory matters at all. Comparing Hebbian to the Echo State tests whether the *type* of memory matters."

---

## SLIDE 5 — Method — **A** (~45s, plain)

**A:** "We do not train these agents. We evolve them. We start with 50 random agents, let them play, and score them. We keep the best, change them slightly, and repeat for 200 generations. The body and the controller evolve together. We run this 10 times for each controller. To test whether two groups differ, we use a permutation test. It asks one question: is the difference *between* groups larger than the variation *within* each group?"

---

## SLIDE 6 — Fitness function — **A** (~35s, plain)

**A:** "One note on scoring. Predators are rewarded for catching, and for catching quickly. Prey are rewarded for escaping, and for staying far away. The scoring is the same for all three controllers. The controller only changes how the agent *moves* — it does not change how the agent is scored."

---

## SLIDE 6b — The system in action — **A** (~20s, plain)

**A:** "And before the numbers — here's the system actually running. One evolved chase per brain: predator in red, prey in green, hiding behind the obstacles. [let them loop for a moment] Now [B] will take you through what we found."

> **[HANDOFF → B]**

---

## SLIDE 7 — Result 1: convergence — **B** (~1.1 min, expressive)

**B:** "We expected three different brains to produce three different creatures. They did not. [click] Each dot is one predator's body. The three groups overlap completely — there's no separation. And the catch rates are 0.83, 0.85, and 0.87 — statistically the same. You cannot tell these three brains apart, either by body or by catch performance. We went looking for three species, and we found one creature wearing three different brains. [beat] So the obvious next question is: is the memory doing anything at all?"

---

## SLIDE 8 — Result 2: memory is used — **B** (~1.4 min, expressive)

**B:** "We tested that directly. In the middle of a chase, we switch the memory **off** — we freeze the Hebbian's rewiring, and scramble the Echo State's memory — and we replay the same chase. Performance collapses: 0.83 falls to **0.09**, 0.85 falls to **0.03**. [beat] Now, you might think this is obvious — we broke the memory brain, so of course it fails. But that's not what happened. We didn't delete anything — all the evolved weights are still there. A frozen Hebbian is just a fixed network with evolved weights — the **same kind of network as the MLP**. And the MLP, with no memory at all, catches at 0.87. So a memoryless network works fine here. The frozen Hebbian *could* have scored 0.87 too — and instead it scored 0.09. **That gap is the result.** Evolution built these weights to depend on the memory, even though a memoryless solution was right there. So the memory is *used* — but it is not *required*."

---

## SLIDE 9 — Result 3: kinematics — **B** (~1.1 min, expressive)

**B:** "Bodies match, performance matches. So we checked one last thing — *how* they move. These are the prey's escape paths. The Echo State prey make long, direct runs across the arena. The Hebbian prey stay near the start, in tight curves, and get caught. We measured it with a 'straightness' score — Echo State 0.45, Hebbian 0.25 — and at our full 20 runs, that difference is **statistically significant** after correction. So this isn't just a picture: the brain genuinely shapes the *style* of escape, even when it doesn't change the *outcome*. [beat] It's specifically the Echo State versus the Hebbian — against the memoryless MLP it's not significant."

---

## SLIDE 10 — Limitations — **B** (~1.25 min, expressive)

**B:** "So why *didn't* we see the substrates diverge? The honest answer is about the task's limits — and that's the real story. First: the task never forces a *specific* kind of memory. All it needs is bridging a brief occlusion — and plasticity, a reservoir, even the body's own momentum can all do that. There was nothing to separate. Second — and this is my favourite — the prey barely moves. Under partial vision it can't see the predator until it's close, so the best thing it can do is sit still, save its energy, and burst away at the last second. That freeze-and-react collapses the range of behaviour — there's almost nothing for the brain type to express. Third, our catch-rate measure is saturated — the saved champions all sit around 0.87 — so any real difference in catch rate is below the noise. And fourth, even at twenty runs the effects are small enough that we can only honestly say 'no *detectable* difference.' The key point: none of this is a failure of the *brains* — it's the *task*. The null is telling us the bottleneck is the environment — and exactly how to fix it."

---

## SLIDE 11 — Conclusions — **B** (~25s, expressive)

**B:** "To summarize. Different memory types produced one kind of creature. The memory is genuinely used — switch it off, and performance collapses. And they don't all move the same way — the Echo State evades in significantly straighter paths than the Hebbian. Thank you — we're happy to take questions."

> **[End on Conclusions and take Q&A here — both presenters field questions. Backup slides follow (navigate → if needed): catch rate over evolution, modulated-Hebbian, the stat we re-checked, tournament, body-vs-controller, sensors.]**

---

## Q&A prep — short answers + who takes them

- **"Isn't n = 10 too small to claim 'no difference'?"** → *B:* "The effects that *are* real are large and clean — switching memory off drops catch rate from ~0.85 to ~0.05, with tight confidence intervals. And we've now done n = 20: the catch-rate tie held, and the kinematic difference became significant. Small samples hide small effects; they don't create a cliff that big."
- **"Did you try other kinds of memory?"** → *B:* [supplementary: modulated Hebbian] "Yes — a modulated Hebbian, with one extra gene that controls the rewiring. Plain Hebbian depends on rewiring; the modulated one evolved to suppress it and use fixed weights instead. One gene, two opposite strategies. We cut it for time."
- **"How do you know the null isn't just weak statistics?"** → *B:* [supplementary: standardization] "We actually caught a mistake in our own analysis — a feature-scaling bug made one result look borderline. After fixing it, it became a clean null. Same conclusion, more carefully checked."
- **"Body or brain?"** → *A:* [supplementary: ablation] "The brain — replacing the controller hurts more than replacing the body."
- **"Why does the predator win ~87% of the time?"** → *B:* [supplementary: catch rate over evolution] "That 0.87 is the single *best-ever* predator measured against the *best-ever* prey — the saved champions. The live arms race, same generation against same generation, is actually **prey-favoured** — around 0.20. Either way the substrate comparison is flat, so the null doesn't depend on which number you read."
- **"What is an Echo State Network?"** → *B:* "A fixed network whose internal activity carries the recent past; we only evolve how it is read out."

**If under time:** linger on Slide 9 (trajectories). **If over time:** trim Slide 6 to one sentence; drop the Slide 8 closing line.
