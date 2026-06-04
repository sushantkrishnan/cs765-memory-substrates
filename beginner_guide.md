# A Beginner's Guide to the Memory Substrates Project

This guide assumes you know nothing about evolution, neural networks, statistics, or robotics. Every concept is introduced from scratch. By the end you'll understand what was built, why each experiment was run, and what the numbers mean.

---

## Part 1: The Big Question

Imagine a cheetah chasing a gazelle. The cheetah is fast and built for sprinting; the gazelle is built for swerving. We say their **bodies** evolved together — each shaped by the other over millions of years.

But it's not just bodies. The cheetah's **brain** does things too — remembering where the gazelle was, predicting where it's going. The gazelle's brain has its own tricks — staying alert, deciding when to break direction.

**The question this project asks:** Does the *kind* of memory an animal has change the *kind* of body it ends up with?

That sounds abstract, so make it concrete. There are different ways a brain can "remember":
- One brain might **change its wiring** as it experiences things (this is roughly how biological brains learn).
- Another brain might **echo recent activity** like ripples in a pond, where the current splash carries information about a few moments ago.
- A third brain might have **no memory at all** — it just reacts to whatever it sees right now.

If memory shapes evolution, then giving evolution these three different kinds of brains should produce three different kinds of animals. That's the hypothesis we're testing.

---

## Part 2: The Basic Setup

We don't have a real cheetah and gazelle, so we built a tiny simulated world.

### The world

- A flat square arena, 400 units on a side. No exit; agents bounce off the walls.
- Three circular obstacles scattered around — like rocks or trees you can hide behind.
- Two creatures: a **predator** (tries to catch the prey) and a **prey** (tries to escape).
- Each round lasts up to 300 ticks (a "tick" is one moment of simulated time, like a frame of a video).
- The round ends early if the predator gets close enough to touch the prey.

### What each creature is

Every creature is two things glued together:
1. A **body** — its size, top speed, how fast it can turn, how far it can see.
2. A **brain** — a small neural network that decides each tick: "should I speed up? turn left? slow down?"

The brain sees seven numbers each tick (we call these "sensors"):
- How far away the opponent is
- The angle to the opponent (two numbers: sin and cos)
- How close the north/south wall is
- How close the east/west wall is
- How fast the creature itself is currently going
- How much stamina (energy) it has left

The brain processes these seven numbers and outputs two numbers: a speed change and a turn change. That's the entire decision the creature makes, every tick.

### Genes

A "gene" here just means a number we can tweak. Every creature is described by a long list of numbers (its **genome**). The first 5 numbers describe the body (speed, turn rate, sensor range, body size, catch radius). The rest describe the brain (the strengths of the connections between brain cells).

This entire genome is what evolution will optimize.

---

## Part 3: The Three Brains

This is the experimental variable. The same body, the same arena, the same rules — but three different brain designs.

### Brain 1: Hebbian network

Named after Donald Hebb, who wrote in 1949 that "neurons that fire together wire together." This brain's special feature is that **the strengths of its internal connections change while the creature is alive**.

Think of it like a person learning during a single chase. The first time you see the prey duck behind a rock, your brain weakly remembers "rocks hide things." The fifth time, the memory is stronger and you start anticipating it. Hebbian networks do something like this, automatically, based on which connections are firing together.

**Key property:** can adapt within one episode (one chase).

### Brain 2: Echo State Network (ESN)

Named because internal activity "echoes" through the network. Imagine a pond: you throw a pebble in, ripples spread, bounce off the edges, and for a few seconds the surface remembers the pebble even after it has sunk.

An ESN has a big tangled mess of internal connections (the "reservoir") that ripples in complex ways. The connections themselves never change — but the *pattern of activity* in the reservoir at any moment carries information about what happened a few ticks ago. The brain learns to read this ripple-pattern to decide what to do.

**Key property:** remembers recent history through activity patterns, not through changing wiring.

### Brain 3: MLP (Multi-Layer Perceptron)

The dumb baseline. A standard feedforward network — sensors come in, signals flow forward through some processing layers, decisions come out. No memory of any kind. Whatever it does, it does based purely on what it sees right now.

**Key property:** no memory at all.

### Why three?

If we only compared Hebbian vs ESN and found they differed, we couldn't tell whether "memory matters" or whether "the *kind* of memory matters." Adding MLP (no memory) gives us a control: a difference between Hebbian and MLP means "having memory matters at all," while a difference between Hebbian and ESN means "the kind of memory matters specifically."

---

## Part 4: Evolution

You don't *teach* these creatures. You *evolve* them.

### The basic loop

1. Generate a population of 50 random creatures.
2. Have each one play the chase game several times. Score them by how well they did.
3. Take the best ones. Make slight random tweaks to their genomes (mutations). Throw away the worst.
4. Repeat for 200 generations.

By the end, the population has been pushed toward genomes that play the game well. The best creature at the end is called the **champion**.

### CMA-ES

The actual mutation strategy used here is called **CMA-ES** (Covariance Matrix Adaptation Evolution Strategy). The details aren't important. What matters:
- It's a smart way to decide *where* to mutate. It learns which directions in genome-space are paying off and concentrates mutations there.
- It maintains a "cloud" of candidate genomes. Each generation, it shifts the cloud toward better-performing regions.
- **Downside:** it converges to *one* solution per run. It doesn't try to maintain variety.

### Co-evolution

Predator and prey evolve **simultaneously**. The predator gets better, which forces the prey to get better, which forces the predator to get better. This is an "arms race." Both populations are moving targets for each other.

### Hall of Fame

A worry with co-evolution: what if a predator gets really good at chasing today's prey, then tomorrow the prey switches strategies and the predator falls apart? To prevent this, we keep an archive of strong past opponents and force each new generation to also handle them. This is called a **hall of fame**.

### Replicates

One run of evolution is noisy. The random starting population, the random mutations, the random opponents — they all affect the outcome. So we run the whole thing many times with different random seeds and report averages. Each run is a **replicate**.

A crucial trick: replicate #5 of Hebbian, replicate #5 of ESN, and replicate #5 of MLP all use the same random seed for initial conditions. This is called a **paired seed**. It means cross-controller comparisons aren't contaminated by "well, Hebbian just got luckier random starts."

---

## Part 5: Full vs Partial Observability

This is the key experimental knob.

- **Full observability:** the predator can always see the prey, even through obstacles ("X-ray vision"). The prey can always see the predator. No occlusion, no fog.
- **Partial observability:** if the opponent is too far away, or hidden behind an obstacle, the sensors go blank. The creature has to *remember* where the opponent was last seen and act on that memory.

Partial mode is the one where memory should pay off. In full mode, everyone can see everything, so a memoryless brain has no disadvantage.

This is the whole experimental design in one sentence: **compare three memory types under conditions where memory should matter (partial) and where it shouldn't (full).** If memory is doing real work, we should see the memory-bearing brains pull ahead in partial mode.

---

## Part 6: Why Catches Aren't Pegged at 100%

Early versions had a problem: the predator caught the prey almost every single time, which means there was nothing to measure. If everyone scores 100%, you can't compare anyone.

Several balance mechanisms fix this:

1. **Predator speed handicap.** Predator's maximum speed is 10% slower than prey's. This makes escape physically possible.
2. **Stamina.** Both creatures have a finite energy reserve that drains when sprinting and refills when resting. You can't just floor it forever.
3. **Obstacles.** They block movement and, in partial mode, block line-of-sight. They give the prey somewhere to hide.
4. **Catch radius cap.** The predator can't evolve an arbitrarily huge "grabbing zone."

With all of these in place, partial-mode catch rates land around 70% — high enough that the predator is meaningfully evolving, low enough that the prey has room to improve.

---

## Part 7: The Experiments

We don't just measure "who catches whom how often." We run a battery of tests designed to answer specific questions. Here's each one.

### Experiment 1: PERMANOVA on body shape

**Question:** Do the three controllers evolve different bodies?

**Method:** Collect the body genes (5 numbers describing the body) of every champion. Group them by which controller they used. PERMANOVA is a statistical test that asks: "are these three groups of body-shape vectors really different from each other, or do they overlap so much that the apparent differences could just be random?"

**Why it matters:** if memory shapes evolution, controllers should produce different bodies. This is the most direct test of the headline question.

### Experiment 2: PERMANOVA on behavior

**Question:** Do the three controllers behave differently in the arena, even if their bodies look the same?

**Method:** Same as above but on three behavior numbers (catch rate, time-to-catch, average separation distance) instead of body genes.

**Why:** maybe bodies converge but hunting styles diverge. We want both views.

### Experiment 3: Random-genome floor

**Question:** Is the evolved predator actually doing something, or could a totally random brain do just as well?

**Method:** Generate fully random predator brains. Pit them against the evolved prey champions. Their catch rate is the "floor" — the baseline that evolution has to beat.

**Why:** without this, we can't tell whether a 70% catch rate is impressive or trivial.

### Experiment 4: Lesion tests

**Question:** Is the memory actually being used? Or did evolution just ignore it?

**Method:** Take an evolved Hebbian predator. Surgically disable its plasticity (freeze the wiring so it can't change during the chase). Re-run the chase. Did performance crash?

For ESN, the lesion is: scramble the reservoir state every tick, killing its ability to carry information through time.

(MLP has no memory to lesion, so it's skipped here.)

**Why:** if you remove the memory and performance stays the same, the memory was never doing anything. If performance collapses, the memory was load-bearing.

### Experiment 5: Opponent-identity test

**Question:** Is the predator using its memory to *model this specific opponent's tricks*, or just for generic short-term tracking?

**Method:** Start a chase normally. Halfway through, secretly swap the prey's brain for a different replicate's prey brain (without moving the prey's body). If the predator was modeling its specific opponent, this swap should confuse it badly. If the predator was just doing generic "remember where it was, head that way," the swap shouldn't matter.

**Why:** this distinguishes two very different uses of memory. "Opponent modeling" is a sophisticated capability; "occlusion bridging" (remembering where something went behind a rock) is a much simpler one. They look the same in the catch-rate numbers but mean very different things.

### Experiment 6: Cross-architecture tournament

**Question:** Do controllers specialize against their own kind, or is their strategy general?

**Method:** Make every predator champion play every prey champion. Build a 3×3 grid of catch rates. If, say, ESN predators are much better against ESN prey than against MLP prey, that's "home advantage" — evidence of specialization.

**Why:** specialization would suggest the predator's evolved strategy is tuned to its co-evolved opponent. Lack of specialization suggests the strategy is generic.

### Experiment 7: Body-vs-controller swap

**Question:** When the champion wins, is it because of its body or its brain?

**Method:** Take a champion. Run it with: (a) original body + original brain, (b) random body + original brain, (c) original body + random brain. Whichever swap hurts more tells you which part was doing the work.

**Why:** the whole project is about whether memory (brain) shapes bodies. If the body doesn't actually matter for performance, the answer is automatically interesting.

### Experiment 8: Kinematic features

**Question:** Even if bodies and basic behavior numbers look similar, do the controllers *move* differently?

**Method:** Compute four motion statistics from each chase trajectory:
- **Exertion:** how hard the creature pushes throughout the chase
- **Turn rate:** how sharply it turns
- **Turn autocorrelation:** does it turn smoothly (one direction for a while) or jitter back and forth?
- **Path straightness:** does it move in roughly straight lines or curl around?

Compare these between controllers using a Mann-Whitney U test (a robust comparison of two distributions of numbers).

**Why:** these are finer-grained behavior descriptions. Two creatures with the same catch rate might still move very differently.

---

## Part 8: The v3 Additions

Version 3 (this fork) added several experiments to address weaknesses in v2.

### Experiment 9: Sensor flip — the "fair test" for Hebbian

**Question:** If we change the rules halfway through a chase, does Hebbian's within-lifetime plasticity finally pay off?

**Method:** At step 300 (out of 600), the seven sensor channels are scrambled. What was previously "distance to opponent" might now be reading as "wall proximity." The mapping from inputs to "what they mean" is broken. A memoryless brain has to evolve to handle this across generations; a Hebbian brain *might* be able to adapt within a single chase.

**Why:** this is the experiment v2 should have run. The headline question — does memory matter — only makes sense if the environment actually demands the kind of memory the controller offers. Hebbian's whole pitch is within-lifetime adaptation. Give it a task where within-lifetime adaptation is needed.

### Experiment 10: Trajectory PERMANOVA

**Question:** Maybe substrates DO produce different bodies, but only briefly, before evolution erases the differences. Does the v2 analysis miss this by only looking at the final generation?

**Method:** Save the entire population every 25 generations. Run the body-shape PERMANOVA at each checkpoint, not just at the end.

**Why:** evolution often shows transient differences that get erased as everyone converges to the same good solution. Looking only at the endpoint hides this.

### Experiment 11: OpenAI-ES (alternative optimizer)

**Question:** Is Hebbian's high run-to-run variance a property of plasticity itself, or a quirk of the CMA-ES algorithm?

**Method:** Re-run the evolution using a completely different optimization algorithm (OpenAI-ES) and check whether Hebbian still varies wildly between replicates.

**Why:** if changing the optimizer fixes the variance, we've been blaming the wrong thing.

### Experiment 12: Stat budget

**Question:** What if the predator can't just max out every stat at once? What if speed costs come at the expense of sensor range, etc.?

**Method:** Add a constraint: the sum of (speed + turn + sensor + catch radius) cannot exceed a budget. Now evolution has to *choose* a specialization.

**Why:** without trade-offs, every evolved predator looks the same (maxed out everything). With trade-offs, substrates might pick *different* specializations and that would show up as a body-shape difference.

---

## Part 9: The Results

Here is the honest summary of what each experiment produced.

### Result 1: Bodies don't differ

The body-shape PERMANOVA found nothing. At n=10 replicates there was a hint of a difference; at n=20 it disappeared. The "effect size" shrank as more data came in, which is the classic signature of small-sample noise being mistaken for a real effect. **The three controllers evolve essentially the same bodies.**

### Result 2: Behavior differs — but mostly because of Hebbian

The behavior PERMANOVA was statistically significant in v2. But when v3 re-ran the analysis excluding Hebbian, ESN and MLP were indistinguishable. So the "controllers behave differently" finding really means **Hebbian behaves badly, the other two are interchangeable.**

### Result 3: Memory is being used

Lesion tests proved evolved Hebbian and ESN predators rely on their memory. Disabling it crashes their catch rate to roughly the random-brain baseline.

### Result 4: But memory isn't winning

Despite memory being used, the memoryless MLP catches prey at least as well as ESN, and *much* better than Hebbian. In partial mode (where memory should help): MLP 77%, ESN 75%, Hebbian 49%. **The thing that was supposed to be a disadvantage (no memory) turned out not to be one.**

The synthesis: memory is a "crutch, not a capability." Evolution found memory-using strategies in the controllers that had memory available, but those strategies aren't actually better than reactive (memoryless) ones. The memory got *used* without paying off.

### Result 5: The memory isn't sophisticated

The opponent-identity test showed that swapping the prey mid-chase didn't confuse the predator. So the predator isn't doing "I know how this specific opponent moves" reasoning. It's doing something much simpler: "I last saw it heading that way, so I'll head that way too." This is called **occlusion bridging** — remembering across moments when the opponent is hidden — and it's something any of the three substrates can do equally well.

This explains why bodies don't differ: the task doesn't actually require the *kind* of sophisticated memory that would distinguish Hebbian from ESN. It only requires generic short-term tracking, which all three solve.

### Result 6: Hebbian is unstable

Across replicates, Hebbian's catch rate has roughly 1.5× the spread of ESN's or MLP's. About half of Hebbian runs end in **disengagement** — a failure mode where the predator and prey stop interacting altogether and neither side improves. The other half work fine.

Interpretation: plasticity makes individual brains more adaptive but makes the *evolution* process noisier, because the brain you're scoring keeps changing during the chase. CMA-ES handles noisy scores badly, so Hebbian runs are more likely to derail.

### Result 7: Predator is fast, prey is maneuverable

Contrary to the original prediction, evolution made the **predator** the fast one. It maxes out its speed gene to overcome the 10% handicap, becoming a fast straight-line interceptor. The prey evolves slower top speed but 2–8× the predator's turning ability. Of the three substrates, ESN evolves a distinct evasion style: "fast directional darting" — high turn rate combined with high path straightness, meaning it commits to an escape direction while micro-steering aggressively. This was the one kinematic feature where the substrates differed in a statistically defensible way.

### Result 8: The v3 sensor-flip experiment didn't help Hebbian

Hebbian still came out worst. Whatever within-episode adaptation it's supposed to be capable of, it didn't deliver under this setup. There are reasonable caveats (the version of Hebbian used here is unmodulated, which is known to be a weak form of plasticity), but on the face of it, the fair test produced another loss for Hebbian.

### Result 9: Substrates DO differ briefly, early on

The trajectory PERMANOVA caught a real finding the v2 analysis missed: at around generation 25–50, the three controllers HAVE evolved different bodies. By generation 200 (the only point v2 looked at), CMA-ES has compressed everyone to the same shape. So the v2 "no morphology difference" conclusion was partially an artifact of *when* we looked.

This is the cleanest novel v3 result, but it's still borderline statistically — promising rather than proven.

### Result 10: The alternative optimizer experiment broke

OpenAI-ES never converged (the population stayed stuck at random-brain levels for all 200 generations). So we can't answer whether Hebbian's variance is a CMA-ES artifact. The experiment needs to be re-run with different hyperparameters.

### Result 11: Stat budget hints at substrate differences

When we forced trade-offs (you can't max everything), the body-shape difference between controllers got bigger (effect size tripled). Not yet statistically significant, but trending in the direction of "controllers DO pick different specializations when forced to choose." This suggests the original setup was too permissive — by letting evolution max out everything, it never had to express substrate preferences.

---

## Part 9.5: A Plot Twist — The Analysis Pipeline Had Bugs

After arriving at the conclusions above, we audited the analysis code (`analysis.py`) and found four bugs that changed several headlines.

### What the bugs were

1. **Trial length was hard-coded at 300 steps.** Training was at 600 steps, with the sensor flip kicking in at step 300. So the analysis was *ending* every chase exactly when the sensor flip would begin. Any catch that would naturally happen in steps 300–600 was being scored as "escape." This made it look like the predators failed much more often than they actually did.

2. **Obstacle randomization was silently turned off.** The analysis code wasn't telling the simulator to use random obstacles, so even though training had been done on randomized arenas, the analysis was evaluating on the old fixed three-obstacle layout. Champions were being tested on a world they weren't trained for.

3. **Two key experiments were dead code.** The opponent-identity test and the kinematic features test were defined in `analysis.py` but never actually called from the main pipeline. The companion document repeatedly called them "flagship findings" — but they had never been run on the n=20 sweep at all.

4. **No pairwise statistical comparisons of catch rate.** Only the omnibus PERMANOVA was being run; there were no head-to-head tests like "is Hebbian's catch rate actually different from MLP's after controlling for multiple comparisons?"

### How the results changed after fixing the bugs

| | Buggy analysis | Fixed analysis |
|---|---|---|
| MLP catch rate | 0.61 | **0.78** |
| ESN catch rate | 0.59 | **0.69** |
| Hebbian catch rate | 0.37 | **0.66** |
| Hebbian's plasticity lesion impact | −0.30 | **−0.50** |

Two big shifts:

**The Hebbian "failure" was mostly an evaluation artifact.** Hebbian wasn't catching at 0.37 because it couldn't catch — it was catching late, after step 300, where the buggy analysis had stopped looking. Under fair evaluation Hebbian is at 0.66, close to MLP's 0.78 and ESN's 0.69.

**No pairwise difference between controllers is statistically significant after this fix.** When you do the head-to-head comparisons:
- MLP vs Hebbian: p = 0.28 (not significant)
- MLP vs ESN: p = 0.31 (not significant)
- ESN vs Hebbian: p = 0.87 (not significant)

So the previous "MLP wins clearly, Hebbian loses clearly" story doesn't hold once you do the statistics properly.

**The opponent-identity finding was finally measured at n=20 under proper conditions, and it replicated cleanly.** All three controllers show Δ ≈ 0 when you swap the prey mid-chase. The "memory is just occlusion-bridging, not opponent modeling" conclusion is confirmed.

**The lesion finding got stronger.** Disabling Hebbian's plasticity hurts performance even more than the buggy analysis showed (Δ = −0.50, almost double the previous estimate). So memory is genuinely doing more work in these brains than the buggy numbers suggested.

**The "ESN evolves a distinct fast-darting style" claim partially survived.** ESN's path straightness is significantly different from Hebbian's — but no longer significantly different from MLP's under the harder evaluation. So that signature is regime-dependent, not universal.

### What this means

The lesson here is uncomfortable but useful: **the experimental pipeline is part of the experiment.** Bugs in how you measure results can produce findings that look real but disappear when you fix the bugs. The earlier draft of this guide reported findings that don't survive proper evaluation — particularly the dramatic Hebbian gap.

The revised picture after the bug fix is cleaner and weaker: the substrates are even more similar than we thought, especially in their measurable behavior. The differences that survived (lesion impact, ESN vs Hebbian kinematics, Hebbian's run-to-run variance) are real but smaller than the buggy analysis suggested.

---

## Part 10: The Bottom Line

The headline finding, honestly stated (revised after the Part 9.5 bug fixes):

> Under this arena, this optimizer, this set of constraints, and the simplest form of Hebbian plasticity, the three memory substrates do not evolve meaningfully different bodies. Their measurable behavior — catch rate, time to catch, separation — does not show statistically significant pairwise differences either, once chases are allowed to play out for the full training length. The memoryless baseline (MLP) is the highest-mean catcher, but its lead over the memory-bearing controllers is not statistically defensible. The memory-bearing controllers do use their memory (lesion tests collapse them to the random-brain floor), but they don't outperform a memoryless baseline. The original hypothesis (memory shapes embodied evolution) is not supported here.

This is a useful negative result, but with caveats:

1. **The arena may not have actually tested the hypothesis.** If the task only requires generic short-term tracking, no substrate difference is *expected*. The opponent-identity result strongly suggests this is what happened.
2. **The Hebbian rule used was the simplest possible.** Modern plastic-network research uses reward-modulated rules, not raw Hebb. A negative result here partially confounds "the arena doesn't reward plasticity" with "vanilla Hebb is too weak."
3. **The v3 follow-ups (sensor flip, OES, stat budget) have known gaps** that haven't been closed — they were designed to address weaknesses in v2 but each has its own incomplete portion.
4. **Settings sensitivity is high.** Several constants (predator speed factor, stat budget threshold) sit near "tipping points" where small changes flip which side dominates. Results inherit that fragility.

So the honest story is something like: **we built a chase arena that turned out to mostly reward reactive policies; substrates that had memory used it, but it didn't win them anything over the memoryless control; and the experiments designed to make memory matter either weren't run with the right controls or didn't push hard enough.**

The most defensible single sentence to take away: *Evolution will only differentiate brain substrates on capabilities the environment actually tests, and this environment turned out not to test the ones that distinguish these brains.*

There's also a methodological lesson worth carrying forward: **measurement bugs in an analysis pipeline can produce dramatic findings that vanish under audit.** A finding is only as trustworthy as the code that measured it.

---

## Part 11: What v4 changes (and why)

The audit in Part 9.5 didn't just clean up the analysis — it surfaced design flaws in the *experiment* that nobody noticed until late. v4 is a follow-up fork that fixes them so the next sweep doesn't inherit the same problems. The four most important:

1. **Predator fitness used to be all-or-nothing.** Either the predator caught the prey (fitness ≥ 1.0) or it didn't (fitness = 0.0). A predator that missed by one tick scored exactly the same as a predator that wandered the whole episode. This left the evolutionary algorithm with no gradient information about "close misses" — and a brain whose policy changes mid-trial (Hebbian) is exactly the kind of brain that needs that gradient. v4 adds a small continuous bonus for "you got within X of the prey" so close misses score higher than total failures. This may be the single biggest reason the v3 Hebbian runs looked so noisy.

2. **Every ESN replicate searched the same reservoir.** The Echo State Network has a fixed random recurrent matrix that doesn't get evolved — only the output weights do. In v3, that recurrent matrix was identical across every replicate, because it was seeded by a single hard-coded number. So "ESN replicates are more consistent than Hebbian replicates" was partly an artifact of all the ESN replicates literally sharing the same dynamical core. v4 derives the reservoir seed from the replicate number so each ESN replicate gets its own.

3. **Each brain was evaluated once per opponent.** The score CMA-ES sees for each individual was the result of a single chase per opponent. One unlucky spawn and your fitness drops by 0.5 even if your policy was good. v4 averages over 3 episodes per opponent — roughly halving the noise on each individual's score. This costs ~3× more wall-clock time per training run.

4. **There was a new question that vanilla Hebbian can't fairly answer.** The "sensor flip" experiment swaps the input wiring mid-trial to demand within-lifetime adaptation — exactly what Hebbian is supposed to be good at. But vanilla Hebbian has no reward signal: it can't tell whether its weight changes are helping. v4 adds a new controller called `mod_hebbian` (modulated Hebbian) that gates its plasticity by a single evolved gene multiplied by "did the prey get closer?". It's a minimal step toward the reward-modulated plasticity used in modern plastic-network research, and it gives plasticity a fair shot at the sensor-flip test.

There's also a body-noise perturbation (`PP_V4_HEADING_NOISE_STD`) that addresses something Part 9 didn't quite catch: even a "memoryless" MLP has implicit memory in the agent's body — the body's heading persists between ticks, so a policy that says "keep going the way you're already going" is using the body as a memory storage device. Adding random heading noise disrupts this, and lets us ask "if we strip out body-as-memory, does the gap between MLP and the memory-bearing controllers grow?" That experiment is opt-in, not part of the v4 headline.

What v4 will *not* change: the central question, the arena, the three core substrates, the partial-observability test, the lesion analysis. The v4 hypothesis is that under proper fitness shaping and fair ESN seeding, the Hebbian inter-replicate variance regime will partially or fully disappear — meaning the v2/v3 "Hebbian disengagement" finding was largely an experimental setup artifact rather than a substrate property. If that's what the v4 sweep shows, the project's bottom-line conclusion will be even cleaner than Part 10's already-cautious story: not just *the arena didn't reward memory*, but also *the analysis-pipeline noise was hiding how similar the substrates actually are.*

---

## Part 12: What v4 actually showed (n=10)

We ran the v4 sweep at n=10. Two things happened that you'd want to know about, and one big surprise.

### What replicated cleanly

- **Memory is being used.** Disabling Hebbian's plasticity drops its catch rate from 0.875 to 0.020 — collapses to the random-brain floor. Disabling the ESN's reservoir state does the same (0.865 → 0.040). When evolution has memory to use, it uses it.
- **The memory isn't tracking the opponent specifically.** Mid-trial prey-swap test changes catch rate by less than 3% for every controller. So it's still occlusion-bridging, not opponent-modeling. v2 → v3 → v4 — this one keeps surviving.
- **The brain matters more than the body.** Swapping in a random brain hurts more than swapping in a random body, for all four controllers. The embodied-cognition strong claim is still falsified.

### What changed (and is actually quite big)

- **The Hebbian disengagement phenomenon disappeared.** v3 had Hebbian replicates ranging from 0.15 to 0.85 — some runs basically gave up. v4 has Hebbian replicates from 0.55 to 1.00, mean 0.875 — no disengagement anywhere. The fitness-shaping fix from Part 11 was apparently fixing the *cause* of the disengagement, not just smoothing the fitness. The v3 conclusion that "plasticity destabilises evolution as a substrate property" doesn't survive — it was a rank-noise artifact of the binary fitness cliff.

- **The catch rate is now too high.** v3 partial mode landed around 0.69 — contestable, prey winning a real fraction of trials. v4 is at 0.87 — predator basically always wins. This isn't great experimentally: when everything is near the ceiling, small differences between substrates can't be measured. The fix is a one-line recalibration of the predator's speed handicap (`PP_PRED_SPEED_FACTOR = 0.85` instead of 0.9), and the lesson is that the arena's balance levers are coupled — fixing the fitness cliff tipped the predator/prey balance.

- **No two controllers are statistically distinguishable on catch rate.** Every pairwise test fails the multiple-testing correction. Even raw α=0.05 doesn't catch any pair. This is consistent with the substrate-similarity story but it's also partly the saturation problem masking signal.

### The surprise — modulated Hebbian

We added a new controller called `mod_hebbian` (modulated Hebbian) for v4. It's the same plasticity rule as plain Hebbian, but with one extra evolved gene that gates *when* the rule is allowed to update the weights. The gate is multiplied by "did the prey just get closer or farther," so it's a crude version of "modulate plasticity by reward." This was supposed to give plasticity a fair shot at the sensor-flip experiment.

What we found instead:

- **mod_hebbian's catch rate is the highest of the four** (0.920) — though not significantly different from the others.
- **mod_hebbian's plasticity lesion barely hurts** (Δ=+0.060). Plain Hebbian's plasticity lesion is catastrophic (Δ=+0.855). So when you take away the within-trial weight changes from mod_hebbian, performance drops by 6 percentage points; when you do the same to plain Hebbian, it collapses to floor.

This is genuinely strange. Two physically plausible explanations:

1. **The modulation gate became the load-bearing piece.** Even with W1 frozen, the controller still does forward inference. mod_hebbian's evolved *starting* weights may be a good MLP-style policy on their own, with modulation acting as a small refinement. Plain Hebbian's starting weights aren't a good policy by themselves — they were evolved expecting plasticity to fix things during the trial.

2. **Evolution silenced the modulation gate.** If the evolved `modulation_scale` gene ended up near zero across replicates, the modulation never fires, the rule self-silences, and mod_hebbian effectively *is* an MLP. Lesioning it then has nothing to lesion.

These are distinguishable: there's a second lesion mode (`lesion_modulation`) that disables only the gate, not the plasticity. It's implemented in the code but isn't called by the analysis pipeline yet. Until that's wired in, the mod_hebbian story stays ambiguous — but it's the most interesting finding in v4 either way.

### Bugs found while reading the results

The audit pattern from Part 9.5 repeated itself. Four bugs surfaced during the v4 analysis pass:

- **Bug A** (the big one): the analysis pipeline wasn't passing the per-replicate ESN reservoir seed, so every v4 ESN champion would have been evaluated against the *wrong* reservoir. The champions are tuned to their training reservoir; evaluating them on a different one gives near-random output. Smoke test: same ESN champion scored 0.500 with the correct seed, 0.000 with the wrong one. Without this fix, all v4 ESN numbers would have looked like a broken controller.

- **Bug B**: the lesion analysis only checked for plain Hebbian and ESN, silently skipping mod_hebbian. So mod_hebbian's lesion Δ would have been 0 (intact == lesion because no flag was being set).

- **Bug G**: the directory-name regex used `[a-zA-Z0-9]+` for the controller name, which doesn't match the underscore in `mod_hebbian`. The first analysis output showed only 30 runs / 3 controllers despite 40 directories existing. Silent drop, no error. Caught only by noticing the run count was off.

- And the prey-side fitness cliff bug, which the user spotted from the live training output.

Pattern: each of these would have produced plausible-looking but wrong numbers. None would have crashed. This is why "the experimental pipeline is part of the experiment" remains the right lesson — and why every claim should be re-checked against bug-fixed code.

### What's the actual bottom line right now

After v4 n=10:

> *Across four substrates under proper fitness shaping, the catch rate is saturated near 0.87 and no pairwise difference is statistically defensible. Memory is causally used (lesion). Memory is opponent-agnostic (opp-id). Controller does more than body (swap). All of that replicates from v2/v3. The v3 "Hebbian disengagement is a substrate property" finding was wrong — it was a rank-noise artifact and disappears under continuous fitness. The novel v4 finding is that modulated-Hebbian's plasticity barely matters under lesion, suggesting either evolution silenced the modulation gate or it found a non-plastic policy that works — but the test that disambiguates this is implemented in the code and just needs to be called from the analysis pipeline.*

Two steps left to make the n=10 narrative tight enough to talk about:
1. Wire the `lesion_modulation` probe through (5-min code change).
2. Recalibrate the predator handicap, then re-run at n=10 to see if catch rate drops into the 0.65-0.75 range where substrate signal could survive correction.

Then push to n=20 at the recalibrated regime and see whether the morphology PERMANOVA (currently VR=0.136, p=0.133 — directional, not significant) crosses into formal significance.
