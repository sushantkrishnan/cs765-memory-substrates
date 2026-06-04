# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`README.md` is the authoritative reference for commands, CLI flags, the results directory layout, and how to interpret each statistic. Read it first for anything operational. `v4_changes.md` is the running audit log of everything that changed since v3 — read it before assuming any v3 behaviour still holds. This file covers the cross-file architecture that isn't obvious from any single source file.

## v4 status (this fork)

This is **v4**, a fork of v3 that addresses methodological confounds the v3 audit (`project_companion.md` §15) surfaced. The complete list with status flags is in `v4_changes.md`; the headline changes are:

- **Smooth predator fitness** (`PP_V4_FITNESS_SHAPING=1` default). v3 returned `pred_fitness ∈ {0} ∪ [1.0, 1.5]` — a 1-unit cliff between "caught at final step" and "near miss." v4 adds a continuous `α · (1 − min_dist_seen / DIAGONAL)` term, bounded by `α=0.3` so caught (≥ 1.0) still outranks uncaught (≤ 0.3). Likely the largest single behaviour change in v4; the Hebbian disengagement regime was probably partly a rank-collapse artifact of the binary fitness.
- **Per-replicate ESN reservoir** (`PP_V4_ESN_RESEED=1` default). v3's `RESERVOIR_SEED = 0xE5C05EED` was shared across every ESN replicate — "ESN has lower inter-replicate variance" was partly methodological. v4 derives the seed from the training `seed` (= `1000 + replicate`) and caches reservoirs by seed. Controller contract now includes an optional `replicate_seed=None` kwarg; Hebbian/MLP accept-and-ignore.
- **`N_EPISODES = 3`** (was 1; opt-out `PP_V4_N_EPISODES=1`). Halves per-individual SE.
- **New controller `mod_hebbian`** — reward-modulated Hebbian, one extra evolved gene (`modulation_scale`) gates Δw by `tanh(scale · Δdist)`. Exposes both `lesion_freeze_plasticity` and `lesion_freeze_modulation` so analysis can decompose "rule helps" vs "modulation helps." File: `modulated_hebbian.py`. Registered with hidden size 10 (paired comparison with `hebbian`).
- **Body-noise perturbation** (`PP_V4_HEADING_NOISE_STD`, default `0.0`). Controller-agnostic Gaussian noise on agent.angle each step. Disambiguates body-as-memory from controller-as-memory via paired manipulation — replaces the originally-planned "MarkovMLP" class with a cleaner same-controller comparison.
- **PERMANOVA matrix uses `mean_catch_step_caught`** instead of the failure-aliasing `mean_catch_step`. CSV header renamed so downstream consumers can't quietly inherit v3 semantics.
- **HoF regression test** (`tests/test_hof.py`). Locks in the v3 §15 fix.
- **`v4_smoke_test.sh`** — HoF tests + 5-gen training on each controller + v3-compat check. Run this after any code change before committing to a sweep.

**Scope-cut from v4:**
- v3's OpenAI-ES disambiguation (critique #4). The substantive question is largely answered by fitness shaping + per-replicate ESN seeding; MAP-Elites is promoted to Phase 2.2 as the second-optimizer test. `openai_es.py` stays in the tree but unused.

### How to run v4

The README has the canonical runbook. In one line for memory:

```bash
# Smoke test (always run this first; ~2 min)
bash v4_smoke_test.sh

# Headline sweep (4 controllers × n=20 × 200 gens × 600 steps × N_EPISODES=3; ~12 h)
for r in {0..19}; do
  for c in hebbian mod_hebbian esn mlp; do
    PP_RANDOMIZE_OBSTACLES=1 PP_STAT_BUDGET=2.5 \
    PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 \
    python3 evolution_gym.py --controller $c --observability partial --replicate $r \
        --generations 200 --max-steps 600 --snapshot-every 25 \
        --results-root ./results_v4_headline
  done
done

# Analysis — env vars MUST match training (v3 §15 gotcha persists)
PP_RANDOMIZE_OBSTACLES=1 PP_STAT_BUDGET=2.5 \
PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 \
python3 analysis.py --observability partial \
    --results-root ./results_v4_headline --max-steps 600
```

To exactly reproduce v3: `PP_V4_FITNESS_SHAPING=0 PP_V4_ESN_RESEED=0 PP_V4_N_EPISODES=1`.

### v3 status (historical context)

This is **v3**, a fork of v2 that addresses eight specific critiques of the original study. See `project_companion.md` §13 for the full critique list and rationale. Headline differences from v2:

- **Genome padding** (`PP_GENOME_PADDING=1`, default on): all three controllers see the same CMA-ES search dimensionality (matched to ESN). v2 had Hebbian 147 / ESN 220 / MLP 151 — those are not equivalent search problems.
- **Second optimizer**: `--optimizer openai-es` runs a from-scratch OpenAI-ES (Salimans 2017) in place of CMA-ES. Use it to test whether the v2 Hebbian disengagement variance is a CMA-ES artifact or a substrate property.
- **Population snapshots**: `--snapshot-every N` saves the full population every N gens to `populations/gen_NNNN.npz`. `analysis_trajectory.py` runs PERMANOVA on these to track *when* substrate divergence appears.
- **Randomized obstacles** (`PP_RANDOMIZE_OBSTACLES=1`): obstacle layout resampled per trial. Prevents champions from memorizing arena geometry.
- **Held-out eval arena** (`PP_EVAL_ARENA_SEED=N`): evaluate champions on a *different* obstacle layout than they trained on. Standard ML hygiene; tests generalization.
- **Sensor-flip non-stationarity** (`PP_SENSOR_FLIP_STEP=150`): at step 150 of each trial, the 7 sensor channels are permuted. The substrate-separation experiment — directly demands Hebbian's within-lifetime plasticity. **Re-evolve** under this pressure (don't just eval existing champions). For plasticity to have a fair chance, pair with `PP_SENSOR_FLIP_RAMP=N` (gradual blend over N steps; default 0 = hard cliff) and `--max-steps M` (longer trial; default 300). Recommended: `PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 --max-steps 600` — 300 unperturbed steps to set up policy, 80-step transition window, 220 steps post-ramp for adaptation.
- **PERMANOVA without Hebbian**: `analysis.py --exclude-controller hebbian` reports whether ESN-vs-MLP separates on its own (v2's significant behavioural PERMANOVA was largely driven by Hebbian's disengagement-driven low catch rate).
- **Principled stat-budget calibration**: `calibrate_stat_budget.py` sweeps T values and picks the one maximizing the chase-evasion engagement-window fraction, replacing v2's anecdotal "T=2.5 looks good".
- **Gymnasium env deleted**: the v2 `predator_prey_env.py` was a dual-physics-sync hazard supporting a PPO comparison that never ran. Removed in v3.

All v2 env vars (`PP_PRED_SPEED_FACTOR`, `PP_STAMINA_*`, `PP_CATCH_RADIUS_MAX`, `PP_STAT_BUDGET`) still work identically. All v2 defaults preserved — `python3 evolution_gym.py --controller hebbian --observability partial --replicate 0` reproduces v2 behaviour modulo genome padding (set `PP_GENOME_PADDING=0` to recover that too, e.g. for re-evaluating saved v2 champions).

## What this project is

A comparative evolutionary-robotics study: three neural controllers (`hebbian`, `esn`, `mlp`) are co-evolved in a 2D predator-prey arena, then compared statistically to answer whether memory substrate selects for different morphology/behaviour. There is no test suite or build step — the "build" is running evolution sweeps, and validation is the analysis pipeline's statistical output.

## Common commands

```bash
# One evolution run (writes results/<controller>[_partial]_rep<N>/)
python3 evolution_gym.py --controller hebbian --observability full --replicate 0 --generations 200

# Quick smoke test (seconds, not minutes)
python3 evolution_gym.py --controller mlp --generations 5 --pop 10 --workers 2

# Analysis pipeline over all matching runs for one observability mode
python3 analysis.py --observability full

# Chase GIFs
python3 make_chase_gif.py
```

A full run is ~3 min per controller-replicate on an M4 Pro at v3 defaults (300-step trials); ~5 min at `--max-steps 600`. The full v3 sensor-flip grid (3 controllers × 10 reps × 200 gens × 600 steps) is ~40 min total. Always use the smoke-test form when verifying code changes.

### v3 experiments on disk (as of 2026-05-31)

- `results_v3_full_n20/` — **post-audit headline sweep.** n=20 partial, `--max-steps 600`, `PP_RANDOMIZE_OBSTACLES=1 PP_STAT_BUDGET=2.5 PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80`, CMA-ES. Analysis pipeline was re-fit against four bugs found in `analysis.py` during the same pass — pass the matching env vars + `--max-steps 600` when re-running analysis or numbers revert to the buggy pre-fix regime. See `project_companion.md` §15 for the bug list and revised conclusions.
- `results_v3_flip/` — n=10 partial sweep, max_steps=600, `PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80`, CMA-ES. **`PP_RANDOMIZE_OBSTACLES` was NOT set** — champions trained on the fixed v2 obstacle layout. Pre-fix analysis numbers in §14; superseded by `results_v3_full_n20/`.
- `results_v3_flip_oes/` — n=5 Hebbian-only OpenAI-ES disambiguation. Predator population stalled at the random-genome floor; the disambiguation question is unresolved until OES is verified to converge on a simpler problem (run the MLP-no-flip sanity check first).
- Pre-v3 v2 datasets (`results/`, `results_budget*/`) are NOT in this fork — they live in `/Users/sushi/hepbian network v2/` if you need them.

### analysis.py CLI gotcha (post-2026-05-31 audit + 2026-06-01 v4 audit)

`analysis.py` evaluates champions through `run_trial`. For training-conditions evaluation you must pass:

```
--max-steps <match training>  +  PP_RANDOMIZE_OBSTACLES, PP_STAT_BUDGET,
                                  PP_SENSOR_FLIP_STEP, PP_SENSOR_FLIP_RAMP
                                  (v4) PP_V4_FITNESS_SHAPING, PP_V4_ESN_RESEED,
                                       PP_V4_HEADING_NOISE_STD if set in training
                                  as env vars (read once at module import)
```

Without `--max-steps`, `TRIAL_STEPS` defaults to 300. For a 600-step trained sweep this means the entire post-flip period is invisible and `mean_catch_step` is capped at 300. Without the env vars set, obstacles default to the fixed v2 layout and the flip never fires. The four bugs and their resolution are in `project_companion.md` §15.

**v4 reservoir-seed plumbing (the 2026-06-01 audit):** `analysis.py` now reconstructs the training `replicate_seed = 1000 + rep` and passes it to every `run_trial` / `Agent(...)` call. Without this, v4 ESN champions are evaluated against the v3 shared reservoir instead of their per-replicate reservoir — readout weights tuned to reservoir A applied to reservoir B → catch rate ≈ random-genome floor for every ESN. The smoke test (`v4_smoke_test.sh` Phase D) now guards against this regression via `tests/test_esn_reservoir.py`.

### v3 sensor-flip experiment (the substrate-separation attempt)

```bash
for r in {0..9}; do
  for c in hebbian esn mlp; do
    PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 \
    python3 evolution_gym.py --controller $c --observability partial --replicate $r \
        --generations 200 --max-steps 600 --snapshot-every 25 \
        --results-root ./results_v3_flip
  done
done
python3 analysis.py            --observability partial --results-root ./results_v3_flip
python3 analysis.py            --observability partial --results-root ./results_v3_flip --exclude-controller hebbian
python3 analysis_trajectory.py --observability partial --results-root ./results_v3_flip
```

To activate per-trial obstacle randomization (closes critique #6), add `PP_RANDOMIZE_OBSTACLES=1` and a fresh `--results-root` (e.g. `./results_v3_flip_randobs`).

### Held-out arena re-evaluation (no retraining)

```bash
PP_EVAL_ARENA_SEED=42 python3 analysis.py --observability partial \
    --results-root ./results_v3_flip
# analysis.py writes to analysis/partial/ regardless of arena seed — rename
# the output dir manually before re-running on a different arena.
mv results_v3_flip/analysis/partial results_v3_flip/analysis/partial_eval_arena42
python3 analysis.py --observability partial --results-root ./results_v3_flip   # restore in-sample
```

## The controller abstraction (the central design)

`simulation.py` is the hub. Every controller is a duck-typed class satisfying this contract (no base class):

- `__init__(genome, n_inputs, n_hidden, n_outputs)`
- `forward(x) -> (n_outputs,)` in [-1, 1]
- `reset_state()` — called between trials
- `genome_size(n_inputs, n_hidden, n_outputs)` — **staticmethod**

Controllers are looked up by name through `CONTROLLER_REGISTRY` in `simulation.py`, which maps `name -> (class, hidden_size)`. **To add a controller**: implement the contract, then register it with a hidden size chosen so total genome dimensionality lands near the others (network genes ≈152/153/217/162 for hebbian/mod_hebbian/esn/mlp at `N_INPUTS=7`) — equal-sized CMA-ES search problems are what make the architectural comparison fair. The hidden sizes are deliberately unequal for this reason; do not "normalize" them. (These sizes shift if `N_INPUTS` changes, since every controller's input layer scales with it.)

**v4 contract addition:** controllers now accept an optional `replicate_seed: int | None = None` kwarg. Only ESN uses it (per-replicate reservoir); Hebbian / ModulatedHebbian / MLP accept-and-ignore. When adding a new controller, keep the kwarg in the signature even if you don't need it — `Agent.__init__` always passes one.

### Genome layout (invariant across the whole codebase)

A full genome is a flat float32 vector: `[ 5 body genes | controller network genes ]`. `Agent.__init__` slices off the first `N_BODY_GENES` (5), sigmoid-squashes them into morphological traits (`TRAIT_RANGES`), applies a body-size speed/turn penalty (`apply_body_constraints`), and hands the rest to the controller. Anything that constructs or slices a genome relies on this prefix; `get_full_genome_size(name)` is the single source of truth for sizes.

The controller receives `N_INPUTS=7` sensors: `[dist, sin_bearing, cos_bearing, NS_wall, EW_wall, own_speed, stamina]`. Changing `N_INPUTS` (or the body-gene count) changes every genome size and **invalidates all saved `.npy` champions** — they will fail the length assertion in each controller's `__init__`. Re-run affected sweeps after any such change.

## Single physics path (v3)

v3 deleted the v2 Gymnasium wrapper, so there is now exactly **one** kinematics implementation: `Agent.step` / `Agent.get_sensors` / `run_trial` in `simulation.py`. Both training (`evolution_gym._eval_worker`) and analysis (`analysis.py`, `make_extras.py`) drive fitness through `run_trial`. Change arena physics, sensor encoding, catch logic, or stamina in `simulation.py` and you've changed it everywhere.

## Observability modes

`full` vs `partial` is threaded through everything (`Agent`, `run_trial`, the CLI, and the results-dir naming via the `_partial` suffix). In `partial`, `Agent.get_sensors` occludes the opponent (1) beyond `VISIBILITY_RADIUS * sensor_range` (distance cutoff) and (2) whenever an obstacle blocks the line of sight (`segment_blocked`); occluded readings saturate distance to 1.0 and zero the bearing. In `full` the opponent is always sensed ("X-ray"), so the *only* added difficulty in `partial` is the memory demand. The whole point is that only memory-bearing controllers can cope — so when touching sensor code, preserve the occlusion semantics.

Empirically this is the load-bearing contrast: with the balance mechanisms below, **full mode stays predator-saturated (~1.0 catch rate)** because perfect information lets the predator always corner the prey, while **partial mode is contestable (~0.7)** because the prey can break line-of-sight behind cover. (The latest full grid measures ~0.98 full / ~0.70 partial — partial is still predator-favored, above the ideal ~0.5; nudge `PRED_SPEED_FACTOR` toward 0.85 to recenter.) The architecture comparison only has variance to detect in partial mode.

## Balance mechanisms (why catch rate isn't pegged at 1.0)

Symmetric top speed in a walled arena makes a pursuer capture an evader essentially every time, which saturates catch rate and starves the prey of a fitness gradient (coevolutionary disengagement). Several `simulation.py` constants — all env-var-overridable so multiprocessing workers stay consistent during sweeps — counter this:

- `PRED_SPEED_FACTOR` (`PP_PRED_SPEED_FACTOR`, default 0.9): scales the predator's max speed below the prey's so escape is physically reachable. This is the dominant lever; the catch-radius cap alone does nothing.
- `STAMINA_DEPLETE` / `STAMINA_RECOVER` / `STAMINA_FLOOR` (`PP_STAMINA_*`): a finite energy reserve drained by sprinting and refilled at rest; throttles top speed to `STAMINA_FLOOR` of nominal when empty. Removes the "sprint at max speed forever" dynamic and forces pacing. Stamina is the 7th sensor.
- `OBSTACLES` + `CATCH_RADIUS_MAX` (`PP_CATCH_RADIUS_MAX`, default 1.5): obstacles provide cover (movement + partial-mode LOS blocking); the catch-radius cap stops the predator evolving a free oversized catch zone.

The balance is **bistable near the transition** — small changes in `PRED_SPEED_FACTOR` can flip which side dominates — so re-tune via short sweeps (vary the env vars) rather than assuming a fixed value transfers across env changes.

## Lesion mechanism (duck-typed, opt-in)

`analysis.py`'s lesion analysis toggles per-controller flags that default to off:
- `HebbianNetwork.lesion_freeze_plasticity` — freezes W1 (kills within-episode learning)
- `ModulatedHebbianNetwork.lesion_freeze_plasticity` / `lesion_freeze_modulation` (v4) — two flags so analysis can decompose "plasticity helps" from "modulation specifically helps"
- `EchoStateNetwork.lesion_scramble_state` — randomizes reservoir state each step (kills temporal memory)

`simulation._probe()` duck-types `plasticity_magnitude()` / `state_entropy()` for the memory-utilization diagnostic. A controller without these methods simply contributes 0 — no registration needed, but a new memory-bearing controller should expose an analogous probe + lesion flag to participate in this analysis.

## Co-evolution loop specifics (`evolution_gym.py`)

- **CMA-ES** (DEAP) with separate predator/prey strategies + a `HallOfFame` opponent archive. Each generation evaluates both populations against a pool sampled from current opponents + HoF.
- **Multiprocessing uses `spawn`.** DEAP `creator.create(...)` calls sit at module level behind `hasattr` guards specifically because every spawned worker reimports the module — don't move them into a function. `_eval_worker` must stay top-level (picklable) and calls `run_trial` directly.
- **Paired-seed protocol**: `seed = 1000 + replicate` unless `--seed` overrides. Replicate *k* uses the same seed across all controllers, which is what enables paired statistical tests in `analysis.py`. Don't break this coupling.
- Each run saves `{pred,prey}_champion.npy`, `fitness_log.npy`, `time_log.npy`, `config.txt`, plots, TensorBoard events, and creature cards. `analysis.py` reads the champion `.npy` files plus `config.txt` to reconstruct runs via `discover_runs`.

## Optional dependencies degrade gracefully

`creature_viz` (viz), `tqdm` (progress bar), `tensorboard`/`torch` (logging), and `pygame` (rendering) are all wrapped in try/except with no-op fallbacks. Code must keep running when they're absent — preserve the fallback stubs rather than hard-importing.

## Historical experimental status (v3 superseded by v4)

The pre-audit (n=20 partial v3, 2026-05-30) and post-audit (n=20 partial v3 after §15 fixes, 2026-05-31) experimental narratives that previously lived here have been removed — every quantitative claim in them is superseded by the v4 numbers below and by `project_companion.md` §16. If you need the historical reading (e.g. to understand v3's "Hebbian disengagement is a substrate-level finding" framing that v4 falsified), see `project_companion.md` §14 (v3 pre-audit), §15 (v3 post-audit), and the git history. The short version: v3 found a heavy-left-tail Hebbian disengagement regime and an MLP-wins-partial-mode catch-rate ordering; both vanished under v4 fitness shaping, so both were binary-fitness-cliff artifacts. The v3 robust findings (lesion, opp-id Δ≈0, controller > body, tiny tournament home advantages) all replicate cleanly across the v4 substrate set.

## Post-audit code fixes (2026-05-31) and pending design suggestions

After the §15 analysis-pipeline audit, a second audit of `simulation.py`, `evolution_gym.py`, and the BH correction surfaced more issues. Some were fixed in code; the larger design issues are listed as suggestions because they invalidate the existing dataset and need an explicit go-ahead.

### Fixed in code

- **`bh_correct` reversed multipliers** (`analysis.py`). The smallest p-value was getting multiplier 1 instead of `n` — the BH correction was effectively absent for the smallest p in any family, which is exactly the one most likely to be cited as "significant after correction." Now matches `scipy.stats.false_discovery_control`. **Every "BH-significant" claim before 2026-05-31 needs re-checking under correct BH** — most do still survive, but the n=20 fixed-eval behavioural PERMANOVA does not.
- **Spawn rejection silently failing** (`simulation.py:Agent._find_spawn`). Original code took the last failed attempt when 100 obstacle-avoidance draws exhausted. New version falls back to broader-arena sampling (200 more attempts), then raises `RuntimeError` rather than spawning an agent inside a rock. Matters mainly under `PP_RANDOMIZE_OBSTACLES=1` where unlucky obstacle layouts can cover the spawn box.
- **Broken hall-of-fame** (`evolution_gym.py:HallOfFame.update`). Prior implementation replaced `_items` with the current generation's elites, so it functioned as "top-12 of latest gen" rather than the historical archive that Rosin & Belew prescribe. Fixed to merge current generation into the existing archive and keep the top `maxsize` by historical fitness. **All sweeps before 2026-05-31 used the broken HoF.** A quick n=5 / 100-gen rerun (`results_hof_fix/`) under proper HoF shows: MLP catch went up (0.78 → 0.84), ESN went up (0.69 → 0.77), Hebbian basically unchanged (0.66 → 0.67); behavioural PERMANOVA VR tripled (0.141 → 0.412 — not statistically significant at n=5 but a much larger effect size). Worth a full n=20 / 200-gen rerun to confirm. ~80 min compute.
- **`catch_radius [0.5, 2.5]` docstring** mismatch (`simulation.py:27`). The actual cap is `CATCH_RADIUS_MAX` (default 1.5). Docstring now references the constant + env var.

### New opt-in env var (default off, no impact on existing dataset)

- **`PP_RANDOMIZE_SENSOR_FLIP=1`** samples a fresh sensor permutation per trial from `trial_seed`, rather than always using the fixed hand-picked `_SENSOR_FLIP_PERM = [6,4,3,0,1,2,5]`. Tests the more general "substrates differ under within-episode non-stationarity" claim instead of "...under this specific perturbation." The existing flip-experiment numbers are conditional on the fixed permutation.

### Design suggestions — not implemented, need explicit go-ahead

Each of these would change selection pressure, the controller contract, or the training task, which invalidates saved champions and the comparison with all existing `results_*/` directories. Implement only if you're committing to a full re-sweep.

1. **Smooth predator fitness.** Current `run_trial` returns `pred_fitness ∈ {0} ∪ [1.0, 1.5]` — a 1-unit cliff between "caught at final step" and "just barely failed." This eliminates selection gradient for near-misses and may materially explain Hebbian disengagement (no signal pulling lineages back toward "almost catching"). Proposed: blend in a continuous `1 - min_dist_seen / ARENA` term as partial credit. **Biggest expected behaviour change of any item here.** Probably reduces inter-replicate variance for all controllers, especially Hebbian. Re-sweep cost: ~80 min for n=20 / 200 gen.
2. **`N_EPISODES = 3` instead of 1.** Per-individual fitness currently averages over 4 trials (2 pop + 2 HoF × 1 episode); binomial SE ≈ 0.25 per individual at p=0.5. CMA-ES rank selection tolerates this; OpenAI-ES doesn't (probably *the* main reason critique #4 is unresolved). Bumping to 3 cuts SE roughly in half. ~3× wall-clock cost per training run.
3. **Per-replicate ESN reservoir.** Currently every ESN replicate searches readouts over an identical fixed recurrent matrix (`RESERVOIR_SEED = 0xE5C05EED`). The "ESN has lower inter-replicate variance" finding may be partially methodological. Fix requires threading a replicate seed through the controller contract and busting the per-shape cache, and invalidates all saved ESN champions. Materially improves the substrate-fairness claim that critique #2 left unaddressed.
4. **Randomized spawn corners.** Predator always spawns in [50,180]² (SW), prey in [220,350]² (NE). Evolved policies can encode "always chase NE." `PP_RANDOMIZE_SPAWN_CORNERS=1` would sample one of 4 rotations per trial. Easy to add, removes a subtle confound. Probably small effect.
5. **OpenAI-ES learning-rate tuning.** Salimans-default `lr=0.05` stalls at the random-genome floor on this task (companion §14.3). Needs either an explicit hyperparameter sweep or replacement with `lr=0.5–2.0` as a starting point. Until this is fixed, critique #4 ("is Hebbian variance a CMA-ES artifact?") stays unanswered.

If you go ahead on (1) and (2) together, you should expect the biggest qualitative shifts. (3) and (5) are the cleanest tests of substrate-fairness claims. (4) is a low-cost hardening that probably doesn't change conclusions but is worth doing for the next-version sweep.

## CMA-ES vs MAP-Elites (added 2026-05-30)

The main study uses CMA-ES (DEAP). For continuous body+brain co-optimization with non-differentiable fitness and joint coevolution, CMA-ES is a reasonable baseline — but it's the *least diversity-preserving* of the major EA families (no crossover, no speciation, no novelty). The Hebbian bimodality is partly a diversity-collapse artifact: CMA-ES converges to one solution per replicate, so what looks like an "outlier rate" might be a *regime* the optimizer is failing to explore.

`map_elites_gym.py` is a **complementary** driver that runs MAP-Elites alongside the existing CMA-ES sweep. Behavior descriptor is `(body_size, prey_exertion)` — features we already compute in `analysis.py`. Output is `results/map_elites/<controller>(_partial)?_seed<S>/archive.npz` plus a coverage heatmap. **Not a CMA-ES replacement** — both coexist; the comparison is the experiment. Driver reuses `simulation.run_trial`, the controller registry, the paired-seed protocol, and the multiprocessing pattern from `evolution_gym.py`.

## Stat budget — opt-in `PP_STAT_BUDGET` (added 2026-05-30)

The baseline arena has a **fatal-flaw-shaped problem**: `P(catch | min_dist ≤ 1× catch_radius) = 100%` empirically. Catches are deterministic once the predator engages — there's no chase-evasion middle ground. Cause: independent gene maxima. Every predator evolves max speed + max turn + max sensor + max catch_radius simultaneously because there's no trade-off cost.

`PP_STAT_BUDGET` (env var, default `0.0` = disabled) enforces a soft proportional constraint: the sum of normalised stat fractions across `{speed_mult, turn_mult, sensor_range, catch_radius}` ≤ T. `apply_body_constraints` calls `apply_stat_budget` at the end if `PP_STAT_BUDGET > 0`. Body size is excluded — it already has its own penalty. Default-off preserves backward compatibility (saved baseline champions are interpreted identically when the env var isn't set).

**Calibration:** T=2.0 over-handicaps the predator (catch rate collapses to 0.17–0.27). **T=2.5 is the sweet spot** — catch rate 0.40–0.62, real near-miss escape rate ~13% (vs 5% in baseline), predators evolve diverse Pareto specialisations. See `project_companion.md` §6.8 for the full follow-up experiment.

**Critical for tooling consumers:** `discover_runs` default arg `root: str = RESULTS_ROOT` captures `RESULTS_ROOT` at module-load time. Patching the module attribute later **does not** propagate. When passing `--results-root` overrides through CLI, `analysis.py.main()` and `make_extras.run_for()` explicitly pass `root=RESULTS_ROOT` to `discover_runs`. Same gotcha applies to any new tooling that wants to support multi-root analysis (e.g. analysing the budget sweep at `results_budget25_full/`).

**Stat-budget sweep layout** — `results_budget/` (T=2.0 smoke, n=3, 50 gen), `results_budget25/` (T=2.5 calibration, n=3, 100 gen), `results_budget25_full/` (T=2.5 full sweep, n=10, 200 gen partial). All isolated from the baseline `results/`. Behavioural PERMANOVA significant in both regimes (BH p=0.001 baseline → BH p=0.005 budget). Predator-morphology variance ratio jumped 0.04 (baseline, collapsing with N) → 0.14 (budget, trending toward significance) — the central thesis empirically demonstrated.


## v4 experimental status (n=20 partial, 2026-06-02; n=10 reads from 2026-06-01 retained below, superseded where they differ)

Numbers below are from `results_v4_headline/` after Bug A (replicate_seed plumbing) and Bug G (`_RUN_DIR_RE` excluding `mod_hebbian`) were fixed. These supersede every v3 number wherever they conflict. v4 is `results_v4_headline/` (4 controllers × 10 reps × 200 gen × 600 steps × N_EPISODES=3, CMA-ES, fitness shaping on, randomized obstacles + budget T=2.5 + flip @ 300/ramp 80).

**n=20 update (2026-06-02):** the headline sweep was extended to **20 reps/controller** (still `PP_PRED_SPEED_FACTOR=0.9` — the `results_v4_recal085/` 0.85 smoke showed 0.85 does *not* de-saturate). The full pipeline was re-run at n=20 (`analysis/partial`; n=10 backed up at `analysis/partial_n10`). The n=10 reads below hold, with two changes: **(1) ESN-vs-Hebbian path straightness is now BH-significant (0.004)** — the kinematic substrate signal is real; **(2) the behavioural PERMANOVA tightened from null to borderline** — 4-way standardized BH=0.033 (mod_hebbian-driven), but the 3-way ESN/Hebbian/MLP is raw p=0.047 / BH≈0.13 (ns), driven by time-to-catch. Lesion, opp-id, swap, tournament, and morphology-null all replicate. Full n=20 detail: `project_companion.md` §16.7.

### Headline shifts vs v3

- **Hebbian disengagement has vanished.** v3 partial: Hebbian min=0.15, mean=0.49, std=0.21 (heavy-left-tail disengagement regime). v4 partial: Hebbian min=0.55, mean=0.875, std=0.148. *Zero disengagement runs.* The v3 substrate-property framing was largely an artifact of the binary fitness cliff (Phase 1.1 + 1.1b). Plasticity is not destabilising in v4.

- **All four controllers are statistically indistinguishable on catch rate.** Means (10 reps): ESN 0.865, Hebbian 0.875, MLP 0.855, **mod_hebbian 0.920**. Every pairwise MWU BH p > 0.6. The v2/v3 "MLP wins partial mode" finding does not replicate. The substrate-similarity story is *stronger* in v4 than v3.

- **Catch rates have saturated.** v3 partial = ~0.69, v4 = ~0.87. The arena tipped predator-dominant under fitness shaping. The contestable middle is gone. This masks substrate signal; recalibration (`PP_PRED_SPEED_FACTOR=0.85`?) was the pre-n=20 plan — **done 2026-06-02: the 0.85 smoke did not de-saturate (see the n=20 note above), so the headline stayed at 0.9.**

### Strongest survivors (replicate cleanly from v3)

- **Lesion.** Hebbian intact 0.875 → lesion 0.020 (Δ=+0.855). ESN intact 0.865 → lesion 0.040 (Δ=+0.825). Both collapse to the random-genome floor. Memory is causally load-bearing where it exists.

- **Opp-id ≈ 0 for all four controllers** (Δ ∈ [-0.019, +0.024]). Occlusion-bridging, not opponent-modelling. Robust v2→v3→v4 across substrate set expansion.

- **Controller > body** in swap for all four (Δctrl ∈ [0.70, 0.82] vs Δbody ∈ [0.37, 0.57]). Embodied-cognition strong form remains falsified.

- **Tournament home advantages tiny.** All in [-0.003, +0.019]. Predator policies generalise across opponent types.

### Novel v4 finding — resolved 2026-06-01

The mod_hebbian "biggest open question" decomposed cleanly after wiring `lesion_modulation` into the summary + adding the `modulation_scale` probe (`probe_modulation_scale` in `analysis.py`):

| Manipulation | mod_hebbian catch | Δ |
|---|---|---|
| Intact                                            | 0.920 | — |
| Freeze plasticity (W1 frozen)                     | 0.860 | +0.060 |
| Pin R=1, plasticity still runs (lesion_modulation)| 0.200 | **+0.720** |

Combined with the modulation_scale probe (|scale| mean 0.745 across 10 reps, only 2/10 with |scale|<0.2 — gates are *not* silenced) this falsifies Reading B and refines Reading A:

> mod_hebbian evolved policies where the *initial weights* are sufficient (freeze plasticity → 0.86 ≈ MLP baseline), and where the modulation gate is *structurally* relied on to keep plasticity quiet most of the time. Pinning R=1 lets plasticity run unbounded and *destroys* the working initial weights — the gate's job is to suppress drift, not to drive it. Plain Hebbian (Δ=+0.855 on plasticity-freeze) is a different attractor: evolution there assumes plasticity is always on at full strength, so the initial weights *alone* don't work.

This is the strongest single v4 finding. Two clearly distinguishable adaptation strategies emerge from very similar substrates (vanilla Hebbian and one extra gating gene).

### Resolved at n=20 (2026-06-02)

(These were the "borderlines that need n=20" from the n=10 pass. Numbers here are the standardized n=20 canonical results.)

- **Path straightness — now significant.** ESN 0.453 vs Hebbian 0.252; Mann–Whitney **BH=0.004**. The v3 n=20 ESN-vs-Hebbian finding re-appears (it was BH ≥ 0.6 at v4 n=10). ESN-vs-MLP still ns (BH=0.10). The surviving substrate signal is kinematic — *how* the prey moves, not how well.
- **Behavioural PERMANOVA — null → borderline.** 4-way standardized: F=2.48, p=0.011, BH=0.033 (significant), but substantially mod_hebbian-driven. 3-way (ESN/Hebbian/MLP): F=2.31, raw p=0.047, **BH≈0.13 (ns)** — and the separation is **time-to-catch** (MLP 226 < ESN 257 < Hebbian 276 steps), not catch rate (near-identical). "Behaviour converges" survives BH for the core three, but as borderline-ns, not the clean n=10 null.
- **Predator morphology PERMANOVA**: standardized p=0.088 at n=20 (0.178 at n=10) — trending with power, still ns.
- **Catch rate**: ESN 0.845 / Hebbian 0.832 / MLP 0.872, all pairwise MWU BH > 0.69 (ns). mod_hebbian 0.925 raw-sig vs ESN/Hebbian (p≈0.045) but BH-ns (0.136).
- **Trajectory PERMANOVA** (still **un-standardized** — caveat below): predator gen-25 F=5.19 / gen-50 F=5.05 (p=0.001), null after gen 75; prey gen-25 F=9.15 (p=0.001) **plus a sustained gen 75–175 divergence** (p=0.004–0.019, new at n=20 — n=10 looked null after gen 50). **Caveat:** `analysis_trajectory.py:_permanova` is still NOT standardized (change 1.12 covered only `analysis.py`); standardize it before trusting the sustained-prey magnitudes. Per-checkpoint p not multiplicity-corrected.

### Known v4 follow-ups, in priority order

1. ~~Wire `lesion_modulation` into analysis.py main loop.~~ **Done 2026-06-01** — see novel finding above.
2. ~~Add a probe for evolved `modulation_scale` values.~~ **Done 2026-06-01** — gates not silenced, |scale| mean 0.745.
3. ~~**Recalibrate predator handicap.**~~ **Done 2026-06-02** — `results_v4_recal085/` (n=5 at 0.85) showed 0.85 does *not* de-saturate (mean catch ~0.85; MLP/mod_hebbian still ~0.90). Headline stayed at 0.9. A deeper handicap (0.80) would need its own smoke before committing.
4. ~~**Extend to n=20.**~~ **Done 2026-06-02** — see "Resolved at n=20" above / `project_companion.md` §16.7. Core three still BH-indistinguishable on catch rate; kinematics (ESN vs Hebbian) now BH-significant.
5. **Standardize `analysis_trajectory.py:_permanova`** so the gen-25 / sustained-prey trajectory PERMANOVA uses the same equal-weight features as the main pipeline (change 1.12 covered only `analysis.py`); also BH-correct across checkpoints.

### Bug H — `analysis_trajectory.py` regex (caught 2026-06-01)

Same shape as Bug G (`analysis.py`): the controller-name regex `[a-zA-Z0-9]+` greedy-matched, dropping `mod_hebbian` silently from `_discover_snapshot_runs`. First trajectory run reported `mod_hebbian: 0`. Fixed by building the alternation dynamically from `CONTROLLER_REGISTRY.keys()` sorted longest-first. Lesson: any new analysis script that parses run-dir names needs to import the registry, not assume a regex.
