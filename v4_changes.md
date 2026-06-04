# v4 changes

Audit log of every code-level change in this fork. Each entry: what, why, where,
and whether it's landed. The §15 v3 audit was hard because changes accumulated
undocumented — v4 keeps a running ledger from day one.

v4 is a clean restart relative to results: no v3 champions are expected to load
into a v4 sweep, and v4 numbers should not be compared to v3 without an explicit
reproduction config. To exactly reproduce v3 behaviour, set every `PP_V4_*` env
var to `0` (each documented below).

Date convention: `YYYY-MM-DD`. Most recent at the top within each phase.

---

## Phase 0 — fork hygiene

| ID  | Status      | Date       | What |
|-----|-------------|------------|------|
| 0.1 | landed      | 2026-05-31 | Fork `v3` → `v4` (code only, no `results_*`). v3 dir stays immutable. |
| 0.2 | landed      | 2026-05-31 | Add `v4_changes.md` (this file). |
| 0.3 | landed      | 2026-05-31 | Add `v4_smoke_test.sh` — runs all controllers × 5 gens × 10 pop, asserts non-zero fitness. Catches OES-style "never escapes random floor" failures in seconds. |

## Phase 1 — foundational fixes

Each fix is opt-OUT via a `PP_V4_*` env var (default ON in v4). Setting all
PP_V4_* to 0 recovers exact v3 behaviour for the corresponding mechanism.

| ID  | Status      | Date       | What |
|-----|-------------|------------|------|
| 1.1 | landed      | 2026-05-31 | Smooth predator fitness — add a continuous near-miss term `α · (1 − min_dist_seen / DIAGONAL)` to `pred_fitness` so near-misses score above wandering. Opt-out: `PP_V4_FITNESS_SHAPING=0`. **Expected effect**: largest single behaviour change. Hebbian disengagement variance likely drops by ≥30%. If it doesn't, that's the first real substrate finding. |
| 1.1b | landed     | 2026-06-01 | **Symmetric prey-side shaping.** 1.1 fixed the predator cliff but missed that prey fitness was *also* binary on the escape side: every escape scored exactly 1.0 regardless of separation, so CMA-ES had no signal to differentiate "barely escaped" from "stayed comfortably far." A running n=10 sweep made the bug visible: predator climbed to ~1.4 while prey saturated at 1.0 from gen 0. Fix: when uncaught, `prey_fitness = 1.0 + α · (min_dist_seen / DIAGONAL)` ∈ [1.0, 1.3]. Strict ordering preserved: any escape > any catch. Same env var (`PP_V4_FITNESS_SHAPING`). |
| 1.2 | landed      | 2026-05-31 | Per-replicate ESN reservoir — controller `__init__` accepts an optional `replicate_seed` kwarg; ESN derives its reservoir seed from it and busts the per-shape cache by seed. Plumbed through `Agent.__init__` → `run_trial` → `_eval_worker`. Opt-out: `PP_V4_ESN_RESEED=0`. **Effect**: kills the "ESN variance is artificially low because every replicate searches the same dynamical core" confound. |
| 1.3 | landed      | 2026-05-31 | `N_EPISODES = 3` (was 1). Halves per-individual SE; cuts the noisy-Hebbian-ranking artifact at the cost of ~3× wall-clock per training run. Opt-out: `PP_V4_N_EPISODES=1`. |
| 1.4 | **cut**     | 2026-05-31 | ~~OpenAI-ES tuning~~. Scope-cut: the substantive question ("is Hebbian variance a CMA-ES artifact?") is largely answered by 1.1 (fitness shaping kills the binary-rank-collapse trigger) + 1.2 (ESN's lower variance is no longer methodologically baked in). MAP-Elites is a sharper second-optimizer test anyway — promoted to Phase 2.2. v3's `openai_es.py` stays in the tree but unused. |
| 1.5 | landed      | 2026-05-31 | HoF regression test — pytest-style assertion that `HallOfFame._items` grows across generations and old strong opponents survive replacement. Locks in §15's HoF fix against future regression. |
| 1.6 | landed      | 2026-05-31 | `PP_V4_HEADING_NOISE_STD` — controller-agnostic body-memory perturbation. When > 0, Gaussian noise (rad) is added to the agent's heading each step. Disambiguates "controller-as-memory" from "body-as-memory" via paired manipulation rather than a new controller class: MLP relying on smooth heading integration should degrade more than Hebbian/ESN whose memory lives in the controller. Default `0.0` (off). |
| 1.7 | landed      | 2026-05-31 | `ModulatedHebbianNetwork` (controller name `mod_hebbian`) — single extra evolved gene `modulation_scale` gates the plasticity update by a tanh of `(last_dist − current_dist)`. Evolution chooses the sign; the rule reduces to plain Hebb when the gate ≈ 1 and self-silences when the gate ≈ 0. Registered with hidden size 10 (matches `hebbian` for paired comparison). Exposes `lesion_freeze_modulation` so the analysis can isolate "rule helps" from "modulation helps". File: `modulated_hebbian.py`. |
| 1.8 | landed      | 2026-05-31 | Drop `mean_catch_step` from PERMANOVA feature matrix; use `mean_catch_step_caught` instead. The conflated version partially aliases catch rate, inflating the omnibus statistic. §15.5 #2. |
| 1.9 | landed      | 2026-06-01 | **(audit fix) `replicate_seed` plumbed through analysis pipeline.** v4 1.2 introduced per-replicate ESN reservoirs but analysis.py was never updated to pass the seed — so every v4 ESN champion would have been evaluated against the v3 shared reservoir, scoring at the random floor. Added `replicate_seed_for(rep) = 1000 + rep` helper; threaded `replicate_seed` through `behavioural_features`, `lesion_eval`, `random_floor`, `swap_analysis`, `opponent_identity_test`, `_kinematic_trial`, and updated `make_extras.py` to match. `cross_tournament` and the opp-id swap-in network construction extended via new `pred_replicate_seed` / `prey_replicate_seed` kwargs on `run_trial`. Regression-guarded by `tests/test_esn_reservoir.py` (new) which runs as Phase D of the smoke test. |
| 1.10 | landed     | 2026-06-01 | **(audit fix) `lesion_eval` handles `mod_hebbian`.** v3 lesion_eval only checked for `'hebbian'` and `'esn'`; mod_hebbian fell through silently with no lesion flag set, making intact == lesion → Δ = 0. Added: (a) `'lesion'` mode for mod_hebbian = freeze plasticity (analogous to plain Hebbian), and (b) new `'lesion_modulation'` mode that pins R=1 without disabling the underlying rule, isolating "modulation specifically helps" from "plasticity helps." Output gains `mod_lesioned_catch` / `mod_delta` columns when controller is mod_hebbian. |
| 1.11 | landed     | 2026-06-01 | **(post-results bug) `_RUN_DIR_RE` regex excluded `mod_hebbian`.** Literal `[a-zA-Z0-9]+` for the controller name didn't match the underscore in `mod_hebbian`, so all `mod_hebbian_partial_rep*` directories were silently dropped by `discover_runs`. Caught only after looking at the first analysis output. Fix: build the ctrl alternation dynamically from `CONTROLLER_REGISTRY` keys. Any future controller name is now automatic. |
| 1.12 | landed     | 2026-06-01 | **(audit fix) PERMANOVA feature standardization.** `analysis.py:permanova()` now z-scores each feature column by default (`standardize=True`). Raw-Euclidean PERMANOVA on the behaviour matrix was ~86% driven by `mean_catch_step_caught`, ~14% by `mean_separation`, and **0.00%** by `catch_rate` — the [0,1] feature is numerically swamped by the [~150,600] one, so the 3-feature omnibus was *identical* to dropping catch_rate entirely. The previously-reported "borderline" behaviour result was therefore a scale artifact: raw F=2.74 / p=0.040 / VR=0.229 → z-scored **F=1.34 / p=0.229 / VR=0.112** (clean null). Morphology shifts mildly and stays null (predator VR 0.136→0.117, p 0.133→0.178, under matching `PP_STAT_BUDGET=2.5`). The §1.8 switch to `mean_catch_step_caught` fixed catch-rate *redundancy* but, without standardization, left catch-rate *invisible* — same axis, opposite end. Set `standardize=False` to reproduce pre-2026-06-01 numbers. **NOT yet applied to `analysis_trajectory.py:_permanova`** (separate impl, drives the gen-25 positive finding) — same scaling pattern on the 5 morphology traits, flagged for a decision before changing that result. |

## Phase 2 — new experiments (depend on Phase 1)

| ID  | Status      | What |
|-----|-------------|------|
| 2.1 | **landed** 2026-06-02 | Headline v4 sweep — **4** controllers (Hebbian, ModulatedHebbian, ESN, MLP; MarkovMLP cut, replaced by `PP_V4_HEADING_NOISE_STD`) × **n=20** × 200 gens × 600 steps × N_EPISODES=3, CMA-ES + working HoF + fitness shaping + randomized obstacles + stat budget T=2.5 + flip @ 300/ramp 80, `PP_PRED_SPEED_FACTOR=0.9` (the 0.85 recal smoke did not de-saturate). Results in `results_v4_headline/` (n=10 analysis preserved at `analysis/partial_n10`). **Headline at n=20:** three core substrates BH-indistinguishable on catch rate; **ESN-vs-Hebbian path straightness BH=0.004 (significant)**; behaviour PERMANOVA 4-way BH=0.033 (mod_hebbian-driven) / 3-way borderline-ns (raw 0.047); lesion + opp-id + swap + tournament + morphology-null all replicate. Full detail: `project_companion.md` §16.7. **Open:** `analysis_trajectory.py:_permanova` still un-standardized + not BH-corrected across checkpoints. |
| 2.2 | planned     | **MAP-Elites second-optimizer comparison** (promoted from Phase 5.1). Run `map_elites_gym.py` at full scale across all v4 controllers. Tests "is Hebbian variance driven by CMA-ES diversity collapse?" via a diversity-preserving optimizer — a sharper test than swapping CMA-ES for another rank-shaped ES. |
| 2.3 | planned     | Multi-arena generalization — eval-only sweep on a grid of {3, 5, 7 obstacles} × {fixed, randomized} × {ARENA=300, 400, 500}. Tells you whether the null is arena-conditional. |
| 2.4 | planned     | Predicting predator — hand-coded predator that extrapolates last-seen prey velocity. Re-evolve prey against it. Tests "unpredictability only pays against predictors." |
| 2.5 | planned     | Capacity-matched ESN — sweep `--esn-reservoir-size {16, 32, 64, 100}` to identify where ESN performance saturates. Tests whether v3 ESN advantage was qualitative or capacity-based. |

## Phase 3 — analysis hardening

| ID  | Status      | What |
|-----|-------------|------|
| 3.1 | planned     | `v4_analysis_plan.md` — pre-registered tests/features/corrections/thresholds. `analysis.py` reads it; unregistered tests require `--exploratory`. Prevents the v3 "every analysis variant flips significance" problem. |
| 3.2 | planned     | Effect sizes everywhere — Cliff's δ and Cohen's d on every pairwise test. Report `(effect, CI, p, p_BH)` tuples. |
| 3.3 | planned     | Bootstrap CIs on PERMANOVA variance ratio. The v3 "VR shrinks with N" pattern should have been caught by CIs at n=5. |
| 3.4 | planned     | Power analysis — given current variances, what n is required for 80% power at δ=0.2? If the answer is n≫30 the project pivots. |

## Phase 4 — narrative / reporting

| ID  | Status      | What |
|-----|-------------|------|
| 4.1 | planned     | Retire morphology as a primary claim. After 5 sweeps with shrinking VR (0.27 → 0.20 → 0.04 → 0.015), embodied-cognition predictions are falsified for this task. Open the writeup with this, not bury it. |
| 4.2 | planned     | Separate "memory is causally used" (lesion) from "memory is needed" (MLP comparison). The latter is confounded until Phase 1.6 lands. |

## Phase 5 — stretch

| ID  | Status      | What |
|-----|-------------|------|
| 5.1 | **moved**   | Promoted to Phase 2.2 (see above). |
| 5.2 | planned     | Randomized spawn corners (`PP_V4_RANDOMIZE_SPAWN_CORNERS=1`). |
| 5.3 | planned     | PPO sanity check (new env file, not the deleted v2 one). |
| 5.4 | planned     | Multi-trial lifetime learning for Hebbian (asymmetric experiment, not substrate comparison). |

---

## Compatibility matrix (env var → effect)

| Env var                       | Default | v3 equivalent      |
|-------------------------------|---------|--------------------|
| `PP_V4_FITNESS_SHAPING`       | `1`     | set `0` for v3    |
| `PP_V4_ESN_RESEED`            | `1`     | set `0` for v3    |
| `PP_V4_MARKOV_RESET_STEPS`    | `0`     | (off, off in v3)  |
| `PP_GENOME_PADDING`           | `1`     | (inherited from v3) |
| `PP_RANDOMIZE_OBSTACLES`      | `0`     | (inherited from v3) |
| `PP_STAT_BUDGET`              | `0.0`   | (inherited from v3) |
| `PP_SENSOR_FLIP_STEP`         | `0`     | (inherited from v3) |
| `PP_SENSOR_FLIP_RAMP`         | `0`     | (inherited from v3) |

To exactly reproduce v3 results in v4: `PP_V4_FITNESS_SHAPING=0 PP_V4_ESN_RESEED=0`.
