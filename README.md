# Morphological Co-Evolution in Predator–Prey Agents

CS765 *Modelling Minds*. Comparative study of neural controllers under
competitive predator-prey co-evolution with parameterised evolved morphology:

- **Hebbian** plastic network — per-neuron learning rules
- **Modulated Hebbian** (`mod_hebbian`, v4) — Hebbian gated by a distance-change signal
- **Echo State Network (ESN)** — fixed sparse reservoir + evolved readout (v4: per-replicate reservoir)
- **Feedforward MLP** — fixed-weight baseline (no plasticity, no recurrence)

The project asks: do different memory substrates select for different
morphological niches and behavioural repertoires? The MLP baseline plus a
partial-observability mode let us decompose the answer into "does memory
matter?" and "does the *kind* of memory matter?".

## Demo — the system in action

Representative evolved chases under **partial observability**: the predator (red)
pursues the prey (green), which can break line-of-sight behind obstacles and force
the predator to rely on memory to re-acquire it. One champion chase per controller:

| Hebbian | ESN | MLP (control) | Modulated-Hebbian |
|:---:|:---:|:---:|:---:|
| <img src="media/chase_hebbian.gif" width="200"/> | <img src="media/chase_esn.gif" width="200"/> | <img src="media/chase_mlp.gif" width="200"/> | <img src="media/chase_mod_hebbian.gif" width="200"/> |

*Short single-trial loops rendered by `make_chase_gif.py` / `make_highlights.py`. The
full highlight sets (escapes, captures, "drama" reels) and all `results_*/` data are
regenerated from the sweep commands below — they are not committed, to keep the repo small.*

This is **v4** — a fork of v3 that addresses methodological confounds the
v3 audit surfaced. The complete change list is in `v4_changes.md`. Headline
differences from v3:

- **Smooth predator fitness** — continuous near-miss term replaces the
  binary catch/no-catch cliff. Restores selection gradient for "almost
  caught" trials. (`PP_V4_FITNESS_SHAPING=1` default, set `0` to revert.)
- **Per-replicate ESN reservoir** — every ESN replicate now searches a
  different recurrent matrix instead of the v3 shared one. Removes the
  "ESN inter-replicate variance is artificially low" confound.
  (`PP_V4_ESN_RESEED=1` default.)
- **`N_EPISODES = 3`** (was 1) — halves per-individual SE.
- **Working HoF** — v3 §15 fix locked in by `tests/test_hof.py`.
- **PERMANOVA matrix uses `mean_catch_step_caught`** instead of the
  failure-aliasing `mean_catch_step`.
- **New controller `mod_hebbian`** — reward-modulated Hebbian: a single
  evolved gene gates plasticity by the change in distance sensor. Tests
  whether plasticity becomes useful when given any reward-like signal
  (the v3 sensor-flip experiment used vanilla unmodulated Hebb).
- **Body-noise perturbation (`PP_V4_HEADING_NOISE_STD`)** — opt-in
  Gaussian heading noise. Disambiguates "controller-as-memory" from
  "body-as-memory" via paired manipulation rather than a separate
  MarkovMLP class. Default off.

To exactly reproduce v3 behaviour, set `PP_V4_FITNESS_SHAPING=0
PP_V4_ESN_RESEED=0 PP_V4_N_EPISODES=1`. See `v4_changes.md` for the
full compatibility matrix.

---

## Quick start (v4)

### Step 0 — verify install (≈ 2 min)

```bash
bash v4_smoke_test.sh
```

Runs HoF regression tests + 5-gen training on every controller + a v3-compat
check. **Always run this after pulling code changes** — it catches the
"never escapes random floor" failure mode in seconds rather than after a
multi-hour sweep.

### Step 1 — one quick training run (≈ 1 min)

Sanity-check that everything trains end-to-end before committing to a sweep:

```bash
python3 evolution_gym.py --controller mod_hebbian \
    --generations 5 --pop 10 --workers 2 \
    --observability partial --replicate 0
```

Best predator fitness should be > 0.05 (above the random-genome floor) after
5 generations. The fitness-shaping term gives the optimizer a non-zero
gradient even before evolution converges.

### Step 2 — the v4 headline sweep (≈ 10–12 h overnight)

The main v4 experiment: 4 controllers × 20 replicates × 200 generations ×
600 steps × N_EPISODES=3, under the full stress test (randomized obstacles,
stat-budget T=2.5, sensor-flip at step 300 with an 80-step ramp).

```bash
mkdir -p ./results_v4_headline
for r in {0..19}; do
  for c in hebbian mod_hebbian esn mlp; do
    PP_RANDOMIZE_OBSTACLES=1 \
    PP_STAT_BUDGET=2.5 \
    PP_SENSOR_FLIP_STEP=300 \
    PP_SENSOR_FLIP_RAMP=80 \
    python3 evolution_gym.py --controller $c \
        --observability partial --replicate $r \
        --generations 200 --max-steps 600 --snapshot-every 25 \
        --results-root ./results_v4_headline
  done
done
```

Wall-clock estimate (M4 Pro): ~10 minutes per controller-replicate at v4
defaults (the 3× N_EPISODES bump roughly triples v3's 3 min). Full grid is
80 runs × ~10 min ≈ 13 hours.

To cut compute for an initial pass: drop replicates to `{0..9}` (n=10,
~6.5 h) or controllers to `hebbian mod_hebbian esn mlp → hebbian mlp`
(2-controller smoke at n=20, ~6.5 h).

### Step 3 — analysis (≈ 5 min)

```bash
# Pass the SAME env vars used during training, or analysis evaluates on
# the wrong arena / wrong trial length. This is the v3 §15 gotcha (now
# joined by the v4 PP_V4_* family — particularly PP_V4_ESN_RESEED, which
# determines whether ESN champions get their per-replicate reservoir).
# Do NOT skip these vars; an ESN evaluated against the wrong reservoir
# scores at the random-genome floor and looks like a broken controller.
PP_RANDOMIZE_OBSTACLES=1 \
PP_STAT_BUDGET=2.5 \
PP_SENSOR_FLIP_STEP=300 \
PP_SENSOR_FLIP_RAMP=80 \
python3 analysis.py --observability partial \
    --results-root ./results_v4_headline --max-steps 600

# Also produce ESN-vs-MLP-only PERMANOVA (drops Hebbian/mod_hebbian)
PP_RANDOMIZE_OBSTACLES=1 PP_STAT_BUDGET=2.5 \
PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 \
python3 analysis.py --observability partial \
    --results-root ./results_v4_headline --max-steps 600 \
    --exclude-controller hebbian --exclude-controller mod_hebbian

# Trajectory PERMANOVA (uses saved population snapshots)
python3 analysis_trajectory.py --observability partial \
    --results-root ./results_v4_headline
```

Outputs land in `./results_v4_headline/analysis/partial/`.

### Step 3b — late-window champions (the corrected report headline)

`analysis.py` evaluates each run's *saved* champion (best-fitness-ever). In
co-evolution that biases the **prey** toward its near-random gen-0 genome (prey
score highest when predators are still random — 79/80 saved prey champions come
from generation ≤ 9). Re-select the **best of the final generation** instead,
then re-run the identical analysis:

```bash
# Reconstruct late-window champions from the headline population snapshots
python3 extract_late_window.py \
    --results-root ./results_v4_headline --out-root ./results_v4_latewin

# Same env vars + --max-steps as training, or ESN is scored on the wrong reservoir
PP_RANDOMIZE_OBSTACLES=1 PP_STAT_BUDGET=2.5 \
PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 \
python3 analysis.py --observability partial \
    --results-root ./results_v4_latewin --max-steps 600

# Robustness: morphology PERMANOVA across several late-window generations
PP_STAT_BUDGET=2.5 python3 late_window_robustness.py \
    --results-root ./results_v4_headline
```

Capture falls to ~0.18 (the genuine, prey-favoured arms race), **prey morphology
now separates by substrate** (BH-adj p≈0.02, robust across late windows; masked
under saved champions at p=0.77), and the saved-champion "straighter-ESN"
kinematic result dissolves. See final report §4.4.

### Step 4 (optional) — body-noise follow-up (≈ 13 h)

Tests whether the MLP's apparent partial-mode performance is propped up by
body-as-integrator memory. Same sweep, with heading-noise perturbation.

```bash
mkdir -p ./results_v4_bodynoise
for r in {0..19}; do
  for c in hebbian mod_hebbian esn mlp; do
    PP_RANDOMIZE_OBSTACLES=1 \
    PP_STAT_BUDGET=2.5 \
    PP_SENSOR_FLIP_STEP=300 \
    PP_SENSOR_FLIP_RAMP=80 \
    PP_V4_HEADING_NOISE_STD=0.05 \
    python3 evolution_gym.py --controller $c \
        --observability partial --replicate $r \
        --generations 200 --max-steps 600 --snapshot-every 25 \
        --results-root ./results_v4_bodynoise
  done
done
```

Then re-run Step 3's analysis against `./results_v4_bodynoise`. Compare
catch-rate degradation by controller — MLP should lose the most if it was
relying on body-as-memory.

### Step 5 (optional) — MAP-Elites second-optimizer comparison

`map_elites_gym.py` is the diversity-preserving alternative to CMA-ES. Use
it as the v4 second-optimizer (replacing the cut OpenAI-ES experiment).

```bash
for c in hebbian mod_hebbian esn mlp; do
  for s in 0 1 2 3 4; do
    PP_RANDOMIZE_OBSTACLES=1 PP_STAT_BUDGET=2.5 \
    PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 \
    python3 map_elites_gym.py --controller $c --observability partial \
        --seed $s --results-root ./results_v4_map_elites
  done
done
python3 analyze_map_elites.py --results-root ./results_v4_map_elites
```

### Reproduce v3 (verify the fork didn't break anything)

```bash
PP_V4_FITNESS_SHAPING=0 \
PP_V4_ESN_RESEED=0 \
PP_V4_N_EPISODES=1 \
python3 evolution_gym.py --controller hebbian --observability partial \
    --replicate 0 --generations 200
```

---

## v4 results — what we have (n=20, `results_v4_headline/`)

Recorded 2026-06-02 (n=20; the n=10 reads of 2026-06-01 are superseded here). All PERMANOVAs
use standardized features (change 1.12). Full statistical narrative: `project_companion.md` §16.7.
Still `PP_PRED_SPEED_FACTOR=0.9` — the 0.85 smoke (`results_v4_recal085/`) did not de-saturate.

| Finding (n=20) | Status |
|---|---|
| Catch rate, three core substrates | **Indistinguishable.** ESN 0.85 · Hebbian 0.83 · MLP 0.87 — all pairwise MWU BH > 0.69. (mod_hebbian 0.93 raw-sig vs ESN/Hebbian, p≈0.045, but BH-ns.) v3 "MLP wins partial mode" does not replicate. |
| Hebbian disengagement (v3: mean 0.49, min 0.15) | **Gone** (replicates n=10): no disengagement runs. The v3 regime was a binary-fitness-cliff artifact. |
| Catch-rate saturation | ~0.85 — still predator-dominant; the 0.85 handicap smoke did not de-saturate (a deeper 0.80 would need its own smoke). |
| Lesion (memory causally used) | **Replicates strongly.** Hebbian 0.83→0.09 (Δ+0.74), ESN 0.85→0.03 (Δ+0.82). Memoryless MLP ties the intact substrates (0.87) ⇒ memory *used* but not *required*. |
| **Path straightness (kinematics)** | **Now significant (new at n=20).** ESN 0.45 vs Hebbian 0.25, Mann–Whitney **BH=0.004**; ESN-vs-MLP ns. The surviving substrate signal is in *how* the prey moves. |
| Behavioural PERMANOVA | **Null → borderline.** 4-way standardized BH=0.033 (mod_hebbian-driven); **3-way ESN/Hebbian/MLP raw p=0.047, BH≈0.13 (ns)**, driven by time-to-catch. |
| Predator morphology PERMANOVA | p=0.088 standardized (was 0.178 at n=10) — trending, still not significant. |
| Opp-id / swap / tournament | **All replicate.** opp-id Δ ∈ [−0.014, +0.014]; controller > body for all four; tournament home advantage |Δ| ≤ 0.026. |
| **mod_hebbian — one gene, two strategies** | **Confirmed.** Freeze plasticity 0.93→0.89 (Δ+0.04); pin modulation R=1 → 0.14. Plain Hebbian Δ+0.74. Two attractors from a single gating gene. |

### Bugs caught while reviewing these results

- **Bug G** (regex): `_RUN_DIR_RE` used `[a-zA-Z0-9]+` for the controller name, silently dropping `mod_hebbian` from `discover_runs`. The first analysis output showed only 30 runs / 3 controllers despite 40 directories existing. Fixed: regex now built dynamically from `CONTROLLER_REGISTRY` keys.

The sweep itself was clean — training already wrote the mod_hebbian champions; just the analysis filter was wrong.

---

## v3 quick start (legacy)

The v3 section is preserved for reference. **Do not run these for v4
experiments** — they'll save into the same `./results/` root and the
analysis pipeline can't distinguish v3 from v4 champions by directory
name alone.

This is **v3** — a fork of v2 that adds eight critique-driven mechanisms
(genome padding, OpenAI-ES alternative optimizer, population snapshots,
randomized & held-out arenas, within-episode non-stationarity via sensor flip,
PERMANOVA-without-Hebbian, principled stat-budget calibration, deleted
Gymnasium env). See `project_companion.md` §13 for the critique inventory and
§14 for the n=10 v3 experimental results.

---

## Quick start (v3)

### Reproduce v2 (default behaviour)

```bash
# 1. Three controllers × 2 observability × 10 paired replicates
for obs in full partial; do
  for c in hebbian esn mlp; do
    for r in {0..9}; do
      python3 evolution_gym.py --controller $c --observability $obs --replicate $r \
          --generations 200
    done
  done
done

# 2. Analysis per observability mode
python3 analysis.py --observability full
python3 analysis.py --observability partial

# 3. Render chase GIFs
python3 make_chase_gif.py
```

Each evolution run takes ~3 min per controller-replicate on an M4 Pro with v3's
default 300-step trials (much faster than v2's quoted 15–25 min — the early-
catch trials are short). The full grid above is ~3 hours wall-clock. Halve the
generations or replicates for a quick pass.

### Run the v3 sensor-flip experiment (within-episode non-stationarity)

```bash
# n=10 × 3 controllers, 600-step trials, sensor flip at step 300, 80-step ramp
for r in {0..9}; do
  for c in hebbian esn mlp; do
    PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 \
    python3 evolution_gym.py --controller $c --observability partial --replicate $r \
        --generations 200 --max-steps 600 --snapshot-every 25 \
        --results-root ./results_v3_flip
  done
done

# Analyses (the new --exclude-controller and analysis_trajectory.py are v3)
python3 analysis.py            --observability partial --results-root ./results_v3_flip
python3 analysis.py            --observability partial --results-root ./results_v3_flip --exclude-controller hebbian
python3 analysis_trajectory.py --observability partial --results-root ./results_v3_flip
```

~40 min total compute for the n=10 sweep on an M4 Pro.

### Held-out arena evaluation (critique #6 — overfitting check)

```bash
# Re-evaluate existing champions on a different obstacle layout
PP_EVAL_ARENA_SEED=42 python3 analysis.py \
    --observability partial --results-root ./results_v3_flip

# Save before re-analysing on the in-sample arena
mv results_v3_flip/analysis/partial results_v3_flip/analysis/partial_eval_arena42
python3 analysis.py --observability partial --results-root ./results_v3_flip
```

Compare the two `summary.txt` files. Catch-rate drops ≳ 0.1 indicate champions
overfit to the training layout.

### Re-train with per-episode arena randomization (critique #6 — principled fix)

```bash
for r in {0..9}; do
  for c in hebbian esn mlp; do
    PP_RANDOMIZE_OBSTACLES=1 PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 \
    python3 evolution_gym.py --controller $c --observability partial --replicate $r \
        --generations 200 --max-steps 600 --snapshot-every 25 \
        --results-root ./results_v3_flip_randobs
  done
done
```

### Disambiguation — OpenAI-ES (critique #4)

⚠ The default `OpenAI-ES` parameters (`lr=0.05`, `sigma_decay=0.999`) are
Salimans-tuned for MuJoCo and were observed to stall at the random-genome
floor on this task (predator population never escaped fitness ≈ 0.01 after
200 generations). Before drawing substrate conclusions, **run the MLP sanity
check** first to confirm the optimizer can solve the easier no-flip task:

```bash
python3 evolution_gym.py --controller mlp --optimizer openai-es \
    --observability partial --replicate 0 --generations 200 --max-steps 600 \
    --results-root ./results_v3_oes_sanity
```

If predator fitness reaches ≳ 0.4, run the full disambiguation under a
separate root (`./results_v3_flip_oes` is fine — the directory naming
suffix `_openai-es_` prevents collisions with CMA-ES runs even at the
same root, but a separate root keeps analysis cleaner).

### Stat-budget calibration (critique #7)

```bash
python3 calibrate_stat_budget.py --t-values 2.0,2.2,2.4,2.5,2.6,2.8,3.0 \
    --n-trials 200 --controller mlp --observability partial
# Then rerun any sweep with PP_STAT_BUDGET=<recommended T>
```

---

## Features

### Controllers (pluggable, share a common interface)

| Controller | Hidden size | Network genes (used) | Padded (v3/v4) | Full genome | Plasticity | Memory |
|---|---|---|---|---|---|---|
| `hebbian`     | 10  | 152 | 217 | 222 | per-neuron (A,B,C,D,η) | within-episode weight changes |
| `mod_hebbian` (v4) | 10  | 153 | 217 | 222 | as Hebbian + 1 modulation gene gating Δw | weight changes gated by Δdistance |
| `esn`         | 100 | 217 | 217 | 222 | none | reservoir state (leak 0.3); per-replicate seed (v4) |
| `mlp`         | 16  | 162 | 217 | 222 | none | none — pure feedforward |

Padding (v3) ensures all three controllers face the same CMA-ES search
dimensionality. The trailing padding genes are optimised by CMA-ES but the
controller's forward pass ignores them. Set `PP_GENOME_PADDING=0` for v2
behaviour (e.g. when re-evaluating saved v2 champions).

Hidden sizes were chosen so genome dimensionality is comparable across
architectures (142 / 215 / 146) — CMA-ES is solving similarly-sized search
problems. The 5 morphology genes (speed, turn, sensor range, body size,
catch radius) prepend every controller's genome.

### Observability modes

- `full` (default) — opponent always visible
- `partial` — opponent occluded when distance > `0.30 × ARENA` (scaled by the
  agent's own `sensor_range` gene). Sensor saturates to "far"
  (dist=1.0, bearing=0). Controllers must rely on memory to track a
  last-seen opponent.

### Evolutionary algorithm

- CMA-ES (DEAP) with σ₀=0.5
- Coevolution: separate predator and prey populations, hall-of-fame opponent
  archive (Rosin & Belew 1997)
- **Paired seeds across architectures**: replicate *k* uses seed `1000 + k`
  for every controller — enables paired statistical tests downstream
- Multiprocessing via `spawn` (~10 cores by default; auto-detected)
- TensorBoard logging per run

### Analysis pipeline

Post-hoc, runs on saved champion genomes. Produces:

| Statistic | What it answers |
|---|---|
| **PERMANOVA** on 5-dim trait vectors | Do architectures occupy different morphological niches? Pseudo-F + permutation p-value. |
| **Variance ratio** trace(B)/trace(W) | Effect size for the above — magnitude of between-vs-within group separation. |
| **PERMANOVA** on 3-dim behavioural vectors | Do they exhibit different behavioural repertoires? (catch rate, time-to-catch, mean separation) |
| **Benjamini–Hochberg FDR correction** | Adjusts p-values across all 4 PERMANOVA tests. |
| **Bootstrap 95% CI** | Per-controller bootstrap CI on behavioural feature means (over replicates). |
| **Random-genome floor** | Untrained predator vs each prey champion — absolute baseline. |
| **Lesion analysis** | Hebbian: freeze plasticity. ESN: scramble reservoir state. Δ catch rate ⇒ is evolution exploiting the memory mechanism? |
| **Cross-architecture round-robin tournament** | Every pred from arch A vs every prey from arch B → catch-rate matrix + "home advantage" gap. |
| **Morphology-vs-controller swap** | Champion body + random controller vs random body + champion controller. Which degrades less mattered more — directly probes the embodied-cognition thesis. |
| **2D PCA projection** | Visual story for the trait separation question. |

---

## File map

```
cs765-memory-substrates/
├── README.md                       this document
├── preliminary_report_v3.docx      original prelim report (unchanged)
│
├── simulation.py                   2D arena + Agent + run_trial + controller registry
├── hebbian_network.py              plastic per-neuron Hebbian controller
├── echo_state_network.py           ESN controller (shared seeded reservoir)
├── feedforward_network.py          MLP baseline controller
├── openai_es.py                    OpenAI-ES optimizer (v3 — alternative to CMA-ES)
│
├── evolution_gym.py                co-evolution training loop (CLI: --controller, --observability, --replicate, --optimizer, --snapshot-every)
├── analysis.py                     post-hoc analysis pipeline (CLI: --observability, --exclude-controller)
├── analysis_trajectory.py          intermediate-generation PERMANOVA (v3 — reads populations/ snapshots)
├── calibrate_stat_budget.py        principled PP_STAT_BUDGET calibration sweep (v3)
├── make_chase_gif.py               render chase animations as GIFs
├── creature_viz.py                 morphological visualiser used during training
│
└── results/                        produced by training + analysis
    ├── <controller>_rep<N>/                full-observability runs
    │   ├── pred_champion.npy               best predator genome
    │   ├── prey_champion.npy               best prey genome
    │   ├── fitness_log.npy                 (n_gen, 2) — (pred_mean, prey_mean)
    │   ├── time_log.npy                    seconds per generation
    │   ├── results.png                     fitness + timing plot
    │   ├── config.txt                      run config record
    │   ├── creatures/                      per-snapshot creature cards + montage
    │   └── tb/                             TensorBoard event files
    │
    ├── <controller>_partial_rep<N>/        partial-observability runs (same structure)
    │
    └── analysis/
        ├── full/                           outputs for --observability full
        │   ├── summary.txt                 master report
        │   ├── story_figure.png            canonical 3-panel figure
        │   ├── trait_pca_pred.png          predator morphology PCA
        │   ├── trait_pca_prey.png          prey morphology PCA
        │   ├── tournament.png              cross-arch catch-rate heatmap
        │   ├── swap.png                    body-vs-controller bars
        │   ├── lesion_results.png          intact-vs-lesioned bars
        │   ├── behaviour.csv               raw per-replicate features
        │   └── chases/                     <controller>_rep<N>.gif animations
        │
        └── partial/                        same structure for --observability partial
```

---

## Where to find each result

| Question | Look at |
|---|---|
| Did fitness improve over generations? | `results/<controller>(_partial)?_rep<N>/results.png` per replicate, or top-right panel of `story_figure.png` for the aggregate |
| Do architectures cluster differently in morphological space? | `trait_pca_pred.png` / `trait_pca_prey.png`, and `summary.txt` PERMANOVA blocks |
| Statistical significance (with FDR)? | `summary.txt` — "p-value (BH-adj)" rows |
| Did evolution actually use the memory mechanism? | `summary.txt` lesion block; `lesion_results.png` |
| Does the body or the brain do the work? | `summary.txt` swap block; `swap.png` |
| Architecture A vs architecture B head-to-head? | `summary.txt` tournament block; `tournament.png` |
| Absolute baseline — what does a random predator achieve? | `summary.txt` random-floor block |
| How does observability change the story? | Compare `results/analysis/full/summary.txt` with `results/analysis/partial/summary.txt` |
| What does a chase look like? | `results/analysis/<obs>/chases/*.gif` |
| Slide-ready single figure for the presentation | `results/analysis/<obs>/story_figure.png` |
| Per-replicate raw behavioural data for further analysis | `results/analysis/<obs>/behaviour.csv` |

---

## CLI reference

### `evolution_gym.py`

```
--controller {hebbian,mod_hebbian,esn,mlp}   architecture (default: hebbian)
--observability {full,partial}   sensor occlusion mode (default: full)
--replicate N                    replicate index; paired seed across archs (default: 0)
--seed N                         override paired seed (default: 1000 + replicate)
--generations N                  generation budget (default: 200)
--workers N                      multiprocessing workers (default: cpu_count - 1)
--pop N                          population size (default: 50)
--results-root PATH              output root (default: ./results)
--optimizer {cma,openai-es}      evolutionary optimizer  [v3]
--snapshot-every N               save full population every N gens  [v3]
--max-steps N                    trial length in steps (default: 300)  [v3]
```

Output dir: `<results-root>/<controller>(_partial)?(_openai-es)?_rep<N>/`.
The optimizer suffix only appears when `--optimizer` is non-default, so v2
discovery patterns continue to work.

### `analysis.py`

```
--observability {full,partial}     which mode to analyse (default: full)
--results-root PATH                override results dir (default: ./results)
--exclude-controller {hebbian,...} drop a controller from the analysis  [v3]
                                   (repeatable; output goes to a suffixed dir)
```

Output dir: `<results-root>/analysis/<observability>(_no_<excluded>)*/`.
Requires at least two replicates per controller you want compared.

### `analysis_trajectory.py` (v3)

Intermediate-generation PERMANOVA — requires runs trained with `--snapshot-every`.

```
--observability {full,partial}   default: partial
--results-root PATH              default: ./results
--output PATH                    plot path (default: <root>/analysis/<obs>/trajectory.png)
--n-perm N                       permutations per checkpoint (default: 999)
```

### `calibrate_stat_budget.py` (v3)

Sweeps `PP_STAT_BUDGET` values with random genomes; picks the one maximizing
the chase-evasion engagement-window fraction.

```
--t-values 0.0,2.0,...           comma-separated T values to sweep
--n-trials N                     random-genome trials per T (default: 100)
--controller {hebbian,mod_hebbian,esn,mlp}   default: mlp
--observability {full,partial}   default: partial
--output PATH                    plot path (default: ./calibration.png)
```

### `make_chase_gif.py`

```
--observability {full,partial,any}   filter by mode (default: any)
--controller {hebbian,mod_hebbian,esn,mlp}       limit to one architecture (default: all)
--replicate N                        limit to one replicate (default: all)
--steps N                            trial length to render (default: 400)
--fps N                              GIF frame rate (default: 20)
--results-root PATH                  override results dir  [v3]
```

Output dir: `<results-root>/analysis/<observability>/chases/`.

To render champions under training conditions for v3 runs, pass the same env
vars used during training, e.g.
`PP_SENSOR_FLIP_STEP=300 PP_SENSOR_FLIP_RAMP=80 python3 make_chase_gif.py --steps 600 ...`.

### `make_escape_gif.py`

Sweeps spawn seeds to find a near-miss escape and renders it.

```
--controller {hebbian,mod_hebbian,esn,mlp}   default: auto-pick lowest-catch replicate
--replicate N                    default: auto-pick (paired with --controller)
--observability {full,partial}   default: partial
--steps N                        trial length (default: 400)
--attempts N                     spawn seeds tried before giving up (default: 30)
--best-of N                      best by final separation among first N (default: 8)
--near-miss-mult X               require min_dist ≤ X × catch_radius (default: 4.0)
--results-root PATH              override results dir  [v3]
```

## Env vars

All env vars are read once at module import. Multiprocessing workers reimport
the module so they see the same value as the parent — but if you change an env
var mid-session, restart Python.

### v4 (new)

| Env var | Default | Effect |
|---|---|---|
| `PP_V4_FITNESS_SHAPING` | `1` (on) | continuous near-miss term in `pred_fitness` |
| `PP_V4_FITNESS_SHAPING_ALPHA` | `0.3` | maximum near-miss credit (bounded < 1 so caught > uncaught) |
| `PP_V4_ESN_RESEED` | `1` (on) | derive ESN reservoir seed from replicate |
| `PP_V4_N_EPISODES` | `3` | episodes per matchup (v3 was 1) |
| `PP_V4_HEADING_NOISE_STD` | `0.0` (off) | Gaussian noise (rad) added to agent heading each step |

### v3 (inherited)

| Env var | Default | Effect |
|---|---|---|
| `PP_PRED_SPEED_FACTOR` | `0.9` | predator max-speed multiplier (v2 balance lever) |
| `PP_STAMINA_DEPLETE` / `_RECOVER` / `_FLOOR` | `0.05` / `0.025` / `0.45` | stamina dynamics |
| `PP_CATCH_RADIUS_MAX` | `1.5` | cap on the evolved catch-radius gene |
| `PP_STAT_BUDGET` | `0.0` (off) | sum of normalised stat fractions ≤ T |
| `PP_GENOME_PADDING` | `1` (on) | pad smaller-genome controllers to ESN size |
| `PP_RANDOMIZE_OBSTACLES` | `0` (off) | resample obstacle layout per trial |
| `PP_EVAL_ARENA_SEED` | `0` (off) | hold-out arena seed for evaluation |
| `PP_SENSOR_FLIP_STEP` | `0` (off) | permute sensor channels at this step |
| `PP_SENSOR_FLIP_RAMP` | `0` (instant) | interpolate the flip over N steps |
| `PP_RANDOMIZE_SENSOR_FLIP` | `0` (off) | sample flip permutation per trial |

### TensorBoard

```bash
tensorboard --logdir results/<controller>_rep<N>/tb
```

Then open <http://localhost:6006>. Logged metrics:

- `fitness/{pred,prey}_{mean,best}`
- `fitness/gap_pred_minus_prey`
- `diversity/{pred,prey}_{fitness,genome}_std`
- `hall_of_fame/{pred,prey}_size`
- `timing/seconds_per_gen`
- `histograms/{pred,prey}_fitness` (every 10 gens)

---

## How to interpret the headline results

Once you have a full sweep, the readable story is structured around three
levels in `summary.txt`:

1. **Random floor → MLP baseline → Hebbian/ESN.** If Hebbian or ESN catch
   rates don't beat the MLP baseline by more than the bootstrap CI width,
   memory isn't doing useful work in this task.

2. **Full vs partial observability.** Compare the lesion Δ across the two
   summaries. If Δ ≈ 0 under `full` but Δ ≫ 0 under `partial`, that's
   strong evidence the memory mechanism only matters when the task
   demands it.

3. **PERMANOVA on traits.** A significant BH-adjusted p-value with a
   non-trivial variance ratio (> ~0.5) is the formal answer to the
   professor's question: yes, between-architecture morphological variance
   exceeds within-architecture variance.

The tournament and swap analyses add depth: the tournament tells you whether
strategies generalise across opponent types; the swap tells you whether
the body or the brain is doing the cognitive work.

---

## Dependencies

Required:

```
numpy
matplotlib
deap          # CMA-ES; OpenAI-ES is from-scratch in openai_es.py
scipy         # used for stats (Mann-Whitney U) in helper scripts
```

Optional but used:

```
tensorboard  # live training dashboards
tqdm         # progress bar
pillow       # animation GIF writer (usually bundled with matplotlib)
pygame       # interactive rendering for legacy chase viewer
```

Install everything:

```bash
pip install numpy matplotlib deap scipy tensorboard tqdm pygame
```

v3 deleted the v2 Gymnasium env wrapper (`predator_prey_env.py`), so
`gymnasium` is no longer required.
