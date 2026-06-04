"""
make_extras.py

Generate the *new* presentation figures from existing champions:
  - opponent_identity.png   (slide: occlusion-bridging finding)
  - kinematics.png          (slide: ESN-is-energetically-consistent finding)
  - fitness_bands.png       (slide: Hebbian inter-replicate variance)
  - lesion_with_floor.png   (replacement: lesion bars + random-floor third bar)
  - trait_pca_pred.png      (overwrite: now with 95% covariance ellipses)
  - trait_pca_prey.png      (overwrite: now with 95% covariance ellipses)

Reuses the champion .npy files under results/<ctrl>(_partial)?_rep<N>/ and
the loaders inside analysis.py — does not re-run tournament / swap / lesion.

Usage:
    python3 make_extras.py --observability partial
    python3 make_extras.py --observability full
    python3 make_extras.py --observability both
"""

import os
import argparse
import numpy as np

import analysis as A


def load_raw(observability: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Walk discovered runs, load champions; return (raw, controllers, replicates, pred_traits, prey_traits)."""
    # Pass root explicitly: discover_runs default-arg was captured at module
    # load and won't pick up a post-import attribute patch.
    runs = A.discover_runs(root=A.RESULTS_ROOT, observability=observability)
    raw, ctrls, reps, p_traits, y_traits = {}, [], [], [], []
    for ctrl, by_rep in runs.items():
        for rep, (p_path, y_path) in sorted(by_rep.items()):
            pred_g = np.load(p_path); prey_g = np.load(y_path)
            raw[(ctrl, rep)] = (pred_g, prey_g)
            ctrls.append(ctrl); reps.append(rep)
            p_traits.append(A.trait_vector(pred_g))
            y_traits.append(A.trait_vector(prey_g))
    return (raw,
            np.array(ctrls), np.array(reps),
            np.array(p_traits), np.array(y_traits))


def run_for(observability: str):
    out_dir = os.path.join(A.ANALYSIS_DIR, observability)
    os.makedirs(out_dir, exist_ok=True)

    raw, controllers, replicates, pred_traits, prey_traits = load_raw(observability)
    if not raw:
        print(f"[{observability}] no runs found")
        return

    print(f"\n=== {observability.upper()}  ·  {len(raw)} champion pairs ===\n")

    # 1) PCA with 95% covariance ellipses (overwrites existing)
    print(f"[{observability}] PCA with ellipses...")
    A.plot_trait_pca(pred_traits, controllers, 'predator',
                     os.path.join(out_dir, "trait_pca_pred.png"))
    A.plot_trait_pca(prey_traits, controllers, 'prey',
                     os.path.join(out_dir, "trait_pca_prey.png"))

    # 2) Fitness bands across replicates
    print(f"[{observability}] fitness bands...")
    curves = A.load_fitness_curves(observability=observability)
    A.plot_fitness_bands(curves, os.path.join(out_dir, "fitness_bands.png"),
                         role='predator')

    # 3) Kinematic features per controller
    print(f"[{observability}] kinematic features (this runs trials, takes ~1-2 min)...")
    kin_rows = A.kinematic_features_per_replicate(raw, observability=observability)
    A.plot_kinematics(kin_rows, os.path.join(out_dir, "kinematics.png"))
    # Save raw rows for back-pocket / appendix table
    csv_path = os.path.join(out_dir, "kinematics.csv")
    with open(csv_path, "w") as f:
        f.write("controller,replicate,exertion,turn_rate,turn_autocorr,path_straightness\n")
        for r in kin_rows:
            f.write(f"{r['controller']},{r['replicate']},"
                    f"{r['exertion']:.4f},{r['turn_rate']:.4f},"
                    f"{r['turn_autocorr']:.4f},{r['path_straightness']:.4f}\n")
    print(f"  saved {csv_path}")

    # 4) Opponent-identity test
    print(f"[{observability}] opponent-identity test (this runs trials, takes ~2-3 min)...")
    opp_rows = A.opponent_identity_test(raw, observability=observability)
    A.plot_opponent_identity(opp_rows, os.path.join(out_dir, "opponent_identity.png"))
    # Save raw rows
    csv_path = os.path.join(out_dir, "opponent_identity.csv")
    with open(csv_path, "w") as f:
        f.write("controller,replicate,no_swap,swapped,delta\n")
        for r in opp_rows:
            f.write(f"{r['controller']},{r['replicate']},"
                    f"{r['no_swap']:.4f},{r['swapped']:.4f},{r['delta']:.4f}\n")
    print(f"  saved {csv_path}")

    # 5) Lesion plot with random-floor (replaces existing).
    #    Recompute the floor here so we don't need the previous summary state.
    print(f"[{observability}] lesion + floor plot...")
    # Lesion rows: rebuild by re-running lesion_eval (fast — 20 trials × ~5 reps × 2 controllers)
    print("  re-running lesion_eval to obtain intact/lesioned catch...")
    lesion_rows = []
    for (ctrl, rep), (pred_g, prey_g) in sorted(raw.items()):
        if ctrl not in ('hebbian', 'mod_hebbian', 'esn'):
            continue
        rseed  = A.replicate_seed_for(rep)
        intact = A.lesion_eval(pred_g, prey_g, ctrl, 'intact',
                               observability=observability, replicate_seed=rseed)
        ablate = A.lesion_eval(pred_g, prey_g, ctrl, 'lesion',
                               observability=observability, replicate_seed=rseed)
        lesion_rows.append({
            'controller':       ctrl,
            'replicate':        rep,
            'intact_catch':     intact['catch_rate'],
            'lesioned_catch':   ablate['catch_rate'],
            'delta':            intact['catch_rate'] - ablate['catch_rate'],
        })

    print("  computing random-predator floor...")
    floor_rows = []
    for ctrl in np.unique(controllers):
        prey_champs = [raw[(c, r)][1] for (c, r) in raw if c == ctrl]
        prey_seeds  = [A.replicate_seed_for(r) for (c, r) in raw if c == ctrl]
        floor_rows.append(A.random_floor(prey_champs, ctrl,
                                         observability=observability,
                                         prey_replicate_seeds=prey_seeds))
    A.plot_lesion(lesion_rows,
                  os.path.join(out_dir, "lesion_results.png"),
                  floor_rows=floor_rows)

    print(f"\n[{observability}] done.\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observability", default='both',
                        choices=['full', 'partial', 'both'])
    parser.add_argument("--results-root", default=None,
                        help="override results dir (default ./results)")
    args = parser.parse_args()

    if args.results_root is not None:
        # Patch the imported analysis module's constants so all helpers
        # discover and write under the new root.
        A.RESULTS_ROOT = args.results_root
        A.ANALYSIS_DIR = os.path.join(args.results_root, "analysis")

    modes = ['full', 'partial'] if args.observability == 'both' else [args.observability]
    for m in modes:
        run_for(m)


if __name__ == "__main__":
    main()
