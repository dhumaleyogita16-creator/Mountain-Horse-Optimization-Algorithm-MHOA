import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from terrain.terrain_gen import Terrain
from algorithms.path_encoding import PathProblem
from algorithms.mhoa import run_mhoa

GRID_SIZE = 256
N_POP = 22
T_MAX = 80
N_SEEDS = int(os.environ.get("N_SEEDS_ABL", 10))

REGIONS = ["western_ghats", "himalayas", "alps", "rockies"]
START, GOAL = (20, 20), (230, 230)

VARIANTS = [None, "climbing", "herd_cooperation", "terrain_memory",
            "adaptive_exploration", "safe_descent", "energy_conservation", "stability"]
VARIANT_LABEL = {
    None: "Full_MHOA", "climbing": "wo_climbing", "herd_cooperation": "wo_herd_cooperation",
    "terrain_memory": "wo_terrain_memory", "adaptive_exploration": "wo_adaptive_exploration",
    "safe_descent": "wo_safe_descent", "energy_conservation": "wo_energy_conservation",
    "stability": "wo_stability",
}

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)


RESULTS_PATH = os.path.join(OUT_DIR, "ablation.json")


def load_existing():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return []


def main():
    all_results = load_existing()
    done = {(r["region"], r["variant"]) for r in all_results}
    only_region = os.environ.get("REGION")
    regions = [only_region] if only_region else REGIONS
    for region in regions:
        terr = Terrain(region, size=GRID_SIZE, seed=hash(region) % 1000)
        prob = PathProblem(terr, start=START, goal=GOAL)
        print(f"=== Ablation: {region} ===")
        for variant in VARIANTS:
            label = VARIANT_LABEL[variant]
            if (region, label) in done:
                print(f"skip {region}/{label}")
                continue
            runs = []
            t0 = time.time()
            for sd in range(N_SEEDS):
                res = run_mhoa(prob, N=N_POP, T_max=T_MAX, seed=sd, ablate=variant)
                path = prob.reconstruct(res["X_lead"])
                m = prob.evaluate_path_points(path)
                runs.append(dict(seed=sd, fitness=float(res["f_lead"]),
                                  convergence=res["convergence"].tolist(),
                                  **{k: float(v) for k, v in m.items()}))
            fits = [r["fitness"] for r in runs]
            print(f"    {label}: mean={np.mean(fits):.2f} std={np.std(fits):.2f} time={time.time()-t0:.1f}s")
            all_results.append(dict(region=region, variant=label, runs=runs))
            with open(RESULTS_PATH, "w") as f:
                json.dump(all_results, f)
    print("DONE ablation.")


if __name__ == "__main__":
    main()
