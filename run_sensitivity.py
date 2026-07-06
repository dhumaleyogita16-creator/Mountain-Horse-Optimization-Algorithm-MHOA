import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from terrain.terrain_gen import Terrain
from algorithms.path_encoding import PathProblem
from algorithms.mhoa import run_mhoa

GRID_SIZE = 256
REGION = "western_ghats"
START, GOAL = (20, 20), (230, 230)
N_SEEDS = int(os.environ.get("N_SEEDS_SENS", 6))

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "sensitivity.json")

# One-at-a-time sweeps around the manuscript's default operating point
SWEEPS = {
    "population":  dict(param="N", values=[10, 16, 22, 32, 48, 64], default=dict(N=22, T_max=80)),
    "iterations":  dict(param="T_max", values=[20, 40, 80, 120, 160, 200], default=dict(N=22, T_max=80)),
    "c1_max":      dict(param="c1_max", values=[1.2, 1.6, 2.2, 2.8, 3.4], default=dict(N=22, T_max=80, c1_max=2.2)),
    "c2":          dict(param="c2", values=[0.6, 1.0, 1.6, 2.2, 2.8], default=dict(N=22, T_max=80, c2=1.6)),
    "c3_max":      dict(param="c3_max", values=[0.6, 1.0, 1.4, 1.8, 2.2], default=dict(N=22, T_max=80, c3_max=1.4)),
    "gamma":       dict(param="gamma", values=[0.5, 0.7, 0.85, 0.95, 0.99], default=dict(N=22, T_max=80, gamma=0.85)),
    "kappa":       dict(param="kappa", values=[0.005, 0.015, 0.03, 0.06, 0.12], default=dict(N=22, T_max=80, kappa=0.03)),
}

# Grid sweep (population x c1_max) for a heatmap
GRID_POP = [10, 22, 40, 60]
GRID_C1 = [1.2, 1.8, 2.2, 2.8, 3.4]


def load_existing():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return {"sweeps": {}, "grid": []}


def run_config(prob, cfg, n_seeds):
    fits, times = [], []
    for sd in range(n_seeds):
        t0 = time.time()
        kwargs = {k: v for k, v in cfg.items() if k != "N" and k != "T_max"}
        res = run_mhoa(prob, N=cfg.get("N", 22), T_max=cfg.get("T_max", 80), seed=sd, **kwargs)
        times.append(time.time() - t0)
        fits.append(res["f_lead"])
    return dict(mean=float(np.mean(fits)), std=float(np.std(fits)), fits=fits,
                mean_runtime=float(np.mean(times)))


def main():
    terr = Terrain(REGION, size=GRID_SIZE, seed=hash(REGION) % 1000)
    prob = PathProblem(terr, start=START, goal=GOAL)
    data = load_existing()

    only = os.environ.get("SWEEP")
    sweep_names = [only] if only else list(SWEEPS.keys())
    for name in sweep_names:
        if name in data["sweeps"]:
            print(f"skip sweep {name}")
            continue
        spec = SWEEPS[name]
        results = []
        for val in spec["values"]:
            cfg = dict(spec["default"])
            cfg[spec["param"]] = val
            r = run_config(prob, cfg, N_SEEDS)
            results.append(dict(value=val, **r))
            print(f"  sweep={name} {spec['param']}={val}: mean={r['mean']:.2f} std={r['std']:.2f}")
        data["sweeps"][name] = dict(param=spec["param"], results=results)
        with open(RESULTS_PATH, "w") as f:
            json.dump(data, f)

    if os.environ.get("DO_GRID", "0") == "1":
        done_grid = {(g["N"], g["c1_max"]) for g in data["grid"]}
        for N in GRID_POP:
            for c1 in GRID_C1:
                if (N, c1) in done_grid:
                    continue
                r = run_config(prob, dict(N=N, T_max=80, c1_max=c1), N_SEEDS)
                data["grid"].append(dict(N=N, c1_max=c1, **r))
                print(f"  grid N={N} c1_max={c1}: mean={r['mean']:.2f}")
                with open(RESULTS_PATH, "w") as f:
                    json.dump(data, f)

    print("DONE sensitivity.")


if __name__ == "__main__":
    main()
