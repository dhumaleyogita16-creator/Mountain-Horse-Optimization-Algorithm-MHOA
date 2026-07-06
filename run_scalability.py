import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from terrain.terrain_gen import Terrain
from algorithms.path_encoding import PathProblem
from algorithms.mhoa import run_mhoa
from algorithms.graph_planners import astar, dijkstra_path

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
RESULTS_PATH = os.path.join(OUT_DIR, "scalability.json")
N_SEEDS = 3


def load_existing():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return {"grid_size": [], "population": []}


def main():
    data = load_existing()
    done_grid = {g["size"] for g in data["grid_size"]}
    for size in [128, 192, 256, 320, 384]:
        if size in done_grid:
            continue
        terr = Terrain("western_ghats", size=size, seed=0)
        s, g = (int(0.08 * size), int(0.08 * size)), (int(0.9 * size), int(0.9 * size))
        prob = PathProblem(terr, start=s, goal=g)
        mhoa_times = []
        for sd in range(N_SEEDS):
            t0 = time.time()
            run_mhoa(prob, N=22, T_max=80, seed=sd)
            mhoa_times.append(time.time() - t0)
        t0 = time.time()
        astar(terr, s, g)
        astar_t = time.time() - t0
        t0 = time.time()
        dijkstra_path(terr, s, g)
        dijkstra_t = time.time() - t0
        data["grid_size"].append(dict(size=size, mhoa_mean_time=float(np.mean(mhoa_times)),
                                       astar_time=astar_t, dijkstra_time=dijkstra_t))
        print(f"size={size}: MHOA={np.mean(mhoa_times):.2f}s A*={astar_t:.2f}s Dijkstra={dijkstra_t:.2f}s")
        with open(RESULTS_PATH, "w") as f:
            json.dump(data, f)

    done_pop = {p["N"] for p in data["population"]}
    terr = Terrain("western_ghats", size=256, seed=0)
    prob = PathProblem(terr, start=(20, 20), goal=(230, 230))
    for N in [10, 22, 40, 60, 90, 130]:
        if N in done_pop:
            continue
        times = []
        for sd in range(N_SEEDS):
            t0 = time.time()
            run_mhoa(prob, N=N, T_max=80, seed=sd)
            times.append(time.time() - t0)
        data["population"].append(dict(N=N, mean_time=float(np.mean(times))))
        print(f"N={N}: mean_time={np.mean(times):.2f}s")
        with open(RESULTS_PATH, "w") as f:
            json.dump(data, f)

    print("DONE scalability.")


if __name__ == "__main__":
    main()
