import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from terrain.terrain_gen import Terrain
from algorithms.path_encoding import PathProblem
from algorithms.mhoa import run_mhoa
from algorithms.baselines import BASELINES
from algorithms.graph_planners import astar, dijkstra_path, rrt_star

GRID_SIZE = 256
N_POP = 22
T_MAX = 80
N_SEEDS = int(os.environ.get("N_SEEDS", 6))
RRT_MAX_NODES = 1200

REGIONS = ["western_ghats", "himalayas", "alps", "rockies"]
# Two geometrically distinct start-goal pairs per region (grid coords, 256x256):
PAIRS = {
    "diagonal": ((20, 20), (230, 230)),   # long diagonal crossing dominant ridge (matches original study)
    "lateral":  ((30, 200), (220, 40)),   # cross-diagonal, different ridge-crossing geometry
}

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def run_one_instance(region, pair_name, start, goal):
    terr = Terrain(region, size=GRID_SIZE, seed=hash(region) % 1000)
    prob = PathProblem(terr, start=start, goal=goal)
    out = {"region": region, "pair": pair_name, "start": start, "goal": goal,
           "terrain_stats": terr.stats(), "algorithms": {}}

    def collect(name, fn, seeds):
        runs = []
        t0 = time.time()
        for sd in seeds:
            t1 = time.time()
            res = fn(sd)
            rt = time.time() - t1
            path = prob.reconstruct(res["X_lead"]) if "X_lead" in res else res["path"]
            metrics = prob.evaluate_path_points(path)
            runs.append(dict(seed=sd, fitness=float(res["f_lead"]), runtime=rt, **{k: float(v) for k, v in metrics.items()},
                              convergence=res.get("convergence", np.array([])).tolist() if isinstance(res.get("convergence", None), np.ndarray) else None))
        out["algorithms"][name] = runs
        print(f"    {name}: {len(runs)} runs in {time.time()-t0:.1f}s, mean fitness={np.mean([r['fitness'] for r in runs]):.2f}")

    seeds = list(range(N_SEEDS))
    print(f"  [MHOA] {region}/{pair_name}")
    collect("MHOA", lambda sd: run_mhoa(prob, N=N_POP, T_max=T_MAX, seed=sd), seeds)
    for name, fn in BASELINES.items():
        collect(name, lambda sd, fn=fn: fn(prob, N=N_POP, T_max=T_MAX, seed=sd), seeds)

    # RRT* (stochastic, own seed set)
    def rrt_wrap(sd):
        path, cost, nnodes = rrt_star(terr, start, goal, seed=sd, max_nodes=RRT_MAX_NODES)
        f = prob.fitness((path[:1] * 0)[0] if False else None) if False else None
        m = prob.evaluate_path_points(path)
        F = m["L"] / prob.L_sg + m["energy"] / prob.L_sg + 2.0 * m["risk"] + m["slope_pen"] + 0.5 * m["turning"] + 5000 * m["collision"]
        return {"f_lead": F, "path": path}
    collect("RRT*", rrt_wrap, seeds)

    # A* / Dijkstra: deterministic, single run
    for name, fn in [("A*", astar), ("Dijkstra", dijkstra_path)]:
        t1 = time.time()
        path, cost, nvis = fn(terr, start, goal)
        rt = time.time() - t1
        m = prob.evaluate_path_points(path)
        F = m["L"] / prob.L_sg + m["energy"] / prob.L_sg + 2.0 * m["risk"] + m["slope_pen"] + 0.5 * m["turning"] + 5000 * m["collision"]
        out["algorithms"][name] = [dict(seed=0, fitness=float(F), runtime=rt, **{k: float(v) for k, v in m.items()}, convergence=None)]
        print(f"    {name}: 1 run in {rt:.2f}s, fitness={F:.2f}, nodes/cells visited={nvis}")

    return out


RESULTS_PATH = os.path.join(OUT_DIR, "main_comparison.json")


def load_existing():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return []


def main():
    all_results = load_existing()
    done = {(r["region"], r["pair"]) for r in all_results}
    todo = os.environ.get("INSTANCES")  # e.g. "western_ghats:diagonal,alps:lateral"
    if todo:
        instance_list = []
        for item in todo.split(","):
            region, pair_name = item.split(":")
            instance_list.append((region, pair_name, *PAIRS[pair_name]))
    else:
        instance_list = [(region, pair_name, s, g) for region in REGIONS for pair_name, (s, g) in PAIRS.items()]

    for region, pair_name, s, g in instance_list:
        if (region, pair_name) in done:
            print(f"skip (already done) {region}/{pair_name}")
            continue
        print(f"=== {region} / {pair_name} ===")
        res = run_one_instance(region, pair_name, s, g)
        all_results.append(res)
        with open(RESULTS_PATH, "w") as f:
            json.dump(all_results, f)
    print("DONE. Saved", len(all_results), "instances total.")


if __name__ == "__main__":
    main()
