import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG_DIR, exist_ok=True)
DPI = 600

POP_ALGOS = ["MHOA", "PSO", "GWO", "WOA", "HHO", "AO", "SMA"]
COLORS = dict(zip(POP_ALGOS, plt.cm.tab10(np.linspace(0, 1, 7))))


def savefig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def fig_terrain_panels():
    from terrain.terrain_gen import Terrain
    regions = ["western_ghats", "himalayas", "alps", "rockies"]
    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    for i, region in enumerate(regions):
        t = Terrain(region, size=256, seed=hash(region) % 1000)
        ims = [t.elev, t.slope, t.risk, t.obstacle]
        titles = ["Elevation (m)", "Slope (deg)", "Composite risk", "Obstacle mask"]
        cmaps = ["terrain", "inferno", "magma", "gray"]
        for j in range(4):
            ax = axes[i, j]
            im = ax.imshow(ims[j], cmap=cmaps[j])
            if i == 0:
                ax.set_title(titles[j], fontsize=11)
            if j == 0:
                ax.set_ylabel(region.replace("_", " ").title(), fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Calibrated synthetic terrain layers across four mountain-region scenarios", y=1.0)
    savefig(fig, "fig1_terrain_layers.png")


def fig_convergence():
    with open(os.path.join(OUT_DIR, "main_comparison.json")) as f:
        instances = json.load(f)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=False)
    for idx, inst in enumerate(instances):
        ax = axes[idx // 4, idx % 4]
        for algo in POP_ALGOS:
            curves = [r["convergence"] for r in inst["algorithms"][algo] if r["convergence"]]
            if not curves:
                continue
            arr = np.array(curves)
            mean_curve = arr.mean(axis=0)
            ax.plot(mean_curve, label=algo, color=COLORS[algo], lw=1.3)
        ax.set_title(f"{inst['region']} / {inst['pair']}", fontsize=9)
        ax.set_xlabel("Iteration"); ax.set_ylabel("Best fitness")
    axes[0, 0].legend(fontsize=7, ncol=1)
    fig.suptitle("Convergence curves (mean best fitness) across all scenario/pair instances", y=1.02)
    fig.tight_layout()
    savefig(fig, "fig2_convergence.png")


def fig_boxplot():
    with open(os.path.join(OUT_DIR, "main_comparison.json")) as f:
        instances = json.load(f)
    pooled = {a: [] for a in POP_ALGOS}
    for inst in instances:
        for a in POP_ALGOS:
            pooled[a].extend([r["fitness"] for r in inst["algorithms"][a]])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([pooled[a] for a in POP_ALGOS], labels=POP_ALGOS, showfliers=True)
    ax.set_ylabel("Scalarized fitness")
    ax.set_title("Pooled fitness distribution across 4 regions x 2 start-goal pairs (n=%d/algorithm)" % len(pooled["MHOA"]))
    savefig(fig, "fig3_boxplot_fitness.png")


def fig_ablation():
    with open(os.path.join(OUT_DIR, "ablation.json")) as f:
        records = json.load(f)
    regions = sorted(set(r["region"] for r in records))
    variants = ["Full_MHOA", "wo_climbing", "wo_herd_cooperation", "wo_terrain_memory",
                "wo_adaptive_exploration", "wo_safe_descent", "wo_energy_conservation", "wo_stability"]
    fig, ax = plt.subplots(figsize=(12, 6))
    width = 0.1
    x = np.arange(len(variants))
    for i, region in enumerate(regions):
        means = []
        stds = []
        for v in variants:
            rec = next(r for r in records if r["region"] == region and r["variant"] == v)
            fits = [rr["fitness"] for rr in rec["runs"]]
            means.append(np.mean(fits)); stds.append(np.std(fits))
        ax.bar(x + i * width, means, width, yerr=stds, capsize=2, label=region.replace("_", " ").title())
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(variants, rotation=30, ha="right")
    ax.set_ylabel("Mean scalarized fitness (+/- std)")
    ax.set_title("Ablation study: Full MHOA vs. seven single-operator-removed variants")
    ax.legend()
    savefig(fig, "fig4_ablation.png")


def fig_sensitivity():
    with open(os.path.join(OUT_DIR, "sensitivity.json")) as f:
        data = json.load(f)
    sweeps = data["sweeps"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for i, (name, spec) in enumerate(sweeps.items()):
        ax = axes[i // 4, i % 4]
        vals = [r["value"] for r in spec["results"]]
        means = [r["mean"] for r in spec["results"]]
        stds = [r["std"] for r in spec["results"]]
        ax.errorbar(vals, means, yerr=stds, marker="o", capsize=3)
        ax.set_xlabel(spec["param"]); ax.set_ylabel("Mean fitness")
        ax.set_title(name)
    for j in range(len(sweeps), 8):
        axes[j // 4, j % 4].axis("off")
    fig.suptitle("Parameter sensitivity: one-at-a-time sweeps (western Ghats scenario)", y=1.02)
    fig.tight_layout()
    savefig(fig, "fig5_parameter_sensitivity.png")

    grid = data["grid"]
    Ns = sorted(set(g["N"] for g in grid))
    C1s = sorted(set(g["c1_max"] for g in grid))
    Z = np.zeros((len(Ns), len(C1s)))
    for g in grid:
        Z[Ns.index(g["N"]), C1s.index(g["c1_max"])] = g["mean"]
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(Z, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(C1s))); ax.set_xticklabels(C1s)
    ax.set_yticks(range(len(Ns))); ax.set_yticklabels(Ns)
    ax.set_xlabel("c1_max (climbing coefficient)"); ax.set_ylabel("Population size N")
    ax.set_title("Mean fitness heatmap: population x climbing coefficient")
    plt.colorbar(im, ax=ax, label="Mean fitness (lower=better)")
    savefig(fig, "fig6_sensitivity_heatmap.png")


def fig_scalability():
    with open(os.path.join(OUT_DIR, "scalability.json")) as f:
        data = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    gs = data["grid_size"]
    sizes = [g["size"] for g in gs]
    axes[0].plot(sizes, [g["mhoa_mean_time"] for g in gs], marker="o", label="MHOA")
    axes[0].plot(sizes, [g["astar_time"] for g in gs], marker="s", label="A*")
    axes[0].plot(sizes, [g["dijkstra_time"] for g in gs], marker="^", label="Dijkstra")
    axes[0].set_xlabel("Grid size (N x N cells)"); axes[0].set_ylabel("Wall-clock time (s)")
    axes[0].set_title("Runtime vs. terrain grid resolution"); axes[0].legend()

    pop = data["population"]
    Ns = [p["N"] for p in pop]
    times = [p["mean_time"] for p in pop]
    axes[1].plot(Ns, times, marker="o", color="darkred")
    coeffs = np.polyfit(Ns, times, 1)
    axes[1].plot(Ns, np.polyval(coeffs, Ns), "--", color="gray", label=f"linear fit (slope={coeffs[0]:.3f})")
    axes[1].set_xlabel("Population size N"); axes[1].set_ylabel("Wall-clock time (s)")
    axes[1].set_title("MHOA runtime vs. population size (T_max=80)"); axes[1].legend()
    fig.tight_layout()
    savefig(fig, "fig7_scalability.png")


def fig_critical_difference():
    with open(os.path.join(OUT_DIR, "statistics.json")) as f:
        stats_data = json.load(f)
    ranks = stats_data["main_comparison"]["pooled"]["avg_ranks"]
    CD = stats_data["main_comparison"]["pooled"]["nemenyi_CD"]
    algos = sorted(ranks, key=lambda a: ranks[a])
    vals = [ranks[a] for a in algos]
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(vals, [0] * len(vals), "o", color="black")
    for a, v in zip(algos, vals):
        ax.annotate(f"{a}\n({v:.2f})", (v, 0), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9)
    lo = min(vals)
    ax.plot([lo, lo + CD], [-0.15, -0.15], color="red", lw=2)
    ax.annotate(f"CD={CD:.2f}", (lo + CD / 2, -0.15), textcoords="offset points", xytext=(0, -15), ha="center", color="red")
    ax.set_ylim(-0.4, 0.4)
    ax.set_yticks([])
    ax.set_xlabel("Average Friedman rank (lower = better)")
    ax.set_title("Nemenyi critical-difference diagram (pooled across 8 scenario/pair instances)")
    savefig(fig, "fig8_critical_difference.png")


def fig_radar():
    with open(os.path.join(OUT_DIR, "main_comparison.json")) as f:
        instances = json.load(f)
    metrics = ["fitness", "L", "energy", "risk", "runtime"]
    pooled = {a: {m: [] for m in metrics} for a in POP_ALGOS}
    for inst in instances:
        for a in POP_ALGOS:
            for r in inst["algorithms"][a]:
                pooled[a]["fitness"].append(r["fitness"])
                pooled[a]["L"].append(r["L"])
                pooled[a]["energy"].append(r["energy"])
                pooled[a]["risk"].append(r["risk"])
                pooled[a]["runtime"].append(r["runtime"])
    means = {a: {m: np.mean(v) for m, v in d.items()} for a, d in pooled.items()}
    norm = {m: {} for m in metrics}
    for m in metrics:
        vals = [means[a][m] for a in POP_ALGOS]
        lo, hi = min(vals), max(vals)
        for a in POP_ALGOS:
            norm[m][a] = 1 - (means[a][m] - lo) / (hi - lo + 1e-12)  # 1.0 = best (lowest)

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for a in POP_ALGOS:
        vals = [norm[m][a] for m in metrics]
        vals += vals[:1]
        ax.plot(angles, vals, label=a, color=COLORS[a])
        ax.fill(angles, vals, alpha=0.05, color=COLORS[a])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    ax.set_title("Normalized multi-metric performance profile (1.0 = best among algorithms)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
    savefig(fig, "fig9_radar.png")


if __name__ == "__main__":
    fig_terrain_panels()
    fig_convergence()
    fig_boxplot()
    fig_ablation()
    fig_sensitivity()
    fig_scalability()
    fig_critical_difference()
    fig_radar()
    print("ALL FIGURES DONE")
