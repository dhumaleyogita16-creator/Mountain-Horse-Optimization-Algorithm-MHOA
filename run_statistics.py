import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy import stats

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")


def cohen_d(a, b):
    a, b = np.array(a), np.array(b)
    pooled_std = np.sqrt(((len(a) - 1) * a.std(ddof=1) ** 2 + (len(b) - 1) * b.std(ddof=1) ** 2) / (len(a) + len(b) - 2) + 1e-12)
    return (a.mean() - b.mean()) / pooled_std


def ci95(a):
    a = np.array(a)
    m, se = a.mean(), stats.sem(a)
    h = se * stats.t.ppf(0.975, len(a) - 1) if len(a) > 1 else 0.0
    return m - h, m + h


def analyze_main_comparison():
    with open(os.path.join(OUT_DIR, "main_comparison.json")) as f:
        instances = json.load(f)
    pop_algos = ["MHOA", "PSO", "GWO", "WOA", "HHO", "AO", "SMA"]
    out = {"per_instance": [], "pooled": {}}

    pooled_fits = {a: [] for a in pop_algos}
    for inst in instances:
        fits = {a: [r["fitness"] for r in inst["algorithms"][a]] for a in pop_algos}
        n = min(len(v) for v in fits.values())
        fits = {a: v[:n] for a, v in fits.items()}
        wilcoxon_res = {}
        for a in pop_algos:
            if a == "MHOA":
                continue
            try:
                w, p = stats.wilcoxon(fits["MHOA"], fits[a])
            except ValueError:
                w, p = float("nan"), 1.0
            d = cohen_d(fits["MHOA"], fits[a])
            wilcoxon_res[a] = dict(W=float(w), p=float(p), cohens_d=float(d),
                                    significant_bonf=bool(p < 0.05 / (len(pop_algos) - 1)))
        try:
            fried_stat, fried_p = stats.friedmanchisquare(*[fits[a] for a in pop_algos])
        except ValueError:
            fried_stat, fried_p = float("nan"), 1.0
        ranks = np.array([stats.rankdata([fits[a][i] for a in pop_algos]) for i in range(n)])
        avg_ranks = {a: float(ranks[:, j].mean()) for j, a in enumerate(pop_algos)}
        for a in pop_algos:
            pooled_fits[a].extend(fits[a])
        out["per_instance"].append(dict(
            region=inst["region"], pair=inst["pair"], n_runs=n,
            mean_fitness={a: float(np.mean(fits[a])) for a in pop_algos},
            std_fitness={a: float(np.std(fits[a])) for a in pop_algos},
            wilcoxon_vs_mhoa=wilcoxon_res,
            friedman_chi2=float(fried_stat), friedman_p=float(fried_p),
            avg_ranks=avg_ranks,
        ))

    n_pool = min(len(v) for v in pooled_fits.values())
    pooled_fits_trim = {a: v[:n_pool] for a, v in pooled_fits.items()}
    wilcoxon_pooled = {}
    for a in pop_algos:
        if a == "MHOA":
            continue
        w, p = stats.wilcoxon(pooled_fits_trim["MHOA"][:n_pool], pooled_fits_trim[a][:n_pool])
        d = cohen_d(pooled_fits_trim["MHOA"], pooled_fits_trim[a])
        wilcoxon_pooled[a] = dict(W=float(w), p=float(p), cohens_d=float(d),
                                   significant_bonf=bool(p < 0.05 / (len(pop_algos) - 1)))
    fried_stat, fried_p = stats.friedmanchisquare(*[pooled_fits_trim[a] for a in pop_algos])
    ranks = np.array([stats.rankdata([pooled_fits_trim[a][i] for a in pop_algos]) for i in range(n_pool)])
    avg_ranks = {a: float(ranks[:, j].mean()) for j, a in enumerate(pop_algos)}
    k = len(pop_algos)
    q_alpha = 2.949  # Nemenyi critical value, k=7, alpha=0.05
    CD = q_alpha * np.sqrt(k * (k + 1) / (6.0 * n_pool))
    cis = {a: ci95(pooled_fits_trim[a]) for a in pop_algos}

    out["pooled"] = dict(
        n_total_runs=n_pool, mean_fitness={a: float(np.mean(pooled_fits_trim[a])) for a in pop_algos},
        std_fitness={a: float(np.std(pooled_fits_trim[a])) for a in pop_algos},
        ci95={a: list(map(float, cis[a])) for a in pop_algos},
        wilcoxon_vs_mhoa=wilcoxon_pooled,
        friedman_chi2=float(fried_stat), friedman_p=float(fried_p),
        avg_ranks=avg_ranks, nemenyi_CD=float(CD),
    )
    return out


def analyze_ablation():
    with open(os.path.join(OUT_DIR, "ablation.json")) as f:
        records = json.load(f)
    by_region = {}
    for rec in records:
        by_region.setdefault(rec["region"], {})[rec["variant"]] = [r["fitness"] for r in rec["runs"]]
    out = {}
    for region, variants in by_region.items():
        full = variants["Full_MHOA"]
        region_out = {"mean_std": {v: [float(np.mean(f)), float(np.std(f))] for v, f in variants.items()}}
        wil = {}
        for v, f in variants.items():
            if v == "Full_MHOA":
                continue
            n = min(len(full), len(f))
            try:
                w, p = stats.wilcoxon(full[:n], f[:n])
            except ValueError:
                w, p = float("nan"), 1.0
            d = cohen_d(full[:n], f[:n])
            wil[v] = dict(W=float(w), p=float(p), cohens_d=float(d))
        region_out["wilcoxon_vs_full"] = wil
        out[region] = region_out
    return out


def main():
    result = {"main_comparison": analyze_main_comparison(), "ablation": analyze_ablation()}
    with open(os.path.join(OUT_DIR, "statistics.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["main_comparison"]["pooled"], indent=2))


if __name__ == "__main__":
    main()
