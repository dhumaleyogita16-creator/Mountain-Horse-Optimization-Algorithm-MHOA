"""
baselines.py -- PSO, GWO, WOA, HHO, AO, SMA from their original published update
equations [refs 2-6, 9 in manuscript], operating on the identical PathProblem
control-point encoding and an identical (N, T_max) budget as MHOA.
"""
import numpy as np


def _init_pop(problem, N, rng):
    X = rng.uniform(problem.lb, problem.ub, size=(N, problem.K))
    f = np.array([problem.fitness(X[i])[0] for i in range(N)])
    return X, f


def run_pso(problem, N=22, T_max=80, seed=0, w=0.7, c1=1.5, c2=1.5):
    rng = np.random.default_rng(seed)
    lb, ub = problem.lb, problem.ub
    X, f = _init_pop(problem, N, rng)
    V = np.zeros_like(X)
    P, fP = X.copy(), f.copy()
    g_idx = np.argmin(f)
    G, fG = X[g_idx].copy(), f[g_idx]
    conv = np.zeros(T_max)
    for t in range(T_max):
        r1 = rng.uniform(0, 1, X.shape)
        r2 = rng.uniform(0, 1, X.shape)
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (G - X)
        X = np.clip(X + V, lb, ub)
        f = np.array([problem.fitness(X[i])[0] for i in range(N)])
        improved = f < fP
        P[improved] = X[improved]
        fP[improved] = f[improved]
        b = np.argmin(fP)
        if fP[b] < fG:
            G, fG = P[b].copy(), fP[b]
        conv[t] = fG
    return dict(X_lead=G, f_lead=fG, convergence=conv)


def run_gwo(problem, N=22, T_max=80, seed=0):
    rng = np.random.default_rng(seed)
    lb, ub = problem.lb, problem.ub
    X, f = _init_pop(problem, N, rng)
    conv = np.zeros(T_max)
    for t in range(T_max):
        order = np.argsort(f)
        alpha, beta, delta = X[order[0]], X[order[1]], X[order[2]]
        a = 2 - 2 * t / max(T_max - 1, 1)
        for lead in (alpha, beta, delta):
            pass
        A1 = 2 * a * rng.uniform(0, 1, X.shape) - a
        C1 = 2 * rng.uniform(0, 1, X.shape)
        D_alpha = np.abs(C1 * alpha - X)
        X1 = alpha - A1 * D_alpha
        A2 = 2 * a * rng.uniform(0, 1, X.shape) - a
        C2 = 2 * rng.uniform(0, 1, X.shape)
        D_beta = np.abs(C2 * beta - X)
        X2 = beta - A2 * D_beta
        A3 = 2 * a * rng.uniform(0, 1, X.shape) - a
        C3 = 2 * rng.uniform(0, 1, X.shape)
        D_delta = np.abs(C3 * delta - X)
        X3 = delta - A3 * D_delta
        X = np.clip((X1 + X2 + X3) / 3.0, lb, ub)
        f = np.array([problem.fitness(X[i])[0] for i in range(N)])
        conv[t] = f.min() if t == 0 else min(conv[t - 1], f.min())
    best = np.argmin(f)
    return dict(X_lead=X[best], f_lead=f[best], convergence=conv)


def run_woa(problem, N=22, T_max=80, seed=0, b=1.0):
    rng = np.random.default_rng(seed)
    lb, ub = problem.lb, problem.ub
    X, f = _init_pop(problem, N, rng)
    best_i = np.argmin(f)
    X_star, f_star = X[best_i].copy(), f[best_i]
    conv = np.zeros(T_max)
    for t in range(T_max):
        a = 2 - 2 * t / max(T_max - 1, 1)
        for i in range(N):
            r = rng.uniform(0, 1)
            A = 2 * a * r - a
            C = 2 * rng.uniform(0, 1)
            p = rng.uniform(0, 1)
            if p < 0.5:
                if abs(A) < 1:
                    D = np.abs(C * X_star - X[i])
                    X[i] = X_star - A * D
                else:
                    rand_idx = rng.integers(0, N)
                    D = np.abs(C * X[rand_idx] - X[i])
                    X[i] = X[rand_idx] - A * D
            else:
                l = rng.uniform(-1, 1)
                D = np.abs(X_star - X[i])
                X[i] = D * np.exp(b * l) * np.cos(2 * np.pi * l) + X_star
            X[i] = np.clip(X[i], lb, ub)
        f = np.array([problem.fitness(X[i])[0] for i in range(N)])
        bi = np.argmin(f)
        if f[bi] < f_star:
            X_star, f_star = X[bi].copy(), f[bi]
        conv[t] = f_star
    return dict(X_lead=X_star, f_lead=f_star, convergence=conv)


def run_hho(problem, N=22, T_max=80, seed=0):
    rng = np.random.default_rng(seed)
    lb, ub = problem.lb, problem.ub
    X, f = _init_pop(problem, N, rng)
    best_i = np.argmin(f)
    X_rabbit, f_rabbit = X[best_i].copy(), f[best_i]
    conv = np.zeros(T_max)
    for t in range(T_max):
        E1 = 2 * (1 - t / T_max)
        for i in range(N):
            E0 = 2 * rng.uniform(0, 1) - 1
            E = E1 * E0
            q = rng.uniform(0, 1)
            if abs(E) >= 1:
                rand_idx = rng.integers(0, N)
                X_rand = X[rand_idx]
                r1, r2 = rng.uniform(0, 1, 2)
                if q >= 0.5:
                    X[i] = X_rand - r1 * np.abs(X_rand - 2 * r2 * X[i])
                else:
                    X[i] = (X_rabbit - X.mean(axis=0)) - r1 * (lb + rng.uniform(0, 1) * (ub - lb))
            else:
                r = rng.uniform(0, 1)
                J = 2 * (1 - rng.uniform(0, 1))
                if r >= 0.5 and abs(E) >= 0.5:
                    X[i] = (X_rabbit - X[i]) - E * np.abs(J * X_rabbit - X[i])
                elif r >= 0.5 and abs(E) < 0.5:
                    X[i] = X_rabbit - E * np.abs(X_rabbit - X[i])
                else:
                    S = rng.uniform(0, 1, problem.K)
                    Y = X_rabbit - E * np.abs(J * X_rabbit - X[i])
                    Y = np.clip(Y, lb, ub)
                    fY, _ = problem.fitness(Y)
                    if fY < f[i]:
                        X[i] = Y
                    else:
                        Z = Y + S * (rng.normal(0, 1, problem.K))
                        Z = np.clip(Z, lb, ub)
                        fZ, _ = problem.fitness(Z)
                        if fZ < f[i]:
                            X[i] = Z
            X[i] = np.clip(X[i], lb, ub)
        f = np.array([problem.fitness(X[i])[0] for i in range(N)])
        bi = np.argmin(f)
        if f[bi] < f_rabbit:
            X_rabbit, f_rabbit = X[bi].copy(), f[bi]
        conv[t] = f_rabbit
    return dict(X_lead=X_rabbit, f_lead=f_rabbit, convergence=conv)


def run_ao(problem, N=22, T_max=80, seed=0, alpha=0.1, delta=0.1):
    rng = np.random.default_rng(seed)
    lb, ub = problem.lb, problem.ub
    X, f = _init_pop(problem, N, rng)
    best_i = np.argmin(f)
    X_best, f_best = X[best_i].copy(), f[best_i]
    conv = np.zeros(T_max)
    for t in range(T_max):
        X_mean = X.mean(axis=0)
        for i in range(N):
            branch = rng.uniform(0, 1)
            r_iter = t + 1
            if branch < 0.5:
                if rng.uniform(0, 1) < 0.5:
                    X[i] = X_best * (1 - r_iter / T_max) + (X_mean - X_best) * rng.uniform(0, 1)
                else:
                    idx = rng.integers(0, N)
                    X[i] = X_best - X[idx] * rng.uniform(0, 1) - rng.uniform(0, 1) * (ub - lb) * 0.01
            else:
                if rng.uniform(0, 1) < 0.5:
                    QF = r_iter ** ((2 * rng.uniform(0, 1) - 1) / (1 - T_max) ** 2)
                    G1 = 2 * rng.uniform(0, 1) - 1
                    G2 = 2 * (1 - r_iter / T_max)
                    X[i] = QF * X_best - G1 * X[i] * rng.uniform(0, 1) - G2 * (ub - lb) * 0.01 * rng.uniform(0, 1)
                else:
                    X[i] = X_best - alpha * (ub - lb) * rng.uniform(0, 1) - delta * (X_best - X[i])
            X[i] = np.clip(X[i], lb, ub)
        f = np.array([problem.fitness(X[i])[0] for i in range(N)])
        bi = np.argmin(f)
        if f[bi] < f_best:
            X_best, f_best = X[bi].copy(), f[bi]
        conv[t] = f_best
    return dict(X_lead=X_best, f_lead=f_best, convergence=conv)


def run_sma(problem, N=22, T_max=80, seed=0, z=0.03):
    rng = np.random.default_rng(seed)
    lb, ub = problem.lb, problem.ub
    X, f = _init_pop(problem, N, rng)
    best_i = np.argmin(f)
    X_best, f_best = X[best_i].copy(), f[best_i]
    conv = np.zeros(T_max)
    for t in range(T_max):
        order = np.argsort(f)
        f_sorted = f[order]
        f_best_t, f_worst_t = f_sorted[0], f_sorted[-1]
        W = np.zeros((N, problem.K))
        for rank, idx in enumerate(order):
            if rank < N / 2:
                val = 1 + rng.uniform(0, 1) * np.log10((f_best_t - f[idx]) / (f_best_t - f_worst_t + 1e-12) + 1)
            else:
                val = 1 - rng.uniform(0, 1) * np.log10((f_best_t - f[idx]) / (f_best_t - f_worst_t + 1e-12) + 1)
            W[idx, :] = val
        a = np.arctanh(np.clip(-(t / T_max) + 1, -0.999999, 0.999999))
        b_ = 1 - t / T_max
        for i in range(N):
            if rng.uniform(0, 1) < z:
                X[i] = rng.uniform(lb, ub)
            else:
                p = np.tanh(abs(f[i] - f_best))
                vb = rng.uniform(-a, a, problem.K)
                vc = rng.uniform(-b_, b_, problem.K)
                r = rng.uniform(0, 1)
                if r < p:
                    idx1, idx2 = rng.integers(0, N, 2)
                    X[i] = X_best + vb * (W[i] * X[idx1] - X[idx2])
                else:
                    X[i] = vc * X[i]
            X[i] = np.clip(X[i], lb, ub)
        f = np.array([problem.fitness(X[i])[0] for i in range(N)])
        bi = np.argmin(f)
        if f[bi] < f_best:
            X_best, f_best = X[bi].copy(), f[bi]
        conv[t] = f_best
    return dict(X_lead=X_best, f_lead=f_best, convergence=conv)


BASELINES = dict(PSO=run_pso, GWO=run_gwo, WOA=run_woa, HHO=run_hho, AO=run_ao, SMA=run_sma)
