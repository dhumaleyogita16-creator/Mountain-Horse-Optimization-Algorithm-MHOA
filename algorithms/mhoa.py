"""
mhoa.py -- Mountain Horse Optimization Algorithm (manuscript Section 5 / Algorithm 1).

`ablate` disables one behavioural operator at a time for the ablation study
(Part 5 of the requested revision):
  None                -> full MHOA
  'climbing'           -> C_i removed (no leader attraction)
  'herd_cooperation'   -> H_i removed (no centroid attraction)
  'terrain_memory'     -> M_i removed (no risk-memory repulsion)
  'adaptive_exploration'-> E_i removed (no exploration term)
  'safe_descent'       -> safe-descent damping (eta) disabled
  'energy_conservation'-> energy state frozen at 1.0 (no depletion/replenishment,
                          exploration no longer fatigue-scaled)
  'stability'          -> stability factor sigma_i forced to 1.0 (no roughness damping)
"""
import numpy as np


def run_mhoa(problem, N=22, T_max=80, seed=0, ablate=None,
             c1_min=0.4, c1_max=2.2, c2=1.6, c3_min=0.15, c3_max=1.4,
             gamma=0.85, lambda_m=0.6, kappa=0.03, eta=0.55, eps=1e-9):
    rng = np.random.default_rng(seed)
    lb, ub = problem.lb, problem.ub
    K = problem.K
    X = rng.uniform(lb, ub, size=(N, K))
    f = np.array([problem.fitness(X[i])[0] for i in range(N)])
    m = np.zeros(N)
    e = np.ones(N)
    P = X.copy()
    fP = f.copy()
    lead_idx = np.argmin(f)
    X_lead = X[lead_idx].copy()
    f_lead = f[lead_idx]
    convergence = np.zeros(T_max)

    for t in range(T_max):
        c1 = c1_min + (c1_max - c1_min) * t / max(T_max - 1, 1)
        c3 = c3_max - (c3_max - c3_min) * t / max(T_max - 1, 1)
        mean_e = np.mean(e) if ablate != 'energy_conservation' else 1.0
        c3_eff = c3 * (0.4 + 0.6 * mean_e)
        X_bar = X.mean(axis=0)

        for i in range(N):
            if ablate == 'stability':
                sigma_i = 1.0
            else:
                delta = rng.normal(0, 0.02 * (ub - lb))
                probe = np.clip(X[i] + delta, lb, ub)
                f_probe, _ = problem.fitness(probe)
                rho_i = abs(f_probe - f[i]) / (abs(f[i]) + eps)
                sigma_i = 1.0 / (1 + 8 * rho_i)

            if ablate == 'climbing':
                C_i = np.zeros(K)
            else:
                r1 = rng.uniform(0, 1)
                C_i = c1 * r1 * (X_lead - X[i])

            if ablate == 'herd_cooperation':
                H_i = np.zeros(K)
            else:
                r2 = rng.uniform(0, 1)
                H_i = c2 * r2 * (X_bar - X[i])

            if ablate == 'terrain_memory':
                M_i = np.zeros(K)
            else:
                diff = X[i] - P[i]
                M_i = -lambda_m * m[i] * diff / (np.linalg.norm(diff) + eps)

            if ablate == 'adaptive_exploration':
                E_i = np.zeros(K)
            else:
                u_vec = rng.uniform(-1, 1, size=K)
                e_i_eff = 1.0 if ablate == 'energy_conservation' else e[i]
                E_i = c3_eff * u_vec * (ub - lb) * e_i_eff

            dX = sigma_i * (C_i + H_i + M_i) + E_i

            if ablate != 'safe_descent' and f[i] < np.median(f):
                dX = eta * dX

            X_new = np.clip(X[i] + dX, lb, ub)
            f_new, m_new = problem.fitness(X_new)
            risk_new = m_new['risk']

            travel = np.linalg.norm(dX) / (np.linalg.norm(ub - lb) + eps)
            if ablate != 'energy_conservation':
                e[i] = max(0.05, e[i] - kappa * travel * (1 + risk_new))
            m[i] = gamma * m[i] + (1 - gamma) * risk_new

            if f_new < f[i]:
                X[i] = X_new
                f[i] = f_new
            elif ablate != 'energy_conservation' and rng.random() < 0.05:
                e[i] = min(1.0, e[i] + 0.25)

            if f[i] < fP[i]:
                P[i] = X[i]
                fP[i] = f[i]

        best_i = np.argmin(f)
        if f[best_i] < f_lead:
            X_lead = X[best_i].copy()
            f_lead = f[best_i]
        convergence[t] = f_lead

    return dict(X_lead=X_lead, f_lead=f_lead, convergence=convergence)
