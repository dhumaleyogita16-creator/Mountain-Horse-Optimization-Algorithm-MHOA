"""
path_encoding.py -- control-point path encoding, spline reconstruction, and
the scalarized multi-objective fitness function (manuscript Eq. 4-5).
Shared by MHOA, all baselines, and used to score A*/Dijkstra/RRT* paths so
every algorithm is evaluated with one identical metric function.
"""
import numpy as np
from scipy.interpolate import CubicSpline

K_DEFAULT = 10
WEIGHTS = dict(w_L=1.0, w_E=1.0, w_R=2.0, w_S=1.0, w_T=0.5, w_C=5000.0)
M_SAMPLES_PER_SEGMENT = 6


class PathProblem:
    def __init__(self, terrain, start, goal, K=K_DEFAULT, corridor_frac=0.35):
        self.terrain = terrain
        self.s = np.array(start, dtype=np.float64)
        self.g = np.array(goal, dtype=np.float64)
        self.K = K
        u = self.g - self.s
        self.L_sg = np.linalg.norm(u) + 1e-9
        self.u_hat = u / self.L_sg
        self.v_hat = np.array([-self.u_hat[1], self.u_hat[0]])
        self.u_samples = np.linspace(0, self.L_sg, K + 2)[1:-1]
        half_width = corridor_frac * self.L_sg
        self.lb = -half_width * np.ones(K)
        self.ub = half_width * np.ones(K)
        self.M = (K + 1) * M_SAMPLES_PER_SEGMENT

    def reconstruct(self, x):
        pts = [self.s]
        for ui, vi in zip(self.u_samples, x):
            pts.append(self.s + ui * self.u_hat + vi * self.v_hat)
        pts.append(self.g)
        pts = np.array(pts)
        t = np.linspace(0, 1, len(pts))
        cs_r = CubicSpline(t, pts[:, 0])
        cs_c = CubicSpline(t, pts[:, 1])
        tt = np.linspace(0, 1, self.M)
        return np.stack([cs_r(tt), cs_c(tt)], axis=1)

    def _bilinear(self, field, r, c):
        n = field.shape[0]
        r = np.clip(r, 0, n - 1.001)
        c = np.clip(c, 0, n - 1.001)
        r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
        r1, c1 = r0 + 1, c0 + 1
        fr, fc = r - r0, c - c0
        v = (field[r0, c0] * (1 - fr) * (1 - fc) + field[r1, c0] * fr * (1 - fc)
             + field[r0, c1] * (1 - fr) * fc + field[r1, c1] * fr * fc)
        return v

    def evaluate_path_points(self, path):
        n = self.terrain.size
        r, c = path[:, 0], path[:, 1]
        out_of_bounds = (r < 0) | (r >= n) | (c < 0) | (c >= n)
        rc = np.clip(r, 0, n - 1)
        cc = np.clip(c, 0, n - 1)
        slope = self._bilinear(self.terrain.slope, rc, cc)
        risk = self._bilinear(self.terrain.risk, rc, cc)
        obstacle_val = self._bilinear(self.terrain.obstacle.astype(float), rc, cc)
        on_obstacle = obstacle_val > 0.5
        seg_vec = np.diff(path, axis=0)
        seg_len = np.linalg.norm(seg_vec, axis=1) * self.terrain.cell_size_m
        L = seg_len.sum()
        theta = np.radians(slope)
        energy = np.sum(seg_len * (1 + 2 * np.clip(np.tan(theta[:-1]), 0, 3)))
        risk_integral = np.sum(risk[:-1] * seg_len) / (L + 1e-9)
        slope_penalty = np.mean(np.clip(slope - 25.0, 0, None))
        tangents = seg_vec / (np.linalg.norm(seg_vec, axis=1, keepdims=True) + 1e-12)
        dot = np.clip(np.sum(tangents[:-1] * tangents[1:], axis=1), -1, 1)
        turning = np.mean(np.arccos(dot)) if len(dot) else 0.0
        collision_frac = np.mean(on_obstacle | out_of_bounds)
        return dict(L=L, energy=energy, risk=risk_integral, slope_pen=slope_penalty,
                    turning=turning, collision=collision_frac)

    def fitness(self, x):
        path = self.reconstruct(x)
        m = self.evaluate_path_points(path)
        w = WEIGHTS
        F = (w["w_L"] * m["L"] / self.L_sg + w["w_E"] * m["energy"] / self.L_sg
             + w["w_R"] * m["risk"] + w["w_S"] * m["slope_pen"]
             + w["w_T"] * m["turning"] + w["w_C"] * m["collision"])
        return F, m
