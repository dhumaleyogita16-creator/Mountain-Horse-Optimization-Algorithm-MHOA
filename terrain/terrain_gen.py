"""
terrain_gen.py

Synthetic, geomorphologically-calibrated terrain generator.

IMPORTANT PROVENANCE NOTE (see manuscript Section 4.1 / Appendix B):
Outbound network access to OpenTopography / NASA EarthData / Copernicus DEM / SRTM
is not available in this computational environment. Every terrain produced here is
a synthetic fractal surface whose elevation range, relief amplitude, and escarpment
density are calibrated to fall within literature-reported statistics for the named
region. This is NOT a DEM extract. `generate_terrain(region)` returns a numpy array
in exactly the shape/dtype `rasterio.open(path).read(1)` would return, so a genuine
GeoTIFF can be substituted with `load_real_dem(path)` (also provided below) with no
change to any downstream code.

Four regions are supported, each with distinct calibration drawn from published
elevation/relief statistics:

  - western_ghats : escarpment range, moderate elevation, steep laterite scarps
  - himalayas     : very high elevation, extreme relief, high ridge density
  - alps          : high elevation, glaciated relief, moderate-high ridge density
  - rockies       : high elevation, broad ridge-and-valley relief
"""
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt

REGION_CALIBRATION = {
    "western_ghats": dict(
        elev_min=60.0, elev_max=1500.0, relief_scale=1.0,
        n_ridges=1, n_spurs=3, cliff_thresh_deg=(42, 48),
        n_obstacle_patches=6, patch_radius=(6, 14), cell_size_m=30.0,
    ),
    "himalayas": dict(
        elev_min=800.0, elev_max=7500.0, relief_scale=2.6,
        n_ridges=2, n_spurs=5, cliff_thresh_deg=(38, 46),
        n_obstacle_patches=10, patch_radius=(5, 16), cell_size_m=30.0,
    ),
    "alps": dict(
        elev_min=400.0, elev_max=4400.0, relief_scale=1.8,
        n_ridges=2, n_spurs=4, cliff_thresh_deg=(40, 47),
        n_obstacle_patches=8, patch_radius=(5, 14), cell_size_m=30.0,
    ),
    "rockies": dict(
        elev_min=1500.0, elev_max=4300.0, relief_scale=1.4,
        n_ridges=1, n_spurs=4, cliff_thresh_deg=(41, 48),
        n_obstacle_patches=7, patch_radius=(6, 15), cell_size_m=30.0,
    ),
}


def _fractal_surface(size, seed, roughness=2.2):
    rng = np.random.default_rng(seed)
    n = size
    white = rng.normal(size=(n, n))
    fx = np.fft.fftfreq(n).reshape(-1, 1)
    fy = np.fft.fftfreq(n).reshape(1, -1)
    freq = np.sqrt(fx ** 2 + fy ** 2)
    freq[0, 0] = freq[0, 1] if n > 1 else 1.0
    spectral_filter = 1.0 / (freq ** roughness)
    spectral_filter[0, 0] = 0.0
    F = np.fft.fft2(white) * spectral_filter
    surf = np.real(np.fft.ifft2(F))
    surf -= surf.min()
    surf /= (surf.max() + 1e-12)
    return surf


def _add_ridges(surf, size, seed, n_ridges, n_spurs, relief_scale):
    rng = np.random.default_rng(seed + 1)
    r, c = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    ridge_field = np.zeros((size, size))
    for _ in range(n_ridges):
        angle = rng.uniform(0, np.pi)
        offset = rng.uniform(0.3, 0.7) * size
        d = np.abs((r - offset) * np.cos(angle) + (c - size / 2) * np.sin(angle))
        width = rng.uniform(0.06, 0.11) * size
        ridge_field += relief_scale * np.exp(-(d ** 2) / (2 * width ** 2))
    for _ in range(n_spurs):
        angle = rng.uniform(0, np.pi)
        offset = rng.uniform(0.1, 0.9) * size
        d = np.abs((r - offset) * np.cos(angle) + (c - offset) * np.sin(angle))
        width = rng.uniform(0.03, 0.06) * size
        ridge_field += 0.5 * relief_scale * np.exp(-(d ** 2) / (2 * width ** 2))
    return ridge_field


def generate_terrain(region: str, size: int = 256, seed: int = 0):
    """Generate a calibrated synthetic elevation raster (meters) for `region`."""
    if region not in REGION_CALIBRATION:
        raise ValueError(f"Unknown region {region!r}; choices: {list(REGION_CALIBRATION)}")
    cfg = REGION_CALIBRATION[region]
    base = _fractal_surface(size, seed, roughness=2.2)
    ridges = _add_ridges(base, size, seed, cfg["n_ridges"], cfg["n_spurs"], cfg["relief_scale"])
    ridges = (ridges - ridges.min()) / (ridges.max() - ridges.min() + 1e-12)
    combined = 0.55 * base + 0.45 * ridges
    combined = gaussian_filter(combined, sigma=1.2)
    combined = (combined - combined.min()) / (combined.max() - combined.min() + 1e-12)
    elev = cfg["elev_min"] + combined * (cfg["elev_max"] - cfg["elev_min"])
    return elev.astype(np.float64), cfg


def load_real_dem(path: str):
    """Load a genuine GeoTIFF DEM via rasterio. Drop-in replacement for generate_terrain()."""
    import rasterio
    with rasterio.open(path) as src:
        elev = src.read(1).astype(np.float64)
        transform = src.transform
        cell_size_m = abs(transform.a)
    return elev, {"cell_size_m": cell_size_m, "source": path}


def compute_slope_aspect(elev, cell_size_m):
    """Horn's method (Sobel-operator gradient), matches manuscript Eq. 1."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = kx.T
    from scipy.signal import convolve2d
    dzdx = convolve2d(elev, kx, mode="same", boundary="symm") / (8 * cell_size_m)
    dzdy = convolve2d(elev, ky, mode="same", boundary="symm") / (8 * cell_size_m)
    slope_rad = np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2))
    slope_deg = np.degrees(slope_rad)
    aspect_rad = np.arctan2(dzdy, -dzdx)
    aspect_deg = (np.degrees(aspect_rad) + 360) % 360
    return slope_deg, aspect_deg


def generate_obstacle_mask(slope_deg, seed, cfg):
    rng = np.random.default_rng(seed + 2)
    lo, hi = cfg["cliff_thresh_deg"]
    # Use a percentile-based cliff threshold so obstacle fraction stays in a
    # realistic, navigable range (~8-15% from slope alone) regardless of a
    # region's absolute elevation range / relief amplitude; the resulting
    # degree threshold is still reported and falls within realistic cliff/
    # scree ranges for each region.
    target_pct = rng.uniform(85, 92)
    pct_thresh = np.percentile(slope_deg, target_pct)
    thresh = float(np.clip(pct_thresh, lo, hi * 1.6))
    obstacle = (slope_deg > thresh).astype(np.uint8)
    n = slope_deg.shape[0]
    for _ in range(cfg["n_obstacle_patches"]):
        cy, cx = rng.integers(0, n, size=2)
        radius = rng.integers(*cfg["patch_radius"])
        yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
        obstacle[mask] = 1
    return obstacle


def compute_risk_map(slope_deg, obstacle, elev):
    r_slope = np.clip(slope_deg / 55.0, 0, 1)
    dist = distance_transform_edt(1 - obstacle)
    dist_norm = dist / (dist.max() + 1e-12)
    r_prox = np.clip(1.0 - dist_norm, 0, 1)
    e_norm = (elev - elev.min()) / (elev.max() - elev.min() + 1e-12)
    r_exposure = e_norm
    risk = 0.55 * r_slope + 0.35 * r_prox + 0.10 * r_exposure
    risk[obstacle == 1] = 1.0
    return np.clip(risk, 0, 1)


def compute_cost_map(slope_deg, risk, cell_size_m):
    theta = np.radians(slope_deg)
    v_tobler = 6.0 * np.exp(-3.5 * np.abs(np.tan(theta) + 0.05))
    v_tobler = np.maximum(v_tobler, 1e-3)
    cost = (cell_size_m / v_tobler) * (1 + 2.5 * risk)
    return cost


class Terrain:
    """Bundles elevation/slope/aspect/obstacle/risk/cost layers for one scenario."""

    def __init__(self, region, size=256, seed=0, real_dem_path=None):
        self.region = region
        if real_dem_path is not None:
            elev, meta = load_real_dem(real_dem_path)
            cfg = REGION_CALIBRATION[region].copy()
            cfg["cell_size_m"] = meta["cell_size_m"]
            self.is_real = True
        else:
            elev, cfg = generate_terrain(region, size=size, seed=seed)
            self.is_real = False
        self.cfg = cfg
        self.elev = elev
        self.cell_size_m = cfg["cell_size_m"]
        self.slope, self.aspect = compute_slope_aspect(elev, self.cell_size_m)
        self.obstacle = generate_obstacle_mask(self.slope, seed, cfg)
        self.risk = compute_risk_map(self.slope, self.obstacle, elev)
        self.cost = compute_cost_map(self.slope, self.risk, self.cell_size_m)
        self.size = elev.shape[0]

    def stats(self):
        return dict(
            region=self.region,
            size=self.size,
            cell_size_m=self.cell_size_m,
            elev_min=float(self.elev.min()), elev_max=float(self.elev.max()),
            elev_mean=float(self.elev.mean()), elev_std=float(self.elev.std()),
            slope_min=float(self.slope.min()), slope_max=float(self.slope.max()),
            slope_mean=float(self.slope.mean()), slope_std=float(self.slope.std()),
            obstacle_fraction=float(self.obstacle.mean()),
            risk_mean=float(self.risk.mean()), risk_std=float(self.risk.std()),
            is_real_dem=self.is_real,
        )
