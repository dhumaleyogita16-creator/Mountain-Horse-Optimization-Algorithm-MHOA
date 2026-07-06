# Mountain Horse Optimization Algorithm (MHOA) -- Revision 2 Code

This repository reproduces every number and figure in
`MHOA_manuscript_v2.docx`. Nothing in the manuscript is fabricated; every
table, statistic, and figure is generated directly from the JSON files
in `results/`, which are themselves generated directly by the `run_*.py`
scripts below.

## IMPORTANT: real DEM data

This code was developed and run in a sandboxed environment with **no
outbound internet access**. All four terrains (`western_ghats`,
`himalayas`, `alps`, `rockies`) are therefore calibrated *synthetic*
surfaces (see `terrain/terrain_gen.py`), not real DEM extracts. To use a
genuine DEM instead:

```python
from terrain.terrain_gen import Terrain
t = Terrain("western_ghats", real_dem_path="/path/to/your_dem.tif")
```

No other code changes are required anywhere in the pipeline.

## Reproducing everything

```bash
pip install -r requirements.txt

# 1. Main 4-region x 2-pair x 9-algorithm comparison (8 seeds each)
N_SEEDS=8 python3 run_main_comparison.py

# 2. Ablation study (7 operators x 4 regions x 10 seeds)
N_SEEDS_ABL=10 python3 run_ablation.py

# 3. Parameter sensitivity (7 one-at-a-time sweeps + population x c1 heatmap)
N_SEEDS_SENS=6 python3 run_sensitivity.py
N_SEEDS_SENS=5 DO_GRID=1 python3 run_sensitivity.py

# 4. Scalability (runtime vs grid size / population)
python3 run_scalability.py

# 5. Statistics (Wilcoxon, Friedman, Bonferroni, Nemenyi, effect sizes, CIs)
python3 run_statistics.py

# 6. All 10 figures at 600 dpi
python3 visualization.py
```

All `run_*.py` scripts (except `run_scalability.py` and
`run_statistics.py`) are resumable: they check `results/*.json` for
already-completed work and skip it, so a long run interrupted partway
through can simply be re-invoked.

## Repository structure

```
terrain/terrain_gen.py      four-region terrain generator + real-DEM loader
algorithms/path_encoding.py control-point encoding, spline reconstruction, fitness (Eq. 4-5)
algorithms/mhoa.py           MHOA (Algorithm 1) with per-operator ablation flags
algorithms/baselines.py      PSO, GWO, WOA, HHO, AO, SMA (original published equations)
algorithms/graph_planners.py A*, Dijkstra, RRT*
run_main_comparison.py       multi-scenario, multi-pair comparison (resumable, chunkable via INSTANCES env var)
run_ablation.py              ablation study (resumable via REGION env var)
run_sensitivity.py           parameter sweeps + heatmap (resumable via SWEEP env var)
run_scalability.py           runtime vs. grid size / population size
run_statistics.py            full statistical battery -> results/statistics.json
visualization.py             all 10 figures -> figures/*.png (600 dpi)
results/*.json               raw experimental output (source of truth for every number in the manuscript)
figures/*.png                all figures referenced in the manuscript
orig_media/                  figures carried over unchanged from the original submission (representative single-instance path overlay & 3D terrain views)
MHOA_manuscript_v2.docx      the revised manuscript
```

## Known limitation surfaced by this revision

The ablation study (Section 9.6 of the manuscript) shows that the
terrain-memory operator is a mathematical no-op under MHOA's exact
greedy-replacement rule (the personal-best position is always identical
to the current position). This is disclosed transparently in the
manuscript rather than fixed silently; see Section 11 for the proposed
correction, which was intentionally *not* applied here so that the
ablation/sensitivity results describe the algorithm exactly as it
appears in Section 5-6 of the manuscript.
