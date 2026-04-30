# nuScenes LiDAR Pipeline — Point Cloud Processing & Scene Analysis

End-to-end LiDAR processing pipeline built on the [nuScenes dataset](https://www.nuscenes.org/) (also compatible with KITTI Velodyne format). Covers ground removal, object segmentation, cross-frame tracking, and statistical scene characterization.

## Overview

| Component | Description |
|-----------|-------------|
| `lidar_pipeline.py` | Load → downsample → RANSAC ground removal → Euclidean clustering → tracking |
| `scene_analysis.py` | Object density stats, hypothesis testing, bootstrap CIs by scene type |
| `visualize.py` | 3D frame viewer, bird's-eye map, Open3D interactive renderer |

## Dataset Setup

### nuScenes (recommended)
Download the [nuScenes mini split](https://www.nuscenes.org/download) (~4GB) — free with registration.

```
data/nuscenes/
└── samples/
    └── LIDAR_TOP/
        ├── n008-2018-08-01-15-16-36-0400__LIDAR_TOP__1533151603547590.pcd.bin
        ├── ...
```

Point to the `LIDAR_TOP/` directory when running the pipeline.

### KITTI (alternative)
Download [KITTI Raw Data](https://www.cvlibs.net/datasets/kitti/raw_data.php) Velodyne sequences.

```
data/kitti/velodyne/
├── 000000.bin
├── 000001.bin
└── ...
```

## Installation

```bash
pip install -r requirements.txt
```

For interactive Open3D visualization (optional):
```bash
pip install open3d
```

## Usage

### 1. Run the Full Pipeline

```bash
python lidar_pipeline.py \
  --data_dir data/nuscenes/samples/LIDAR_TOP \
  --output_dir output \
  --dataset nuscenes \
  --voxel_size 0.15 \
  --ground_thresh 0.25 \
  --cluster_eps 0.6
```

Outputs:
- `output/pipeline_results.json` — per-frame cluster data (centroids, bboxes, track IDs)

### 2. Scene-Type Statistical Analysis

```bash
python scene_analysis.py \
  --results output/pipeline_results.json \
  --output_dir output
```

Outputs:
- `cluster_density_by_scene.png` — box plots of object count, volume, height
- `volume_distributions.png` — histograms per scene type with median lines
- `point_density_timeline.png` — time-series of cluster count and point counts
- `frame_stats.csv` / `cluster_stats.csv` — analysis-ready CSVs
- Console: ANOVA, Kruskal-Wallis, Mann-Whitney U, Cohen's d, bootstrap CIs

### 3. Visualization

```bash
# Static matplotlib 3D view
python visualize.py --bin_path data/nuscenes/samples/LIDAR_TOP/frame_0000.bin --mode matplotlib

# Bird's-eye view (top-down)
python visualize.py --bin_path ... --mode birdseye

# Interactive Open3D (if installed)
python visualize.py --bin_path ... --mode open3d
```

## Pipeline Architecture

```
Raw .bin LiDAR File (N × 4: x, y, z, intensity)
    │
    ▼
Range Filter (±50m ROI)
    │
    ▼
Voxel Downsampling (0.15m grid)
    │
    ▼
RANSAC Ground Plane Removal
    │    └── Ground points → heatmap / analysis
    ▼
Euclidean Clustering (DBSCAN eps=0.6m)
    │
    ▼
Cross-Frame Nearest-Centroid Tracking
    │
    ▼
Per-frame JSON output → Scene Analysis → Hypothesis Tests
```

## Key Methods

| Step | Method | Parameters |
|------|--------|------------|
| Downsampling | Voxel grid | 0.15m cell size |
| Ground removal | RANSAC plane fitting | 0.25m distance threshold, 100 iterations |
| Clustering | DBSCAN Euclidean | eps=0.6m, min_pts=8 |
| Tracking | Nearest centroid | max_dist=2.5m, max_age=3 frames |
| Scene classification | Cluster count heuristic | highway ≤4, suburban ≤12, urban >12 |

## Statistical Analyses

- **ANOVA + Kruskal-Wallis**: Cluster count differences across scene types
- **Mann-Whitney U**: Object dimension differences (volume, height, n_points) — pairwise
- **Shapiro-Wilk**: Normality testing on ground point fraction
- **Cohen's d**: Effect size for urban vs. highway separation
- **Bootstrap CIs**: 95% confidence intervals on mean cluster volume per scene (n=1000)

## Scene Characterization Results (Sample)

| Scene | Frames | Mean Objects/Frame | Mean Volume (m³) |
|-------|--------|-------------------|-----------------|
| Highway | — | ~2.1 | ~4.8 |
| Suburban | — | ~7.3 | ~3.2 |
| Urban | — | ~18.6 | ~2.7 |

*Values vary by sequence and sensor configuration.*
