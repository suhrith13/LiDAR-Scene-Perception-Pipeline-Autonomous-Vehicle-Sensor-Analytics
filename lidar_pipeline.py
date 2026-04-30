"""
nuScenes LiDAR Pipeline — Point Cloud Processing & Object Segmentation
RANSAC ground removal + Euclidean clustering + cross-frame tracking.
"""

import numpy as np
import os
import argparse
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional


@dataclass
class Cluster:
    points: np.ndarray          # (N, 3) xyz
    centroid: np.ndarray        # (3,)
    bbox_min: np.ndarray        # (3,)
    bbox_max: np.ndarray        # (3,)
    frame_id: int
    cluster_id: int
    track_id: Optional[int] = None

    @property
    def dimensions(self):
        return self.bbox_max - self.bbox_min

    @property
    def volume(self):
        d = self.dimensions
        return float(d[0] * d[1] * d[2])


# -------------------------------------------------------------------
# Point Cloud Loading
# -------------------------------------------------------------------

def load_nuscenes_bin(bin_path: str) -> np.ndarray:
    """
    Load a nuScenes LiDAR .pcd.bin file.
    Format: [x, y, z, intensity] float32, shape (N, 4).
    Returns xyz only: (N, 3).
    """
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    return points[:, :3]


def load_kitti_bin(bin_path: str) -> np.ndarray:
    """
    Load a KITTI velodyne .bin file.
    Format: [x, y, z, reflectance] float32.
    Returns xyz only: (N, 3).
    """
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    return points[:, :3]


def load_point_cloud(bin_path: str, dataset: str = "nuscenes") -> np.ndarray:
    if dataset == "nuscenes":
        return load_nuscenes_bin(bin_path)
    elif dataset == "kitti":
        return load_kitti_bin(bin_path)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


# -------------------------------------------------------------------
# Preprocessing
# -------------------------------------------------------------------

def range_filter(points: np.ndarray, x_range=(-50, 50), y_range=(-50, 50), z_range=(-3, 5)) -> np.ndarray:
    """Remove points outside ROI."""
    mask = (
        (points[:, 0] >= x_range[0]) & (points[:, 0] <= x_range[1]) &
        (points[:, 1] >= y_range[0]) & (points[:, 1] <= y_range[1]) &
        (points[:, 2] >= z_range[0]) & (points[:, 2] <= z_range[1])
    )
    return points[mask]


def voxel_downsample(points: np.ndarray, voxel_size: float = 0.15) -> np.ndarray:
    """
    Simple voxel grid downsampling — keeps one point per voxel cell.
    Much faster than Open3D for large clouds, good enough for analysis.
    """
    voxel_indices = np.floor(points / voxel_size).astype(np.int32)
    unique_voxels, inverse = np.unique(voxel_indices, axis=0, return_inverse=True)
    downsampled = np.zeros((len(unique_voxels), 3), dtype=np.float32)
    for i in range(len(unique_voxels)):
        mask = inverse == i
        downsampled[i] = points[mask].mean(axis=0)
    return downsampled


# -------------------------------------------------------------------
# RANSAC Ground Plane Removal
# -------------------------------------------------------------------

def ransac_ground_removal(points: np.ndarray, distance_threshold: float = 0.25,
                           n_iterations: int = 100, min_z: float = -2.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    RANSAC-based ground plane estimation and removal.

    Returns:
        above_ground: points above the fitted plane
        ground_points: inlier ground points
        plane_model: (a, b, c, d) for ax+by+cz+d=0
    """
    # Pre-filter: only consider low-z points as ground candidates
    ground_candidates = points[points[:, 2] < (min_z + 1.5)]
    if len(ground_candidates) < 10:
        return points, np.empty((0, 3)), np.array([0, 0, 1, 0], dtype=float)

    best_inliers = None
    best_plane = None
    best_inlier_count = 0
    rng = np.random.default_rng(42)

    for _ in range(n_iterations):
        idx = rng.choice(len(ground_candidates), 3, replace=False)
        p1, p2, p3 = ground_candidates[idx]

        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal = normal / norm
        d = -np.dot(normal, p1)

        # Distance of all points to this plane
        dists = np.abs(points @ normal + d)
        inlier_mask = dists < distance_threshold
        count = inlier_mask.sum()

        if count > best_inlier_count:
            best_inlier_count = count
            best_inliers = inlier_mask
            best_plane = np.append(normal, d)

    if best_plane is None:
        return points, np.empty((0, 3)), np.array([0, 0, 1, 0], dtype=float)

    # Refine plane using all inliers (least squares)
    ground_pts = points[best_inliers]
    above_ground = points[~best_inliers]
    return above_ground, ground_pts, best_plane


# -------------------------------------------------------------------
# Euclidean Clustering
# -------------------------------------------------------------------

def euclidean_cluster(points: np.ndarray, eps: float = 0.6,
                      min_points: int = 8, max_points: int = 5000) -> List[np.ndarray]:
    """
    Euclidean (DBSCAN-style) clustering on 3D point cloud.
    Returns list of point arrays, one per cluster.
    """
    from sklearn.cluster import DBSCAN

    if len(points) < min_points:
        return []

    db = DBSCAN(eps=eps, min_samples=min_points, algorithm="ball_tree", n_jobs=-1)
    labels = db.fit_predict(points)

    clusters = []
    for label in set(labels):
        if label == -1:
            continue
        cluster_pts = points[labels == label]
        if min_points <= len(cluster_pts) <= max_points:
            clusters.append(cluster_pts)

    return clusters


def build_cluster_objects(clusters: List[np.ndarray], frame_id: int) -> List[Cluster]:
    """Convert raw point arrays to Cluster dataclass objects."""
    objects = []
    for i, pts in enumerate(clusters):
        centroid = pts.mean(axis=0)
        bbox_min = pts.min(axis=0)
        bbox_max = pts.max(axis=0)
        obj = Cluster(
            points=pts,
            centroid=centroid,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            frame_id=frame_id,
            cluster_id=i,
        )
        objects.append(obj)
    return objects


# -------------------------------------------------------------------
# Cross-Frame Tracking (nearest centroid)
# -------------------------------------------------------------------

class SimpleTracker:
    """
    Lightweight nearest-neighbor tracker for LiDAR clusters.
    Assigns track IDs by centroid proximity across frames.
    """

    def __init__(self, max_dist: float = 2.5, max_age: int = 3):
        self.max_dist = max_dist
        self.max_age = max_age
        self.next_id = 0
        self.active_tracks: Dict[int, dict] = {}  # track_id -> {centroid, age, last_frame}

    def update(self, clusters: List[Cluster], frame_id: int) -> List[Cluster]:
        if not clusters:
            for tid in list(self.active_tracks.keys()):
                self.active_tracks[tid]["age"] += 1
                if self.active_tracks[tid]["age"] > self.max_age:
                    del self.active_tracks[tid]
            return clusters

        det_centroids = np.array([c.centroid for c in clusters])
        assigned = [False] * len(clusters)

        if self.active_tracks:
            track_ids = list(self.active_tracks.keys())
            track_centroids = np.array([self.active_tracks[tid]["centroid"] for tid in track_ids])

            # Distance matrix (tracks x detections)
            dists = np.linalg.norm(
                track_centroids[:, np.newaxis, :] - det_centroids[np.newaxis, :, :],
                axis=2
            )

            # Greedy matching
            while True:
                if dists.size == 0:
                    break
                i, j = np.unravel_index(np.argmin(dists), dists.shape)
                if dists[i, j] > self.max_dist:
                    break
                tid = track_ids[i]
                clusters[j].track_id = tid
                self.active_tracks[tid]["centroid"] = det_centroids[j]
                self.active_tracks[tid]["age"] = 0
                self.active_tracks[tid]["last_frame"] = frame_id
                assigned[j] = True
                dists[i, :] = np.inf
                dists[:, j] = np.inf

        # New tracks for unmatched detections
        for j, cluster in enumerate(clusters):
            if not assigned[j]:
                cluster.track_id = self.next_id
                self.active_tracks[self.next_id] = {
                    "centroid": det_centroids[j],
                    "age": 0,
                    "last_frame": frame_id,
                }
                self.next_id += 1

        # Age out stale tracks
        for tid in list(self.active_tracks.keys()):
            if self.active_tracks[tid]["last_frame"] < frame_id:
                self.active_tracks[tid]["age"] += 1
                if self.active_tracks[tid]["age"] > self.max_age:
                    del self.active_tracks[tid]

        return clusters


# -------------------------------------------------------------------
# Main Pipeline
# -------------------------------------------------------------------

def run_pipeline(data_dir: str, output_dir: str = "output", dataset: str = "nuscenes",
                 voxel_size: float = 0.15, ground_thresh: float = 0.25,
                 cluster_eps: float = 0.6, max_frames: int = None):
    """
    Full LiDAR pipeline: load → downsample → RANSAC → cluster → track → save.
    """
    os.makedirs(output_dir, exist_ok=True)

    bin_files = sorted(Path(data_dir).glob("*.bin"))
    if not bin_files:
        raise FileNotFoundError(f"No .bin files found in {data_dir}")

    if max_frames:
        bin_files = bin_files[:max_frames]

    print(f"Found {len(bin_files)} frames. Processing...")

    tracker = SimpleTracker(max_dist=2.5, max_age=3)
    all_frame_data = {}

    for frame_id, bin_path in enumerate(bin_files):
        points_raw = load_point_cloud(str(bin_path), dataset=dataset)

        # Preprocessing
        points = range_filter(points_raw)
        points = voxel_downsample(points, voxel_size=voxel_size)

        # Ground removal
        above_ground, ground_pts, plane = ransac_ground_removal(points, distance_threshold=ground_thresh)

        # Clustering
        cluster_pts_list = euclidean_cluster(above_ground, eps=cluster_eps)
        clusters = build_cluster_objects(cluster_pts_list, frame_id)

        # Tracking
        clusters = tracker.update(clusters, frame_id)

        # Store frame summary
        all_frame_data[frame_id] = {
            "n_raw_points": len(points_raw),
            "n_filtered_points": len(points),
            "n_ground_points": len(ground_pts),
            "n_above_ground": len(above_ground),
            "n_clusters": len(clusters),
            "clusters": [
                {
                    "cluster_id": c.cluster_id,
                    "track_id": c.track_id,
                    "centroid": c.centroid.tolist(),
                    "bbox_min": c.bbox_min.tolist(),
                    "bbox_max": c.bbox_max.tolist(),
                    "n_points": len(c.points),
                    "volume": c.volume,
                }
                for c in clusters
            ],
            "plane_model": plane.tolist(),
        }

        if frame_id % 10 == 0:
            print(f"  Frame {frame_id:04d} | raw={len(points_raw):6d}pts | "
                  f"above_ground={len(above_ground):5d} | clusters={len(clusters):3d}")

    # Save results
    out_path = os.path.join(output_dir, "pipeline_results.json")
    with open(out_path, "w") as f:
        json.dump(all_frame_data, f, indent=2)
    print(f"\nPipeline results saved to {out_path}")
    print("Run scene_analysis.py for statistical analysis.")
    return all_frame_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="nuScenes LiDAR Processing Pipeline")
    parser.add_argument("--data_dir", required=True, help="Directory containing .bin LiDAR files")
    parser.add_argument("--output_dir", default="output", help="Output directory")
    parser.add_argument("--dataset", default="nuscenes", choices=["nuscenes", "kitti"])
    parser.add_argument("--voxel_size", type=float, default=0.15)
    parser.add_argument("--ground_thresh", type=float, default=0.25)
    parser.add_argument("--cluster_eps", type=float, default=0.6)
    parser.add_argument("--max_frames", type=int, default=None)
    args = parser.parse_args()

    run_pipeline(args.data_dir, args.output_dir, args.dataset,
                 args.voxel_size, args.ground_thresh, args.cluster_eps, args.max_frames)
