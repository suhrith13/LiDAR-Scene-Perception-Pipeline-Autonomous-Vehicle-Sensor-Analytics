"""
nuScenes LiDAR Pipeline — 3D Point Cloud Visualization
Renders ground vs. non-ground points and cluster bounding boxes.
Uses matplotlib for static output (no Open3D dependency required).
Optionally uses Open3D for interactive 3D view if installed.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import json
import argparse
import os
from pathlib import Path

from lidar_pipeline import (
    load_point_cloud, range_filter, voxel_downsample,
    ransac_ground_removal, euclidean_cluster, build_cluster_objects
)


# -------------------------------------------------------------------
# Matplotlib 3D visualizer (no extra deps)
# -------------------------------------------------------------------

def draw_3d_bbox(ax, bbox_min, bbox_max, color="cyan", alpha=0.15, linewidth=1.2):
    """Draw a 3D bounding box given min/max corners."""
    x0, y0, z0 = bbox_min
    x1, y1, z1 = bbox_max
    corners = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ])
    edges = [
        [0,1],[1,2],[2,3],[3,0],  # bottom
        [4,5],[5,6],[6,7],[7,4],  # top
        [0,4],[1,5],[2,6],[3,7],  # verticals
    ]
    for e in edges:
        ax.plot3D(*corners[e].T, color=color, linewidth=linewidth, alpha=0.9)


def visualize_frame_matplotlib(bin_path: str, output_path: str = None,
                                dataset: str = "nuscenes", max_points: int = 15000):
    """
    Static 3D visualization of one LiDAR frame:
    - Gray: ground points
    - Green: above-ground points
    - Cyan boxes: cluster bounding boxes
    """
    points_raw = load_point_cloud(bin_path, dataset=dataset)
    points = range_filter(points_raw)
    points = voxel_downsample(points, voxel_size=0.2)
    above_ground, ground_pts, plane = ransac_ground_removal(points)
    cluster_list = euclidean_cluster(above_ground)
    clusters = build_cluster_objects(cluster_list, frame_id=0)

    # Subsample for matplotlib performance
    def subsample(pts, n):
        if len(pts) > n:
            idx = np.random.choice(len(pts), n, replace=False)
            return pts[idx]
        return pts

    ground_sub = subsample(ground_pts, max_points // 2)
    above_sub = subsample(above_ground, max_points // 2)

    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    if len(ground_sub) > 0:
        ax.scatter(ground_sub[:, 0], ground_sub[:, 1], ground_sub[:, 2],
                   c="gray", s=0.3, alpha=0.3, label="Ground")

    if len(above_sub) > 0:
        z_vals = above_sub[:, 2]
        z_norm = (z_vals - z_vals.min()) / (np.ptp(z_vals) + 1e-6)
        ax.scatter(above_sub[:, 0], above_sub[:, 1], above_sub[:, 2],
                   c=z_norm, cmap="YlOrRd", s=0.8, alpha=0.6)

    colors = plt.cm.Set2(np.linspace(0, 1, max(len(clusters), 1)))
    for i, c in enumerate(clusters):
        draw_3d_bbox(ax, c.bbox_min, c.bbox_max, color=colors[i % len(colors)], linewidth=1.0)
        ax.text(c.centroid[0], c.centroid[1], c.centroid[2] + 0.3,
                f"C{c.cluster_id}", color="white", fontsize=5, ha="center")

    ax.set_xlabel("X (m)", color="white", fontsize=9)
    ax.set_ylabel("Y (m)", color="white", fontsize=9)
    ax.set_zlabel("Z (m)", color="white", fontsize=9)
    ax.tick_params(colors="white", labelsize=7)
    ax.set_title(f"LiDAR Frame — {len(clusters)} clusters detected",
                 color="white", fontsize=12, pad=12)

    info = f"Raw: {len(points_raw):,}pt  |  Ground: {len(ground_pts):,}  |  Above: {len(above_ground):,}  |  Clusters: {len(clusters)}"
    fig.text(0.5, 0.02, info, ha="center", color="lightgray", fontsize=9)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
        print(f"Saved: {output_path}")
    else:
        plt.show()
    plt.close()


def visualize_birdseye(bin_path: str, output_path: str = None, dataset: str = "nuscenes"):
    """
    Bird's-eye view (top-down) of one LiDAR frame.
    Color-coded by height (Z value).
    """
    points_raw = load_point_cloud(bin_path, dataset=dataset)
    points = range_filter(points_raw)
    points = voxel_downsample(points, voxel_size=0.1)
    above_ground, ground_pts, _ = ransac_ground_removal(points)
    clusters = build_cluster_objects(euclidean_cluster(above_ground), frame_id=0)

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    if len(points) > 0:
        z_norm = (points[:, 2] - points[:, 2].min()) / (np.ptp(points[:, 2]) + 1e-6)
        ax.scatter(points[:, 0], points[:, 1], c=z_norm, cmap="plasma", s=0.4, alpha=0.5)

    colors = plt.cm.Set2(np.linspace(0, 1, max(len(clusters), 1)))
    for i, c in enumerate(clusters):
        rect = plt.Rectangle(
            (c.bbox_min[0], c.bbox_min[1]),
            c.dimensions[0], c.dimensions[1],
            linewidth=1.5, edgecolor=colors[i % len(colors)],
            facecolor="none", alpha=0.9
        )
        ax.add_patch(rect)
        ax.text(c.centroid[0], c.centroid[1], f"C{c.cluster_id}",
                color="white", fontsize=6, ha="center", va="center")

    # Ego vehicle marker
    ax.scatter([0], [0], c="red", s=80, zorder=10, marker="*", label="Ego vehicle")
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.set_xlabel("X (m)", color="white")
    ax.set_ylabel("Y (m)", color="white")
    ax.tick_params(colors="white")
    ax.set_title(f"Bird's-Eye View — {len(clusters)} clusters", color="white", fontsize=13)
    ax.legend(fontsize=9, facecolor="#0d1117", labelcolor="white")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
        print(f"Saved: {output_path}")
    else:
        plt.show()
    plt.close()


# -------------------------------------------------------------------
# Open3D interactive viewer (optional)
# -------------------------------------------------------------------

def visualize_open3d(bin_path: str, dataset: str = "nuscenes"):
    """
    Interactive 3D viewer using Open3D (if installed).
    Color-codes ground (gray), above-ground (green→red by height), clusters (random).
    """
    try:
        import open3d as o3d
    except ImportError:
        print("Open3D not installed. Install with: pip install open3d")
        print("Falling back to matplotlib visualization.")
        visualize_frame_matplotlib(bin_path)
        return

    points_raw = load_point_cloud(bin_path, dataset=dataset)
    points = range_filter(points_raw)
    points = voxel_downsample(points, voxel_size=0.15)
    above_ground, ground_pts, _ = ransac_ground_removal(points)
    clusters = build_cluster_objects(euclidean_cluster(above_ground), frame_id=0)

    geometries = []

    # Ground cloud (gray)
    if len(ground_pts) > 0:
        pcd_ground = o3d.geometry.PointCloud()
        pcd_ground.points = o3d.utility.Vector3dVector(ground_pts)
        pcd_ground.paint_uniform_color([0.5, 0.5, 0.5])
        geometries.append(pcd_ground)

    # Above-ground cloud (height-colored)
    if len(above_ground) > 0:
        pcd_above = o3d.geometry.PointCloud()
        pcd_above.points = o3d.utility.Vector3dVector(above_ground)
        z = above_ground[:, 2]
        z_norm = (z - z.min()) / (np.ptp(z) + 1e-6)
        colors = plt.cm.YlOrRd(z_norm)[:, :3]
        pcd_above.colors = o3d.utility.Vector3dVector(colors)
        geometries.append(pcd_above)

    # Cluster bounding boxes
    cmap = plt.cm.Set2(np.linspace(0, 1, max(len(clusters), 1)))
    for i, c in enumerate(clusters):
        center = c.centroid.tolist()
        extent = c.dimensions.tolist()
        bbox = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=c.bbox_min, max_bound=c.bbox_max
        )
        bbox.color = cmap[i % len(cmap)][:3]
        geometries.append(bbox)

    # Coordinate frame at ego
    coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0)
    geometries.append(coord)

    o3d.visualization.draw_geometries(
        geometries,
        window_name="LiDAR Point Cloud — RANSAC + Euclidean Clustering",
        width=1280, height=720
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LiDAR Frame Visualization")
    parser.add_argument("--bin_path", required=True, help="Path to a .bin LiDAR file")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--dataset", default="nuscenes", choices=["nuscenes", "kitti"])
    parser.add_argument("--mode", default="matplotlib",
                        choices=["matplotlib", "birdseye", "open3d"],
                        help="Visualization mode")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    stem = Path(args.bin_path).stem

    if args.mode == "open3d":
        visualize_open3d(args.bin_path, dataset=args.dataset)
    elif args.mode == "birdseye":
        visualize_birdseye(args.bin_path,
                           output_path=os.path.join(args.output_dir, f"{stem}_birdseye.png"),
                           dataset=args.dataset)
    else:
        visualize_frame_matplotlib(args.bin_path,
                                   output_path=os.path.join(args.output_dir, f"{stem}_3d.png"),
                                   dataset=args.dataset)
