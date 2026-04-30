"""
nuScenes LiDAR Pipeline — Scene-Type Analysis
Statistical characterization of object density across urban/highway/residential scenes.
Hypothesis testing on cluster count and object dimensions.
"""

import numpy as np
import pandas as pd
import json
import argparse
import os
import warnings
from scipy import stats
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
warnings.filterwarnings("ignore")


# -------------------------------------------------------------------
# Scene Type Classification
# -------------------------------------------------------------------

SCENE_THRESHOLDS = {
    "highway":     {"min_clusters": 0,  "max_clusters": 4,  "min_density": 0.0},
    "suburban":    {"min_clusters": 4,  "max_clusters": 12, "min_density": 0.0},
    "urban":       {"min_clusters": 12, "max_clusters": 999, "min_density": 0.0},
}


def classify_scene(n_clusters: int, mean_speed_proxy: float = None) -> str:
    """
    Heuristic scene classification based on cluster count per frame.
    In production: would use HD map metadata or GPS annotations.
    """
    if n_clusters <= 4:
        return "highway"
    elif n_clusters <= 12:
        return "suburban"
    else:
        return "urban"


def build_frame_dataframe(pipeline_results: dict) -> pd.DataFrame:
    """Convert pipeline JSON results to a flat per-frame DataFrame."""
    rows = []
    for frame_id, data in pipeline_results.items():
        clusters = data.get("clusters", [])
        n_clusters = len(clusters)
        scene = classify_scene(n_clusters)

        volumes = [c["volume"] for c in clusters if c["volume"] > 0.01]
        heights = [c["bbox_max"][2] - c["bbox_min"][2] for c in clusters]
        widths  = [c["bbox_max"][0] - c["bbox_min"][0] for c in clusters]
        depths  = [c["bbox_max"][1] - c["bbox_min"][1] for c in clusters]
        n_points_per_cluster = [c["n_points"] for c in clusters]

        rows.append({
            "frame_id": int(frame_id),
            "scene_type": scene,
            "n_clusters": n_clusters,
            "n_raw_points": data["n_raw_points"],
            "n_ground_points": data["n_ground_points"],
            "n_above_ground": data["n_above_ground"],
            "ground_fraction": data["n_ground_points"] / max(data["n_filtered_points"], 1),
            "mean_cluster_volume": np.mean(volumes) if volumes else 0,
            "median_cluster_volume": np.median(volumes) if volumes else 0,
            "mean_cluster_height": np.mean(heights) if heights else 0,
            "mean_cluster_width": np.mean(widths) if widths else 0,
            "mean_cluster_depth": np.mean(depths) if depths else 0,
            "mean_points_per_cluster": np.mean(n_points_per_cluster) if n_points_per_cluster else 0,
            "point_density": data["n_above_ground"] / max(data["n_raw_points"], 1),
        })

    return pd.DataFrame(rows)


def build_cluster_dataframe(pipeline_results: dict) -> pd.DataFrame:
    """Flat per-cluster DataFrame for distribution analysis."""
    rows = []
    for frame_id, data in pipeline_results.items():
        n_clusters = len(data.get("clusters", []))
        scene = classify_scene(n_clusters)
        for c in data.get("clusters", []):
            dims = [c["bbox_max"][i] - c["bbox_min"][i] for i in range(3)]
            rows.append({
                "frame_id": int(frame_id),
                "scene_type": scene,
                "track_id": c["track_id"],
                "volume": c["volume"],
                "height": dims[2],
                "width": dims[0],
                "depth": dims[1],
                "n_points": c["n_points"],
                "centroid_z": c["centroid"][2],
            })
    return pd.DataFrame(rows)


# -------------------------------------------------------------------
# Statistical Analysis
# -------------------------------------------------------------------

def describe_by_scene(df: pd.DataFrame):
    print("\n--- Frame-Level Summary by Scene Type ---")
    print(df.groupby("scene_type")[["n_clusters", "mean_cluster_volume", "mean_cluster_height",
                                    "point_density"]].agg(["mean", "std", "count"]).round(3).to_string())


def test_cluster_count_by_scene(df: pd.DataFrame) -> dict:
    """
    H0: Mean cluster count per frame is equal across scene types.
    H1: At least one scene type has a different mean.
    Uses one-way ANOVA + Kruskal-Wallis (non-parametric backup).
    """
    print("\n--- Hypothesis Test: Cluster Count by Scene Type ---")
    scenes = df["scene_type"].unique()
    groups = {s: df[df["scene_type"] == s]["n_clusters"].values for s in scenes}

    for scene, vals in groups.items():
        print(f"  {scene:10s}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}, n={len(vals)}")

    group_vals = list(groups.values())
    if len(group_vals) < 2:
        print("  Not enough scene types for testing.")
        return {}

    f_stat, p_anova = stats.f_oneway(*group_vals)
    h_stat, p_kruskal = stats.kruskal(*group_vals)

    print(f"\n  ANOVA:          F={f_stat:.3f}, p={p_anova:.4f} {'✓ significant' if p_anova < 0.05 else '✗ not significant'}")
    print(f"  Kruskal-Wallis: H={h_stat:.3f}, p={p_kruskal:.4f} {'✓ significant' if p_kruskal < 0.05 else '✗ not significant'}")
    return {"anova": (f_stat, p_anova), "kruskal": (h_stat, p_kruskal)}


def test_object_dimensions_by_scene(cluster_df: pd.DataFrame):
    """
    Test whether cluster dimensions (volume, height) differ by scene type.
    Uses Mann-Whitney U (non-parametric) for pairwise urban vs highway comparison.
    """
    print("\n--- Hypothesis Test: Object Dimensions by Scene Type ---")
    scenes = cluster_df["scene_type"].unique()

    for metric in ["volume", "height", "n_points"]:
        print(f"\n  {metric.upper()}:")
        groups = {s: cluster_df[cluster_df["scene_type"] == s][metric].dropna().values for s in scenes}
        for s, g in groups.items():
            if len(g) > 0:
                print(f"    {s:10s}: median={np.median(g):.3f}, mean={np.mean(g):.3f}, n={len(g)}")

        scene_list = [s for s, g in groups.items() if len(g) >= 5]
        if len(scene_list) >= 2:
            for i in range(len(scene_list)):
                for j in range(i + 1, len(scene_list)):
                    s1, s2 = scene_list[i], scene_list[j]
                    u_stat, p_val = stats.mannwhitneyu(groups[s1], groups[s2], alternative="two-sided")
                    sig = "✓" if p_val < 0.05 else "✗"
                    print(f"    {s1} vs {s2}: U={u_stat:.0f}, p={p_val:.4f} {sig}")


def test_ground_fraction_normality(df: pd.DataFrame):
    """
    Test whether ground point fraction is normally distributed (Shapiro-Wilk).
    Useful for validating parametric test assumptions.
    """
    print("\n--- Normality Test: Ground Point Fraction (Shapiro-Wilk) ---")
    for scene in df["scene_type"].unique():
        vals = df[df["scene_type"] == scene]["ground_fraction"].dropna().values
        if len(vals) < 3:
            continue
        stat, p = stats.shapiro(vals[:50])  # Shapiro reliable up to ~50 samples
        print(f"  {scene:10s}: W={stat:.4f}, p={p:.4f} "
              f"({'normal' if p > 0.05 else 'non-normal'})")


def compute_effect_sizes(df: pd.DataFrame):
    """Cohen's d effect size for urban vs highway cluster count."""
    print("\n--- Effect Size: Urban vs Highway Cluster Count (Cohen's d) ---")
    urban = df[df["scene_type"] == "urban"]["n_clusters"].values
    highway = df[df["scene_type"] == "highway"]["n_clusters"].values
    if len(urban) < 2 or len(highway) < 2:
        print("  Not enough data.")
        return
    pooled_std = np.sqrt((np.std(urban)**2 + np.std(highway)**2) / 2)
    d = (np.mean(urban) - np.mean(highway)) / (pooled_std + 1e-9)
    magnitude = "large" if abs(d) > 0.8 else "medium" if abs(d) > 0.5 else "small"
    print(f"  Cohen's d = {d:.3f} ({magnitude} effect)")


def distribution_sampling_analysis(cluster_df: pd.DataFrame, n_samples: int = 1000):
    """
    Bootstrap sampling to estimate confidence intervals on mean cluster volume
    across scene types. Demonstrates distribution sampling methodology.
    """
    print(f"\n--- Distribution Sampling: Bootstrap CI (n_bootstrap={n_samples}) ---")
    rng = np.random.default_rng(42)

    for scene in cluster_df["scene_type"].unique():
        vals = cluster_df[cluster_df["scene_type"] == scene]["volume"].dropna().values
        if len(vals) < 10:
            continue
        boot_means = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_samples)]
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
        print(f"  {scene:10s}: mean={np.mean(vals):.3f}, 95% CI=[{ci_low:.3f}, {ci_high:.3f}]")


# -------------------------------------------------------------------
# Visualization
# -------------------------------------------------------------------

def plot_cluster_density_by_scene(df: pd.DataFrame, output_path: str):
    scenes = df["scene_type"].unique()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Object Cluster Statistics by Scene Type", fontsize=14, fontweight="bold")

    metrics = ["n_clusters", "mean_cluster_volume", "mean_cluster_height"]
    labels = ["Objects per Frame", "Mean Cluster Volume (m³)", "Mean Object Height (m)"]
    colors = {"highway": "#4C9BE8", "suburban": "#F4A261", "urban": "#E76F51"}

    for ax, metric, label in zip(axes, metrics, labels):
        data = [df[df["scene_type"] == s][metric].dropna().values for s in scenes]
        bp = ax.boxplot(data, patch_artist=True, labels=scenes)
        for patch, scene in zip(bp["boxes"], scenes):
            patch.set_facecolor(colors.get(scene, "gray"))
            patch.set_alpha(0.75)
        ax.set_title(label, fontsize=11)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {output_path}")
    plt.close()


def plot_cluster_volume_distributions(cluster_df: pd.DataFrame, output_path: str):
    scenes = sorted(cluster_df["scene_type"].unique())
    fig, axes = plt.subplots(1, len(scenes), figsize=(5 * len(scenes), 5), sharey=False)
    if len(scenes) == 1:
        axes = [axes]
    fig.suptitle("Object Volume Distribution by Scene Type", fontsize=14, fontweight="bold")
    colors = {"highway": "#4C9BE8", "suburban": "#F4A261", "urban": "#E76F51"}

    for ax, scene in zip(axes, scenes):
        vals = cluster_df[cluster_df["scene_type"] == scene]["volume"].clip(0, 50).dropna().values
        ax.hist(vals, bins=40, color=colors.get(scene, "gray"), alpha=0.8, edgecolor="white", linewidth=0.5)
        ax.axvline(np.median(vals), color="red", linestyle="--", linewidth=1.5, label=f"median={np.median(vals):.2f}")
        ax.set_title(f"{scene.capitalize()}", fontsize=12)
        ax.set_xlabel("Volume (m³)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {output_path}")
    plt.close()


def plot_point_density_timeline(df: pd.DataFrame, output_path: str):
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    fig.suptitle("Point Cloud Statistics Over Time", fontsize=14, fontweight="bold")

    scene_colors = {"highway": "#4C9BE8", "suburban": "#F4A261", "urban": "#E76F51"}
    colors = df["scene_type"].map(scene_colors).fillna("gray")

    axes[0].scatter(df["frame_id"], df["n_clusters"], c=colors, s=12, alpha=0.7)
    axes[0].set_ylabel("Cluster Count (Objects)")
    axes[0].grid(alpha=0.2)
    patches = [mpatches.Patch(color=c, label=s) for s, c in scene_colors.items()]
    axes[0].legend(handles=patches, fontsize=9)

    axes[1].plot(df["frame_id"], df["n_above_ground"], color="#2ecc71", linewidth=1, alpha=0.8, label="Above Ground")
    axes[1].plot(df["frame_id"], df["n_ground_points"], color="#e67e22", linewidth=1, alpha=0.8, label="Ground Points")
    axes[1].set_ylabel("Point Count")
    axes[1].set_xlabel("Frame Index")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {output_path}")
    plt.close()


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def run_analysis(pipeline_results_path: str, output_dir: str = "output"):
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading pipeline results from {pipeline_results_path}...")
    with open(pipeline_results_path) as f:
        pipeline_results = json.load(f)

    print(f"Frames loaded: {len(pipeline_results)}")

    frame_df = build_frame_dataframe(pipeline_results)
    cluster_df = build_cluster_dataframe(pipeline_results)

    print(f"Scene distribution:")
    print(frame_df["scene_type"].value_counts().to_string())

    # Statistical analyses
    describe_by_scene(frame_df)
    test_cluster_count_by_scene(frame_df)
    test_object_dimensions_by_scene(cluster_df)
    test_ground_fraction_normality(frame_df)
    compute_effect_sizes(frame_df)
    distribution_sampling_analysis(cluster_df)

    # Visualizations
    print("\nGenerating plots...")
    plot_cluster_density_by_scene(frame_df, os.path.join(output_dir, "cluster_density_by_scene.png"))
    plot_cluster_volume_distributions(cluster_df, os.path.join(output_dir, "volume_distributions.png"))
    plot_point_density_timeline(frame_df, os.path.join(output_dir, "point_density_timeline.png"))

    # Save CSVs
    frame_df.to_csv(os.path.join(output_dir, "frame_stats.csv"), index=False)
    cluster_df.to_csv(os.path.join(output_dir, "cluster_stats.csv"), index=False)
    print(f"  Saved: {output_dir}/frame_stats.csv")
    print(f"  Saved: {output_dir}/cluster_stats.csv")
    print("\nAnalysis complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="nuScenes Scene Analysis")
    parser.add_argument("--results", default="output/pipeline_results.json")
    parser.add_argument("--output_dir", default="output")
    args = parser.parse_args()
    run_analysis(args.results, args.output_dir)
