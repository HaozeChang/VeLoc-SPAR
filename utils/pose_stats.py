"""Paths for project-local pose normalization statistics."""

from pathlib import Path


def get_pose_stats_path(dataset):
    """Keep normalization statistics independent of the shared dataset root."""
    return str(Path(__file__).resolve().parents[1] / "datasets" / f"{dataset}_pose_stats.txt")
