#!/usr/bin/env python3
"""Shared helpers for building structural annotations from processed assets.

The original private-data builder imported these helpers from a separate
project directory.  They live beside the pipeline scripts here so the copied
pipeline has no undeclared source-code dependency.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def _obj_paths(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(candidate for candidate in path.rglob("*.obj") if candidate.is_file())
    return []


def read_obj_vertices(path: Path) -> np.ndarray:
    """Read vertex positions from one OBJ or every OBJ below a directory."""
    vertices: List[List[float]] = []
    for obj_path in _obj_paths(Path(path)):
        with obj_path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.startswith("v "):
                    continue
                fields = line.split()
                if len(fields) >= 4:
                    vertices.append([float(fields[1]), float(fields[2]), float(fields[3])])
    if not vertices:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(vertices, dtype=np.float64)


def bbox_size_from_vertices(vertices: np.ndarray) -> Optional[np.ndarray]:
    """Return axis-aligned XYZ extents, or ``None`` for an empty vertex set."""
    values = np.asarray(vertices, dtype=np.float64)
    if values.size == 0:
        return None
    values = values.reshape((-1, 3))
    return values.max(axis=0) - values.min(axis=0)


def format_dimension(values: Iterable[float], precision: int = 3) -> str:
    return "*".join(f"{float(value):.{precision}f}" for value in values)


def whole_obj_path(package_dir: Path, link_name: str) -> Path:
    """Resolve a link's aggregate mesh, falling back to its complete directory.

    Some processed datasets contain a generated ``whole.obj`` while newer
    layouts contain one or more numbered OBJ files.  Returning the directory
    in the latter case lets :func:`read_obj_vertices` aggregate every mesh.
    """
    link_dir = Path(package_dir) / link_name
    candidates = (
        link_dir / "whole.obj",
        link_dir / "whole" / "whole.obj",
        link_dir / "whole" / "whole" / "whole.obj",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return link_dir


def list_link_names(package_dir: Path, obj_info: Dict[str, Any]) -> List[str]:
    """Return mesh-bearing processed links in stable insertion order."""
    names: List[str] = []
    for name, info in obj_info.items():
        if not isinstance(info, dict):
            continue
        mesh_entries = info.get("mesh")
        if not mesh_entries:
            continue
        if _obj_paths(whole_obj_path(package_dir, name)):
            names.append(name)
    return names


def obj_info_part_fields(info: Dict[str, Any]) -> Dict[str, Any]:
    """Translate one ``obj_info.json`` link into the annotation field schema."""
    return {
        "parent_link": info.get("parent"),
        "parent_joint_type": info.get("parent_joint_type"),
        "parent_joint_xyz": info.get("parent_joint_position", [0.0, 0.0, 0.0]),
        "parent_joint_rpy": info.get("parent_joint_rpy", [0.0, 0.0, 0.0]),
        "parent_joint_limit": info.get("parent_joint_limit", {}),
        "parent_joint_position_world_xyz": info.get(
            "parent_joint_position_world_xyz", [0.0, 0.0, 0.0]
        ),
        "parent_joint_position_world_rpy": info.get(
            "parent_joint_position_world_rpy", [0.0, 0.0, 0.0]
        ),
        "axis": info.get("parent_joint_axis", [0.0, 0.0, 1.0]),
        "axis_world": info.get("parent_joint_axis_world", [0.0, 0.0, 1.0]),
    }


def resolve_link_prim(stage, root, link_name: str):
    """Find the Xform representing a processed link below the USD root."""
    direct = root.GetChild(link_name)
    if direct and direct.IsValid():
        return direct
    for prim in stage.Traverse():
        if not prim.IsValid() or prim.GetName() != link_name:
            continue
        if prim.GetPath().HasPrefix(root.GetPath()):
            return prim
    return None


def link_semantic_label(link_prim) -> str:
    """Infer a semantic label from the first semantic child Xform."""
    link_name = link_prim.GetName()
    for child in link_prim.GetChildren():
        if child.GetTypeName() != "Xform" or "Joint" in child.GetName():
            continue
        label = child.GetName()
        suffix = f"_{link_name}"
        return label[: -len(suffix)] if label.endswith(suffix) else label
    return link_name
