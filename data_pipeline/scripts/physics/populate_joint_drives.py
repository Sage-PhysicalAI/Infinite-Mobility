#!/usr/bin/env python3
"""Populate PhysX drive values in generated annotation.json files.

The source annotations already contain the selected Force/time/damping_ratio
values.  They are passed to physx_utils as one-element ranges so the resulting
drive values are deterministic and no new physical parameters are sampled.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

from physx_utils import (
    compute_Damping_D_prismatic,
    compute_Damping_D_revolute,
    compute_Damping_D_w_Stiffness_K_prismatic,
)


def _joint_travel(part: Dict[str, Any]) -> float:
    limits = part.get("parent_joint_limit") or {}
    try:
        travel = abs(float(limits["upper"]) - float(limits["lower"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{part.get('name')}: invalid parent_joint_limit: {limits}") from exc
    if travel <= 0.0:
        raise ValueError(f"{part.get('name')}: joint travel must be positive, got {travel}")
    return travel


def _revolute_lever_arm(part: Dict[str, Any]) -> float:
    """Return the full, largest part extent perpendicular to the hinge axis."""
    dimensions_raw = part.get("dimensions")
    try:
        dimensions = tuple(float(value) for value in dimensions_raw.split("*"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{part.get('name')}: invalid dimensions: {dimensions_raw}") from exc
    if len(dimensions) != 3 or any(value <= 0.0 for value in dimensions):
        raise ValueError(f"{part.get('name')}: dimensions must contain three positive values")

    axis = part.get("axis_world")
    if not isinstance(axis, list) or len(axis) != 3:
        raise ValueError(f"{part.get('name')}: invalid axis_world: {axis}")
    axis_values = tuple(abs(float(value)) for value in axis)
    if max(axis_values) <= 1e-12:
        raise ValueError(f"{part.get('name')}: axis_world cannot be zero")

    hinge_axis_index = max(range(3), key=axis_values.__getitem__)
    return max(value for index, value in enumerate(dimensions) if index != hinge_axis_index)


def compute_part_drive(part: Dict[str, Any]) -> Tuple[float, float]:
    """Return (Damping_D, Stiffness_K) for one movable part."""
    joint_type = part.get("parent_joint_type")
    label = str(part.get("label", "")).lower()
    name = str(part.get("name", "")).lower()
    force = float(part["Force"])

    if joint_type == "prismatic" and (label == "button" or name.startswith("button")):
        damping, stiffness, selected_force, selected_ratio = (
            compute_Damping_D_w_Stiffness_K_prismatic(
                x=_joint_travel(part),
                force_range=[force],
                mass=float(part["mass_kg"]),
                damping_ratio=float(part["damping_ratio"]),
            )
        )
        if selected_force != force or selected_ratio != float(part["damping_ratio"]):
            raise AssertionError(f"{part.get('name')}: existing physical values were not preserved")
        return damping, stiffness

    if joint_type == "prismatic":
        time = float(part["time"])
        damping, selected_force, selected_time = compute_Damping_D_prismatic(
            x=_joint_travel(part),
            force_range=[force],
            time_range=[time],
        )
        if selected_force != force or selected_time != time:
            raise AssertionError(f"{part.get('name')}: existing physical values were not preserved")
        # Drawers/sliders are damped free joints, not spring-loaded buttons.
        return damping, 0.0

    if joint_type in ("revolute", "continuous") and (label == "door" or name.startswith("door")):
        time = float(part["time"])
        damping, selected_force, selected_time = compute_Damping_D_revolute(
            theta=_joint_travel(part),
            force_range=[force],
            time_range=[time],
            lever_arm_y=_revolute_lever_arm(part),
        )
        if selected_force != force or selected_time != time:
            raise AssertionError(f"{part.get('name')}: existing physical values were not preserved")
        # A microwave door is a damped free hinge, not a spring-loaded drive.
        return damping, 0.0

    raise ValueError(
        f"{part.get('name')}: unsupported movable part "
        f"label={part.get('label')!r}, joint_type={joint_type!r}"
    )


def annotation_paths(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    yield from sorted(root.glob("*/annotation.json"))


def update_annotation(path: Path, check_only: bool = False) -> int:
    annotation = json.loads(path.read_text(encoding="utf-8"))
    updated = 0
    for part in annotation.get("parts", []):
        if part.get("parent_joint_type", "fixed") == "fixed":
            continue
        damping, stiffness = compute_part_drive(part)
        if check_only:
            if part.get("Damping_D") != damping or part.get("Stiffness_K") != stiffness:
                raise ValueError(f"{path}: stale or missing drive values for {part.get('name')}")
        else:
            part["Damping_D"] = damping
            part["Stiffness_K"] = stiffness
        updated += 1

    if not check_only:
        path.write_text(
            json.dumps(annotation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Generated-data root or one annotation.json")
    parser.add_argument("--check", action="store_true", help="Validate without modifying files")
    args = parser.parse_args()

    paths = list(annotation_paths(args.root))
    if not paths:
        raise FileNotFoundError(f"No annotation.json files found below {args.root}")

    total = 0
    for path in paths:
        count = update_annotation(path, check_only=args.check)
        total += count
        action = "validated" if args.check else "updated"
        print(f"{path}: {action} {count} movable joints")
    print(f"Total movable joints: {total}")


if __name__ == "__main__":
    main()
