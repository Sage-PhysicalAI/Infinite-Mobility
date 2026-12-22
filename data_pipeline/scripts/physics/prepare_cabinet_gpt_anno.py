#!/usr/bin/env python3
"""Prepare cabinet annotations for the USD/URDF processing pipeline.

The original annotation.json is kept unchanged.  Each output gpt_anno.json:

* resolves the copied meshes below the local ``meshes/`` directory;
* deterministically recomputes drives from the annotation's selected
  Force/time values using the joint travel for sliders and the full largest
  extent perpendicular to the hinge axis for doors;
* explicitly records that revolute limits use radians.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from populate_joint_drives import compute_part_drive


def annotation_paths(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    yield from sorted(root.glob("*/annotation.json"), key=lambda path: path.parent.name)


def _local_mesh_files(object_dir: Path, part: Dict[str, Any]) -> List[str]:
    mesh_paths = part.get("mesh_paths")
    if not isinstance(mesh_paths, list) or not mesh_paths:
        raise ValueError(f"{part.get('name')}: missing mesh_paths")

    result: List[str] = []
    seen = set()
    for original_path in mesh_paths:
        basename = Path(str(original_path)).name
        if not basename or basename in seen:
            raise ValueError(f"{part.get('name')}: invalid or duplicate mesh path {original_path!r}")
        relative_path = Path("meshes") / basename
        local_path = object_dir / relative_path
        if not local_path.is_file():
            raise FileNotFoundError(
                f"{part.get('name')}: local mesh corresponding to {original_path!r} not found: {local_path}"
            )
        seen.add(basename)
        result.append(relative_path.as_posix())
    return result


def build_annotation(source_path: Path) -> Dict[str, Any]:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    result = copy.deepcopy(source)
    object_dir = source_path.parent
    parts = result.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError(f"No parts in {source_path}")

    movable_count = 0
    mesh_count = 0
    for part in parts:
        mesh_files = _local_mesh_files(object_dir, part)
        part["mesh_files"] = mesh_files
        part["mesh_count"] = len(mesh_files)
        mesh_count += len(mesh_files)

        if part.get("parent_joint_type", "fixed") == "fixed":
            part["Damping_D"] = 0.0
            part["Stiffness_K"] = 0.0
            continue

        damping, stiffness = compute_part_drive(part)
        part["Damping_D"] = damping
        part["Stiffness_K"] = stiffness
        movable_count += 1

    # Cabinet source annotations keep joint metadata only on each child part.
    # Rebuild the redundant top-level view used by the generated-data schema.
    joints: List[Dict[str, Any]] = []
    for part in parts:
        joint_type = part.get("parent_joint_type", "fixed")
        if joint_type == "fixed":
            continue
        limits = copy.deepcopy(part.get("parent_joint_limit", {}))
        joint = {
            "joint_index": len(joints),
            "link_0": part.get("parent_link"),
            "link_1": part.get("name"),
            "type": joint_type,
            "axis": copy.deepcopy(part.get("axis", [0.0, 0.0, 1.0])),
            "origin_shift": copy.deepcopy(part.get("parent_joint_xyz", [0.0, 0.0, 0.0])),
            "lower": limits.get("lower"),
            "upper": limits.get("upper"),
            "force": part.get("Force"),
            "time": part.get("time"),
            "damp_ratio": part.get("damping_ratio"),
            "damping": part.get("Damping_D"),
            "stiffness": part.get("Stiffness_K"),
            "parent_link": part.get("parent_link"),
            "child_link": part.get("name"),
            "limit": limits,
            "axis_world_assuming_asset_frame": copy.deepcopy(
                part.get("axis_world", [0.0, 0.0, 1.0])
            ),
            "origin_world_xyz_from_annotation_logic": copy.deepcopy(
                part.get("parent_joint_position_world_xyz", [0.0, 0.0, 0.0])
            ),
            "origin_world_rpy_from_annotation_logic": copy.deepcopy(
                part.get("parent_joint_position_world_rpy", [0.0, 0.0, 0.0])
            ),
        }
        joints.append(joint)

    result["joints"] = joints

    result["object_name"] = result.get("object_name") or result.get("uid") or object_dir.name
    result["schema"] = "generated_cabinet_annotation_with_physics_v1"
    result["joint_limit_unit"] = "radian"
    result.setdefault("audit", {}).update(
        {
            "parts": len(parts),
            "movable_joints": movable_count,
            "mesh_parts": mesh_count,
            "all_local_meshes_exist": True,
        }
    )
    result.setdefault("provenance", {}).update(
        {
            "source_annotation": source_path.name,
            "drive_rules": {
                "prismatic_travel": "abs(upper-lower)",
                "revolute_lever_arm": "full_largest_extent_perpendicular_to_axis",
                "selected_force_time_preserved": True,
                "spring_stiffness_only_for_buttons": True,
            },
            "builder": Path(__file__).name,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    paths = list(annotation_paths(args.root))
    if not paths:
        raise FileNotFoundError(f"No annotation.json found below {args.root}")

    total_parts = total_joints = total_meshes = 0
    for source_path in paths:
        expected = build_annotation(source_path)
        output_path = source_path.parent / "gpt_anno.json"
        if args.check:
            actual = json.loads(output_path.read_text(encoding="utf-8"))
            if actual != expected:
                raise ValueError(f"Stale or invalid output: {output_path}")
            action = "validated"
        else:
            output_path.write_text(
                json.dumps(expected, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            action = "wrote"

        audit = expected["audit"]
        total_parts += audit["parts"]
        total_joints += audit["movable_joints"]
        total_meshes += audit["mesh_parts"]
        print(
            f"{source_path.parent.name}: {action} {output_path} "
            f"(parts={audit['parts']}, movable={audit['movable_joints']}, meshes={audit['mesh_parts']})"
        )

    print(
        f"Total: objects={len(paths)} parts={total_parts} "
        f"movable_joints={total_joints} meshes={total_meshes}"
    )


if __name__ == "__main__":
    main()
