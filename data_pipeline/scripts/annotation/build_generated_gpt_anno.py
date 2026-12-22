#!/usr/bin/env python3
"""Build complete gpt_anno.json files for the generated-data round trip.

This combines three authoritative sources:

* original annotation.json: semantic and physical metadata;
* processed obj_info.json: post-preprocess link/joint frames;
* processed OBJ files: post-rotation/recentering mesh paths and bounds.

The preprocessing pipeline maps the sole fixed source part to group_0 and maps
movable source parts, in source order, to group_1, group_2, ... .  The mapping
is validated rather than guessed from names.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


Vec3 = Tuple[float, float, float]


def _group_index(name: str) -> int:
    prefix = "group_"
    if not name.startswith(prefix):
        raise ValueError(f"Expected a group_* link, got {name!r}")
    return int(name[len(prefix) :])


def _mesh_paths(part_info: Dict[str, Any]) -> List[str]:
    paths: List[str] = []
    for entry in part_info.get("mesh", []):
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f"Invalid obj_info mesh entry: {entry!r}")
        paths.append(next(iter(entry)))
    return paths


def _bbox_from_objs(object_dir: Path, mesh_paths: Sequence[str]) -> Dict[str, Any]:
    mins = [math.inf, math.inf, math.inf]
    maxs = [-math.inf, -math.inf, -math.inf]
    vertex_count = 0

    for rel_path in mesh_paths:
        path = object_dir / rel_path
        if not path.is_file():
            raise FileNotFoundError(f"Processed mesh not found: {path}")
        with path.open("rb") as stream:
            for line in stream:
                if not line.startswith(b"v "):
                    continue
                fields = line.split(None, 4)
                if len(fields) < 4:
                    continue
                xyz = (float(fields[1]), float(fields[2]), float(fields[3]))
                for index, value in enumerate(xyz):
                    mins[index] = min(mins[index], value)
                    maxs[index] = max(maxs[index], value)
                vertex_count += 1

    if vertex_count == 0:
        raise ValueError(f"No vertices found for meshes: {mesh_paths}")

    center = [(low + high) * 0.5 for low, high in zip(mins, maxs)]
    extents = [high - low for low, high in zip(mins, maxs)]
    volume = extents[0] * extents[1] * extents[2]
    return {
        "center": center,
        "extents": extents,
        "min": mins,
        "max": maxs,
        "volume": volume,
    }


def _merge_bboxes(bboxes: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    boxes = list(bboxes)
    if not boxes:
        raise ValueError("Cannot merge an empty bbox list")
    mins = [min(box["min"][i] for box in boxes) for i in range(3)]
    maxs = [max(box["max"][i] for box in boxes) for i in range(3)]
    center = [(low + high) * 0.5 for low, high in zip(mins, maxs)]
    extents = [high - low for low, high in zip(mins, maxs)]
    return {
        "center": center,
        "extents": extents,
        "min": mins,
        "max": maxs,
        "volume": extents[0] * extents[1] * extents[2],
    }


def _dimension_string(values: Sequence[float]) -> str:
    return "*".join(f"{float(value):.3f}" for value in values)


def _normalized_dimensions(extents: Sequence[float]) -> List[float]:
    longest = max(float(value) for value in extents)
    if longest <= 0.0:
        return [0.0, 0.0, 0.0]
    return [float(value) / longest for value in extents]


def _copy_joint_frame(part: Dict[str, Any], info: Dict[str, Any]) -> None:
    part["parent_link"] = info.get("parent")
    part["parent_joint_type"] = info.get("parent_joint_type")
    part["parent_joint_xyz"] = info.get("parent_joint_position", [0.0, 0.0, 0.0])
    part["parent_joint_rpy"] = info.get("parent_joint_rpy", [0.0, 0.0, 0.0])
    # Joint limits are scalar physical properties and retain the exact source
    # values instead of the float32 USD round-trip values in obj_info.json.
    part["parent_joint_position_world_xyz"] = info.get(
        "parent_joint_position_world_xyz", [0.0, 0.0, 0.0]
    )
    part["parent_joint_position_world_rpy"] = info.get(
        "parent_joint_position_world_rpy", [0.0, 0.0, 0.0]
    )
    part["axis"] = info.get("parent_joint_axis", [0.0, 0.0, 1.0])
    part["axis_world"] = info.get("parent_joint_axis_world", [0.0, 0.0, 1.0])


def _source_to_group_mapping(
    source_parts: Sequence[Dict[str, Any]], obj_info: Dict[str, Any]
) -> Dict[str, str]:
    fixed = [part for part in source_parts if part.get("parent_joint_type", "fixed") == "fixed"]
    movable = [part for part in source_parts if part.get("parent_joint_type", "fixed") != "fixed"]
    if len(fixed) != 1:
        raise ValueError(f"Expected exactly one fixed source part, got {len(fixed)}")

    processed_groups = sorted(
        (name for name, info in obj_info.items() if name.startswith("group_") and _mesh_paths(info)),
        key=_group_index,
    )
    expected_groups = [f"group_{index}" for index in range(len(source_parts))]
    if processed_groups != expected_groups:
        raise ValueError(
            f"Processed groups do not match expected contiguous layout: "
            f"actual={processed_groups}, expected={expected_groups}"
        )

    mapping = {fixed[0]["name"]: "group_0"}
    mapping.update({part["name"]: f"group_{index}" for index, part in enumerate(movable, 1)})
    return mapping


def build_annotation(
    source_path: Path,
    processed_object_dir: Path,
) -> Dict[str, Any]:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    obj_info_path = processed_object_dir / "obj_info.json"
    obj_info = json.loads(obj_info_path.read_text(encoding="utf-8"))
    source_parts = source.get("parts", [])
    if not source_parts:
        raise ValueError(f"No source parts in {source_path}")

    name_mapping = _source_to_group_mapping(source_parts, obj_info)
    new_parts: List[Dict[str, Any]] = []
    part_by_source_name: Dict[str, Dict[str, Any]] = {}

    for source_part in source_parts:
        source_name = source_part["name"]
        group_name = name_mapping[source_name]
        info = obj_info[group_name]
        mesh_paths = _mesh_paths(info)
        bbox = _bbox_from_objs(processed_object_dir, mesh_paths)
        normalized = _normalized_dimensions(bbox["extents"])

        part = copy.deepcopy(source_part)
        part["name"] = group_name
        _copy_joint_frame(part, info)
        part["mesh_files"] = mesh_paths
        part["mesh_count"] = len(mesh_paths)
        part["bbox"] = bbox
        part["dimensions"] = _dimension_string(bbox["extents"])
        part["normalized_dim"] = _dimension_string(normalized)
        new_parts.append(part)
        part_by_source_name[source_name] = part

    result = copy.deepcopy(source)
    result.pop("assembled_mesh", None)
    result["schema"] = "processed_generated_annotation_with_physics_v1"
    result["parts"] = new_parts

    object_bbox = _merge_bboxes(part["bbox"] for part in new_parts)
    object_normalized = _normalized_dimensions(object_bbox["extents"])
    result["object_bbox"] = object_bbox
    result["dataset_bbox_info"] = object_bbox["center"] + object_bbox["extents"]
    result["dimensions"] = _dimension_string(object_bbox["extents"])
    result["normalized_dim"] = _dimension_string(object_normalized)
    result["volume"] = object_bbox["volume"]

    # Rebuild the redundant top-level joint view with processed names/frames.
    rebuilt_joints: List[Dict[str, Any]] = []
    for source_joint in source.get("joints", []):
        joint = copy.deepcopy(source_joint)
        child_source_name = source_joint.get("child_link", source_joint.get("link_1"))
        if child_source_name not in part_by_source_name:
            raise KeyError(f"Joint child not found in source parts: {child_source_name}")
        child_part = part_by_source_name[child_source_name]
        for key in ("link_0", "link_1", "parent_link", "child_link"):
            old_name = source_joint.get(key)
            if old_name in name_mapping:
                joint[key] = name_mapping[old_name]
        joint["axis"] = child_part["axis"]
        joint["origin_shift"] = child_part["parent_joint_xyz"]
        joint["axis_world_assuming_asset_frame"] = child_part["axis_world"]
        joint["origin_world_xyz_from_annotation_logic"] = child_part[
            "parent_joint_position_world_xyz"
        ]
        joint["origin_world_rpy_from_annotation_logic"] = child_part[
            "parent_joint_position_world_rpy"
        ]
        rebuilt_joints.append(joint)
    result["joints"] = rebuilt_joints

    physics = result.get("physics_attributes")
    if isinstance(physics, dict) and isinstance(physics.get("links"), list):
        for link in physics["links"]:
            source_name = link.get("link")
            if source_name not in part_by_source_name:
                continue
            part = part_by_source_name[source_name]
            link["link"] = part["name"]
            link["aggregate_bbox"] = copy.deepcopy(part["bbox"])
            link["normalized_dimensions"] = _normalized_dimensions(part["bbox"]["extents"])
            link["parent_link"] = part["parent_link"]
            link["parent_joint_type"] = part["parent_joint_type"]
            link["mesh_files"] = list(part["mesh_files"])

    audit = result.setdefault("audit", {})
    mesh_count = sum(part["mesh_count"] for part in new_parts)
    audit.update(
        {
            "links": len(new_parts),
            "joints": len(rebuilt_joints),
            "mesh_parts": mesh_count,
            "bboxes": mesh_count,
            "all_joint_endpoints_valid": all(
                joint.get("parent_link") in {part["name"] for part in new_parts}
                and joint.get("child_link") in {part["name"] for part in new_parts}
                for joint in rebuilt_joints
            ),
            "all_decoded_parts_exist": True,
        }
    )

    provenance = result.setdefault("provenance", {})
    provenance["processed_source_annotation"] = source_path.name
    provenance["processed_obj_info"] = obj_info_path.name
    provenance["gpt_anno_builder"] = Path(__file__).name
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--check", action="store_true", help="Validate existing outputs only")
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    processed_dir = args.processed_dir.resolve()
    object_names = sorted(path.parent.name for path in source_dir.glob("*/annotation.json"))
    if args.objects:
        allowed = set(args.objects)
        object_names = [name for name in object_names if name in allowed]
    if not object_names:
        raise FileNotFoundError(f"No source annotation packages under {source_dir}")

    for object_name in object_names:
        source_object_dir = source_dir / object_name
        source_path = source_object_dir / "gpt_anno.json"
        if not source_path.is_file():
            source_path = source_object_dir / "annotation.json"
        object_dir = processed_dir / object_name
        expected = build_annotation(source_path, object_dir)
        output_path = object_dir / "gpt_anno.json"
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
        print(
            f"{object_name}: {action} {output_path} "
            f"(parts={len(expected['parts'])}, joints={len(expected['joints'])})"
        )


if __name__ == "__main__":
    main()
