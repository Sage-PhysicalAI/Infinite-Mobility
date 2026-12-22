#!/usr/bin/env python3
"""Validate rebuilt laptop USD packages against gpt_anno.json."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from pxr import Sdf, Usd, UsdPhysics, UsdShade


JOINT_TYPE_NAMES = {
    "prismatic": "PhysicsPrismaticJoint",
    "revolute": "PhysicsRevoluteJoint",
    "continuous": "PhysicsRevoluteJoint",
}


def close(actual: float, expected: float) -> bool:
    return math.isclose(float(actual), float(expected), rel_tol=1e-5, abs_tol=1e-6)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    assets = sorted(path.parent for path in input_root.rglob("gpt_anno.json"))

    report = {
        "assets_total": len(assets),
        "assets_valid": 0,
        "parts": 0,
        "meshes": 0,
        "materials": 0,
        "material_bindings": 0,
        "texture_references": 0,
        "joints": Counter(),
        "drives_checked": 0,
        "limited_joints_checked": 0,
        "errors": [],
    }

    for asset in assets:
        source_name = asset.parent.name
        asset_id = asset.name
        key = f"{source_name}/{asset_id}"
        try:
            annotation = json.loads((asset / "gpt_anno.json").read_text(encoding="utf-8"))
            parts = annotation["parts"]
            usd_path = output_root / source_name / asset_id / "usd" / f"{asset_id}.usd"
            stage = Usd.Stage.Open(str(usd_path))
            if stage is None or not stage.GetDefaultPrim().IsValid():
                raise ValueError("USD cannot be opened or has no default prim")
            root = stage.GetDefaultPrim()
            if root.GetPath() != Sdf.Path("/root") or not root.HasAPI(UsdPhysics.ArticulationRootAPI):
                raise ValueError("invalid default/articulation root")

            prims = list(stage.Traverse())
            meshes = [prim for prim in prims if prim.GetTypeName() == "Mesh"]
            materials = [prim for prim in prims if prim.GetTypeName() == "Material"]
            if len(meshes) != len(parts):
                raise ValueError(f"mesh/part mismatch: {len(meshes)} != {len(parts)}")
            if len(materials) < len(parts):
                raise ValueError(f"too few materials: {len(materials)} < {len(parts)}")

            for mesh in meshes:
                if not mesh.HasAPI(UsdShade.MaterialBindingAPI):
                    raise ValueError(f"MaterialBindingAPI missing on {mesh.GetPath()}")
                material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
                if not material or not material.GetPrim().IsValid():
                    raise ValueError(f"material binding unresolved on {mesh.GetPath()}")

            texture_count = 0
            for prim in prims:
                for attr in prim.GetAttributes():
                    value = attr.Get()
                    if not isinstance(value, Sdf.AssetPath) or not value.path:
                        continue
                    texture_count += 1
                    resolved = (
                        Path(value.resolvedPath)
                        if value.resolvedPath
                        else usd_path.parent / value.path
                    )
                    if not resolved.is_file():
                        raise FileNotFoundError(
                            f"unresolved asset {value.path!r} on {prim.GetPath()}.{attr.GetName()}"
                        )

            fixed_parts = [
                part
                for part in parts
                if (part.get("parent_joint_type") or "fixed") == "fixed"
            ]
            movable_parts = [
                part
                for part in parts
                if (part.get("parent_joint_type") or "fixed") != "fixed"
            ]
            expected_joint_counts = Counter({"PhysicsFixedJoint": int(bool(fixed_parts))})
            for part in movable_parts:
                expected_joint_counts[JOINT_TYPE_NAMES[part["parent_joint_type"]]] += 1
            expected_joint_counts += Counter()
            actual_joint_counts = Counter(
                prim.GetTypeName()
                for prim in prims
                if prim.GetTypeName()
                in {"PhysicsFixedJoint", "PhysicsPrismaticJoint", "PhysicsRevoluteJoint"}
            )
            if actual_joint_counts != expected_joint_counts:
                raise ValueError(
                    f"joint type mismatch: actual={dict(actual_joint_counts)}, "
                    f"expected={dict(expected_joint_counts)}"
                )

            for index, part in enumerate(movable_parts, 1):
                joint_type = part["parent_joint_type"]
                joint_name = "PrismaticJoint" if joint_type == "prismatic" else "RevoluteJoint"
                joint = stage.GetPrimAtPath(f"/root/group_{index}/{joint_name}")
                if not joint.IsValid() or joint.GetTypeName() != JOINT_TYPE_NAMES[joint_type]:
                    raise ValueError(f"missing/mistyped joint for {part['name']}")
                if joint.GetAttribute("physics:axis").Get() != "Z":
                    raise ValueError(f"unexpected DOF axis for {part['name']}")
                if not joint.GetAttribute("physics:localRot0").HasAuthoredValueOpinion():
                    raise ValueError(f"missing localRot0 for {part['name']}")
                drive_name = "linear" if joint_type == "prismatic" else "angular"
                damping = joint.GetAttribute(f"drive:{drive_name}:physics:damping").Get()
                stiffness = joint.GetAttribute(f"drive:{drive_name}:physics:stiffness").Get()
                if not close(damping, part["Damping_D"]) or not close(
                    stiffness, part["Stiffness_K"]
                ):
                    raise ValueError(f"drive mismatch for {part['name']}")
                report["drives_checked"] += 1

                limits = part.get("parent_joint_limit", {})
                if joint_type in {"prismatic", "revolute"} and {"lower", "upper"} <= set(limits):
                    expected_lower = float(limits["lower"])
                    expected_upper = float(limits["upper"])
                    if joint_type == "revolute":
                        expected_lower = math.degrees(expected_lower)
                        expected_upper = math.degrees(expected_upper)
                    lower = joint.GetAttribute("physics:lowerLimit").Get()
                    upper = joint.GetAttribute("physics:upperLimit").Get()
                    if not close(lower, expected_lower) or not close(upper, expected_upper):
                        raise ValueError(f"joint limit mismatch for {part['name']}")
                    report["limited_joints_checked"] += 1

            report["assets_valid"] += 1
            report["parts"] += len(parts)
            report["meshes"] += len(meshes)
            report["materials"] += len(materials)
            report["material_bindings"] += len(meshes)
            report["texture_references"] += texture_count
            report["joints"].update(actual_joint_counts)
        except Exception as exc:
            report["errors"].append(
                {"asset": key, "error": f"{type(exc).__name__}: {exc}"}
            )

    report["joints"] = dict(sorted(report["joints"].items()))
    (output_root / "validation_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
