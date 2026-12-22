#!/usr/bin/env python3
"""Convert nested rebuilt laptop assets to self-contained USD packages."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import traceback
from collections import Counter
from pathlib import Path

from pxr import Usd

from convert_to_usd_final_version import convert_to_usd


JOINT_TYPES = {
    "PhysicsFixedJoint",
    "PhysicsPrismaticJoint",
    "PhysicsRevoluteJoint",
}


def inspect_usd(path: Path, expected_parts: int, expected_joints: int) -> dict:
    stage = Usd.Stage.Open(str(path))
    if stage is None or not stage.GetDefaultPrim().IsValid():
        raise ValueError(f"cannot open USD or missing default prim: {path}")
    counts = Counter(prim.GetTypeName() for prim in stage.Traverse())
    mesh_count = counts["Mesh"]
    material_count = counts["Material"]
    joint_count = sum(counts[name] for name in JOINT_TYPES)
    if mesh_count != expected_parts:
        raise ValueError(f"mesh/part mismatch: {mesh_count} != {expected_parts}")
    if material_count < expected_parts:
        raise ValueError(f"too few materials: {material_count} < {expected_parts}")
    if joint_count != expected_joints:
        raise ValueError(f"joint mismatch: {joint_count} != {expected_joints}")
    return {"meshes": mesh_count, "materials": material_count, "joints": joint_count}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--objects",
        nargs="*",
        default=None,
        help="Optional asset ids or source/asset-id paths to process.",
    )
    parser.add_argument("--override", action="store_true")
    args = parser.parse_args()

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    assets = sorted(path.parent for path in input_root.rglob("gpt_anno.json"))
    if args.objects:
        selected = set(args.objects)
        assets = [
            asset
            for asset in assets
            if asset.name in selected
            or str(asset.relative_to(input_root)) in selected
        ]
    if args.limit is not None:
        assets = assets[: args.limit]
    summary = {"total": len(assets), "success": 0, "skipped_valid": 0, "failed": []}

    for index, asset in enumerate(assets, 1):
        source_name = asset.parent.name
        asset_id = asset.name
        usd_dir = output_root / source_name / asset_id / "usd"
        usd_path = usd_dir / f"{asset_id}.usd"
        log_path = usd_dir / "conversion.log"
        try:
            annotation = json.loads((asset / "gpt_anno.json").read_text(encoding="utf-8"))
            parts = annotation.get("parts", [])
            if not parts:
                raise ValueError("gpt_anno.json contains no parts")
            fixed_count = sum(
                1 for part in parts if (part.get("parent_joint_type") or "fixed") == "fixed"
            )
            expected_joints = len(parts) - fixed_count + int(fixed_count > 0)

            if usd_path.is_file() and not args.override:
                counts = inspect_usd(usd_path, len(parts), expected_joints)
                summary["skipped_valid"] += 1
                print(
                    f"[{index}/{len(assets)}] SKIP {source_name}/{asset_id} {counts}",
                    flush=True,
                )
                continue

            usd_dir.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8") as log_stream:
                with contextlib.redirect_stdout(log_stream), contextlib.redirect_stderr(log_stream):
                    convert_to_usd(
                        str(asset),
                        str(usd_path),
                        use_whole_mesh=True,
                        joint_limits_are_radians=True,
                    )
            counts = inspect_usd(usd_path, len(parts), expected_joints)
            summary["success"] += 1
            print(f"[{index}/{len(assets)}] OK   {source_name}/{asset_id} {counts}", flush=True)
        except Exception as exc:
            summary["failed"].append(
                {"asset": f"{source_name}/{asset_id}", "error": f"{type(exc).__name__}: {exc}"}
            )
            print(
                f"[{index}/{len(assets)}] FAIL {source_name}/{asset_id}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
