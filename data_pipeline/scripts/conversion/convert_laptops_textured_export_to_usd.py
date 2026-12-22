#!/usr/bin/env python3
"""Batch-convert textured generated laptop assets to per-object USD folders."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import traceback
from pathlib import Path

from pxr import Usd

from convert_to_usd_final_version import convert_to_usd


def inspect_usd(path: Path) -> dict:
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"USD cannot be opened: {path}")
    counts = {"meshes": 0, "materials": 0, "joints": 0}
    for prim in stage.Traverse():
        type_name = prim.GetTypeName()
        if type_name == "Mesh":
            counts["meshes"] += 1
        elif type_name == "Material":
            counts["materials"] += 1
        elif type_name in {
            "PhysicsFixedJoint",
            "PhysicsRevoluteJoint",
            "PhysicsPrismaticJoint",
        }:
            counts["joints"] += 1
    if counts["meshes"] == 0 or counts["materials"] == 0 or counts["joints"] == 0:
        raise ValueError(f"Incomplete USD {path}: {counts}")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--override", action="store_true")
    args = parser.parse_args()

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    asset_dirs = sorted(
        path for path in input_root.iterdir()
        if path.is_dir() and (path / "annotation.json").is_file()
    )
    if args.limit is not None:
        asset_dirs = asset_dirs[: args.limit]

    summary = {"total": len(asset_dirs), "success": 0, "skipped_valid": 0, "failed": []}
    for index, asset_dir in enumerate(asset_dirs, 1):
        asset_id = asset_dir.name
        usd_dir = output_root / asset_id / "usd"
        usd_path = usd_dir / f"{asset_id}.usd"
        log_path = usd_dir / "conversion.log"
        try:
            if usd_path.is_file() and not args.override:
                counts = inspect_usd(usd_path)
                summary["skipped_valid"] += 1
                print(f"[{index}/{len(asset_dirs)}] SKIP {asset_id} {counts}", flush=True)
                continue

            annotation = json.loads((asset_dir / "annotation.json").read_text(encoding="utf-8"))
            expected_parts = len(annotation.get("parts", []))
            if expected_parts == 0:
                raise ValueError("annotation.json contains no parts")
            usd_dir.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8") as log_stream:
                with contextlib.redirect_stdout(log_stream), contextlib.redirect_stderr(log_stream):
                    convert_to_usd(str(asset_dir), str(usd_path))
            counts = inspect_usd(usd_path)
            if counts["meshes"] != expected_parts:
                raise ValueError(
                    f"Mesh count {counts['meshes']} does not match annotation parts {expected_parts}"
                )
            summary["success"] += 1
            print(f"[{index}/{len(asset_dirs)}] OK   {asset_id} {counts}", flush=True)
        except Exception as exc:
            summary["failed"].append(
                {"asset": asset_id, "error": f"{type(exc).__name__}: {exc}"}
            )
            print(f"[{index}/{len(asset_dirs)}] FAIL {asset_id}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "conversion_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
