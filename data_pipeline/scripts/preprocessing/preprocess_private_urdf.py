#!/usr/bin/env python3
"""
Preprocess private_data_urdf (and similar layouts) with recursive URDF discovery.

Each package is any directory under --base-dir that contains scene.urdf (or
mobility.urdf) and parts/, at arbitrary nesting depth.

Output layout:
  <out-dir>/<rel_key>/group_*/<idx>.obj
  <out-dir>/<rel_key>/obj_info.json
  <out-dir>/origin_info.json

Example:
  python preprocess_private_urdf.py \\
    --base-dir /path/to/source_urdf \\
    --out-dir /path/to/processed_assets
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional

from urdf_package_discovery import discover_urdf_packages_recursive, filter_packages


def make_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess URDF packages under private_data_urdf (recursive discovery)."
    )
    parser.add_argument(
        "--base-dir",
        "-i",
        type=Path,
        required=True,
        help="Input root, e.g. .../private_data_urdf",
    )
    parser.add_argument(
        "--out-dir",
        "-o",
        type=Path,
        required=True,
        help="Output root; each package -> <out-dir>/<rel_key>/",
    )
    parser.add_argument(
        "--objects",
        nargs="*",
        default=None,
        help="Only rel_key or leaf folder name (e.g. '11' or '麦克风/9')",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip if <out-dir>/<rel_key>/obj_info.json exists",
    )
    parser.add_argument(
        "--no-require-parts",
        action="store_true",
        help="Allow packages without a parts/ directory",
    )
    parser.add_argument(
        "--axis",
        type=str,
        default="x",
        choices=["x", "y", "z", "X", "Y", "Z"],
    )
    parser.add_argument(
        "--degree",
        type=float,
        default=0.0,
        help="Extra rotation in degrees (0 = no extra rotation beyond base X-90)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N packages (for testing)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List discovered packages only, do not preprocess",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = make_args(argv)
    base_dir = args.base_dir.resolve()
    out_dir = args.out_dir.resolve()

    packages = discover_urdf_packages_recursive(
        base_dir,
        require_parts=not args.no_require_parts,
    )
    packages = filter_packages(packages, args.objects)
    if args.limit is not None:
        packages = packages[: args.limit]

    if not packages:
        print(f"No URDF packages found under {base_dir}")
        return 1

    print(f"Discovered {len(packages)} URDF package(s) under {base_dir}")
    if args.dry_run:
        for pkg in packages[:50]:
            print(f"  {pkg.rel_key} -> {pkg.urdf_path}")
        if len(packages) > 50:
            print(f"  ... and {len(packages) - 50} more")
        return 0

    # Discovery and --dry-run only need the standard library.
    from preprocess_demo import process_one_package

    out_dir.mkdir(parents=True, exist_ok=True)
    origin_info: Dict = {}
    ok_count = 0
    skip_count = 0
    fail_count = 0

    for pkg in packages:
        json_marker = out_dir / pkg.rel_key / "obj_info.json"
        if args.skip_existing and json_marker.is_file():
            print(f"[skip-existing] {pkg.rel_key}")
            skip_count += 1
            continue

        try:
            if process_one_package(
                obj_name=pkg.rel_key,
                obj_path=pkg.package_dir,
                obj_urdf_path=pkg.urdf_path,
                base_dir=base_dir,
                out_dir=out_dir,
                axis=args.axis,
                degree=args.degree,
                origin_info=origin_info,
            ):
                ok_count += 1
            else:
                fail_count += 1
        except Exception as e:
            print(f"[fail] {pkg.rel_key}: {e}")
            traceback.print_exc()
            if pkg.rel_key not in origin_info:
                origin_info[pkg.rel_key] = {"original_obj_id": pkg.rel_key, "meshes": {}}
            fail_count += 1

    if origin_info:
        origin_info_path = out_dir / "origin_info.json"
        with open(origin_info_path, "w", encoding="utf-8") as f:
            json.dump(origin_info, f, indent=2, ensure_ascii=False)
        print(f"\nWrote origin_info.json ({len(origin_info)} objects): {origin_info_path}")

    print(
        f"\nDone: ok={ok_count} skip={skip_count} fail={fail_count} total={len(packages)}"
    )
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
