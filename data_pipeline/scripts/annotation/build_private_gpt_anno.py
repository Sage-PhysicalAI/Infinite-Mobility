#!/usr/bin/env python3
"""
Build gpt_anno.json for processed_private_data packages (recursive).

Eligible package: directory with obj_info.json and multiview/*_RGB.png.
Output: <processed-dir>/<rel_key>/gpt_anno.json

- category + part labels: from USD (root_{category}, semantic Xform under each link)
- normalized_dim: whole/part mesh bbox from whole.obj
- parent joint fields: from obj_info.json
- No mass, density, Damping_D, Stiffness_K
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_autolab_annotation import (  # noqa: E402
    bbox_size_from_vertices,
    format_dimension,
    link_semantic_label,
    list_link_names,
    obj_info_part_fields,
    read_obj_vertices,
    resolve_link_prim,
    whole_obj_path,
)
from pxr import Usd  # noqa: E402
from preprocessing.urdf_package_discovery import discover_processed_packages  # noqa: E402

PIPELINE_DIR = SCRIPTS_DIR.parent
DEFAULT_LOG_DIR = PIPELINE_DIR / "logs"
CATEGORY_OVERRIDES_PATH = PIPELINE_DIR / "configs" / "private_gpt_anno_category_overrides.json"
CATEGORY_EXCLUDE_PATH = PIPELINE_DIR / "configs" / "private_gpt_anno_exclude.json"
GPT_ANNO_FILENAME = "gpt_anno.json"


def load_category_overrides(path: Path = CATEGORY_OVERRIDES_PATH) -> Dict[str, str]:
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: str(v).lower() for k, v in raw.items()}


def load_category_exclude(path: Path = CATEGORY_EXCLUDE_PATH) -> frozenset[str]:
    if not path.is_file():
        return frozenset()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return frozenset(data)
    if isinstance(data, dict) and "exclude" in data:
        return frozenset(data["exclude"])
    return frozenset()


def setup_logger(log_path: Optional[Path] = None) -> logging.Logger:
    logger = logging.getLogger("build_private_gpt_anno")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_path is not None:
        log_path = log_path.resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def find_usd_file(usd_object_dir: Path) -> Optional[Path]:
    if not usd_object_dir.is_dir():
        return None
    usds = sorted(usd_object_dir.glob("*.usd"))
    if not usds:
        return None
    if len(usds) == 1:
        return usds[0]
    refined = [p for p in usds if p.name.lower().endswith("_refined.usd")]
    return refined[0] if refined else None


def category_from_usd(usd_path: Path) -> Optional[str]:
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return None
    root = stage.GetDefaultPrim()
    if not root or not root.IsValid():
        return None
    name = root.GetName()
    if not name.startswith("root_"):
        return None
    return name[len("root_") :].lower()


def package_has_multiview_rgb(package_dir: Path, min_rgb: int = 1) -> bool:
    mv = package_dir / "multiview"
    if not mv.is_dir():
        return False
    return len(list(mv.glob("*_RGB.png"))) >= min_rgb


def discover_ready_packages(processed_dir: Path, min_rgb: int = 1) -> List[Path]:
    out: List[Path] = []
    for pkg in discover_processed_packages(processed_dir):
        if not package_has_multiview_rgb(pkg, min_rgb=min_rgb):
            continue
        out.append(pkg)
    return out


def _match_object(obj_dir: Path, processed_dir: Path, objects: List[str]) -> bool:
    rel = obj_dir.relative_to(processed_dir).as_posix()
    for token in objects:
        if rel == token or rel.endswith("/" + token) or obj_dir.name == token:
            return True
    return False


def build_gpt_anno_for_package(
    package_dir: Path,
    usd_dir: Path,
    *,
    rel_key: str,
    logger: logging.Logger,
    category_override: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    obj_info_path = package_dir / "obj_info.json"
    if not obj_info_path.is_file():
        return None

    with open(obj_info_path, "r", encoding="utf-8") as f:
        obj_info = json.load(f)

    link_names = list_link_names(package_dir, obj_info)
    if not link_names:
        logger.warning("跳过 %s: 无有效 link (whole.obj + obj_info)", rel_key)
        return None

    usd_path = find_usd_file(usd_dir)
    if usd_path is None:
        logger.warning("跳过 %s: 未找到 USD (%s)", rel_key, usd_dir)
        return None

    if category_override is not None:
        category = category_override.lower()
    else:
        category = category_from_usd(usd_path)
        if not category:
            logger.warning(
                "跳过 %s: USD 无 root_{category} default prim (%s)", rel_key, usd_path
            )
            return None

    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root or not root.IsValid():
        logger.warning("跳过 %s: USD 无 default prim", rel_key)
        return None

    all_verts: List[np.ndarray] = []
    parts: List[Dict[str, Any]] = []

    for link_name in link_names:
        whole_path = whole_obj_path(package_dir, link_name)
        verts = read_obj_vertices(whole_path)
        if verts.shape[0] > 0:
            all_verts.append(verts)

        part_size = bbox_size_from_vertices(verts)
        if part_size is None:
            part_dim = "0.000*0.000*0.000"
        else:
            part_dim = format_dimension(part_size, 3)

        link_prim = resolve_link_prim(stage, root, link_name)
        if link_prim is None or not link_prim.IsValid():
            logger.warning(
                "警告 %s/%s: USD 中未找到 link prim，跳过该 part", rel_key, link_name
            )
            continue

        label = link_semantic_label(link_prim).lower()

        part_entry: Dict[str, Any] = {
            "label": label,
            "name": link_name,
            "normalized_dim": part_dim,
            "parent_link": None,
            "parent_joint_type": None,
            "parent_joint_xyz": [0.0, 0.0, 0.0],
            "parent_joint_rpy": [0.0, 0.0, 0.0],
            "parent_joint_limit": {},
            "parent_joint_position_world_xyz": [0.0, 0.0, 0.0],
            "parent_joint_position_world_rpy": [0.0, 0.0, 0.0],
            "axis": [0.0, 0.0, 1.0],
            "axis_world": [0.0, 0.0, 1.0],
        }

        if link_name in obj_info:
            part_entry.update(obj_info_part_fields(obj_info[link_name]))

        parts.append(part_entry)

    if not parts:
        logger.warning("跳过 %s: 无有效 parts", rel_key)
        return None

    if all_verts:
        merged = np.vstack(all_verts)
        whole_size = bbox_size_from_vertices(merged)
        obj_dim = (
            format_dimension(whole_size, 3)
            if whole_size is not None
            else "0.000*0.000*0.000"
        )
    else:
        obj_dim = "0.000*0.000*0.000"

    return {
        "category": category,
        "normalized_dim": obj_dim,
        "asset_type": "articulation",
        "usd_material_softlink": False,
        "parts": parts,
    }


def make_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build gpt_anno.json under processed_private_data.")
    p.add_argument(
        "--processed-dir",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--usd-dir",
        type=Path,
        required=True,
        help="USD root; rel_key mirrors processed-dir layout",
    )
    p.add_argument("--objects", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip if gpt_anno.json already exists",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--min-rgb",
        type=int,
        default=1,
        help="Minimum *_RGB.png count in multiview/",
    )
    p.add_argument(
        "--log-path",
        type=Path,
        default=None,
        help="Log file path (default: <pipeline>/logs/build_private_gpt_anno_<timestamp>.log)",
    )
    p.add_argument(
        "--no-log-file",
        action="store_true",
        help="Only print to stdout, do not write log file",
    )
    p.add_argument(
        "--log-every",
        type=int,
        default=20,
        help="Print progress summary every N packages (0=disable)",
    )
    p.add_argument(
        "--overrides-only",
        action="store_true",
        help="Only process rel_keys in private_gpt_anno_category_overrides.json",
    )
    p.add_argument(
        "--overrides-json",
        type=Path,
        default=CATEGORY_OVERRIDES_PATH,
        help="Manual category overrides (rel_key -> category)",
    )
    p.add_argument(
        "--exclude-json",
        type=Path,
        default=CATEGORY_EXCLUDE_PATH,
        help="rel_keys to skip and delete existing gpt_anno.json",
    )
    return p.parse_args(argv)


def _default_log_path() -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_LOG_DIR / f"build_private_gpt_anno_{ts}.log"


def main(argv: Optional[List[str]] = None) -> int:
    args = make_args(argv)
    processed_dir = args.processed_dir.resolve()
    usd_dir = args.usd_dir.resolve()

    log_path: Optional[Path] = None
    if not args.no_log_file:
        log_path = (args.log_path or _default_log_path()).resolve()

    logger = setup_logger(log_path)
    started = time.time()
    category_overrides = load_category_overrides(args.overrides_json.resolve())
    category_exclude = load_category_exclude(args.exclude_json.resolve())

    logger.info("=== build_private_gpt_anno start ===")
    logger.info("processed_dir=%s", processed_dir)
    logger.info("usd_dir=%s", usd_dir)
    logger.info(
        "category overrides=%d exclude=%d overrides_only=%s",
        len(category_overrides),
        len(category_exclude),
        args.overrides_only,
    )
    if log_path is not None:
        logger.info("log_path=%s", log_path)

    logger.info("Discovering packages (obj_info + multiview RGB)...")
    t0 = time.time()
    packages = discover_ready_packages(processed_dir, min_rgb=args.min_rgb)
    logger.info("Discovered %d ready package(s) in %.1fs", len(packages), time.time() - t0)

    if args.overrides_only:
        allow = set(category_overrides.keys())
        packages = [
            d for d in packages if d.relative_to(processed_dir).as_posix() in allow
        ]
        logger.info("After --overrides-only filter: %d", len(packages))

    if args.objects:
        packages = [d for d in packages if _match_object(d, processed_dir, args.objects)]
        logger.info("After --objects filter: %d", len(packages))
    if args.limit is not None:
        packages = packages[: args.limit]
        logger.info("After --limit: %d", len(packages))

    if not packages:
        logger.error("No ready packages under %s", processed_dir)
        return 1

    if args.dry_run:
        logger.info("Dry-run mode (%d packages)", len(packages))
        for pkg in packages[:50]:
            rel = pkg.relative_to(processed_dir).as_posix()
            n_rgb = len(list((pkg / "multiview").glob("*_RGB.png")))
            usd_p = find_usd_file(usd_dir / rel)
            cat = category_from_usd(usd_p) if usd_p else None
            logger.info(
                "  %s  rgb=%d  usd=%s  category=%s",
                rel,
                n_rgb,
                usd_p.name if usd_p else None,
                cat,
            )
        if len(packages) > 50:
            logger.info("  ... and %d more", len(packages) - 50)
        return 0

    ok, skip, fail, excluded = 0, 0, 0, 0
    total = len(packages)
    for idx, package_dir in enumerate(packages, start=1):
        rel_key = package_dir.relative_to(processed_dir).as_posix()
        out_path = package_dir / GPT_ANNO_FILENAME

        if rel_key in category_exclude:
            if out_path.is_file():
                out_path.unlink()
                logger.info("[%d/%d][exclude-delete] %s", idx, total, rel_key)
            else:
                logger.info("[%d/%d][exclude-skip] %s", idx, total, rel_key)
            excluded += 1
            continue

        category_override = category_overrides.get(rel_key)
        force_write = category_override is not None

        if args.skip_existing and out_path.is_file() and not force_write:
            logger.info("[%d/%d][skip-existing] %s", idx, total, rel_key)
            skip += 1
            if args.log_every > 0 and idx % args.log_every == 0:
                logger.info(
                    "Progress: %d/%d ok=%d skip=%d fail=%d",
                    idx,
                    total,
                    ok,
                    skip,
                    fail,
                )
            continue

        if category_override:
            logger.info(
                "[%d/%d] >>> %s (category override=%s)",
                idx,
                total,
                rel_key,
                category_override,
            )
        else:
            logger.info("[%d/%d] >>> %s", idx, total, rel_key)
        ann = build_gpt_anno_for_package(
            package_dir,
            usd_dir / rel_key,
            rel_key=rel_key,
            logger=logger,
            category_override=category_override,
        )
        if ann is None:
            logger.error("[%d/%d][fail] %s", idx, total, rel_key)
            fail += 1
            if args.log_every > 0 and idx % args.log_every == 0:
                logger.info(
                    "Progress: %d/%d ok=%d skip=%d fail=%d",
                    idx,
                    total,
                    ok,
                    skip,
                    fail,
                )
            continue

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(ann, f, indent=2, ensure_ascii=False)
        logger.info(
            "[%d/%d][ok] %s -> %s (category=%s, parts=%d)",
            idx,
            total,
            rel_key,
            out_path,
            ann["category"],
            len(ann["parts"]),
        )
        ok += 1

        if args.log_every > 0 and idx % args.log_every == 0:
            logger.info(
                "Progress: %d/%d ok=%d skip=%d fail=%d elapsed=%.1fs",
                idx,
                total,
                ok,
                skip,
                fail,
                time.time() - started,
            )

    elapsed = time.time() - started
    logger.info(
        "=== Done: ok=%d skip=%d fail=%d excluded=%d total=%d elapsed=%.1fs ===",
        ok,
        skip,
        fail,
        excluded,
        total,
        elapsed,
    )
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
