#!/usr/bin/env python3
"""Discover URDF packages (scene.urdf + parts/) recursively under a data root."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

URDF_FILENAMES: Tuple[str, ...] = ("mobility.urdf", "scene.urdf")

SKIP_DIR_NAMES = frozenset(
    {
        "parts",
        "whole",
        "multiview",
        "whole_multiview",
        "whole_multiview_with_axis",
        "whole_gifs",
        "whole_gifs_with_axis",
        "__pycache__",
        ".git",
    }
)


@dataclass(frozen=True)
class UrdfPackage:
    """One preprocess/merge unit: directory that contains URDF + parts/."""

    rel_key: str
    package_dir: Path
    urdf_path: Path

    @property
    def parts_dir(self) -> Path:
        return self.package_dir / "parts"


def _pick_urdf_in_dir(directory: Path) -> Optional[Path]:
    for name in URDF_FILENAMES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def discover_urdf_packages_recursive(
    base_dir: Path,
    *,
    require_parts: bool = True,
) -> List[UrdfPackage]:
    """
  Recursively find URDF packages under ``base_dir``.

  A package is a folder containing ``scene.urdf`` or ``mobility.urdf`` and
  (by default) a sibling ``parts/`` directory. ``rel_key`` is the path relative
  to ``base_dir`` using forward slashes, e.g. ``麦克风/9``.
  """
    base_dir = base_dir.resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(f"base_dir is not a directory: {base_dir}")

    found: dict[str, UrdfPackage] = {}

    for urdf_path in sorted(base_dir.rglob("scene.urdf")):
        _register_package(found, base_dir, urdf_path, require_parts=require_parts)

    for urdf_path in sorted(base_dir.rglob("mobility.urdf")):
        _register_package(found, base_dir, urdf_path, require_parts=require_parts)

    packages = [found[k] for k in sorted(found.keys())]
    return packages


def _register_package(
    found: dict[str, UrdfPackage],
    base_dir: Path,
    urdf_path: Path,
    *,
    require_parts: bool,
) -> None:
    package_dir = urdf_path.parent.resolve()
    try:
        rel = package_dir.relative_to(base_dir)
    except ValueError:
        return

    rel_key = rel.as_posix()
    if not rel_key:
        return

    if require_parts and not (package_dir / "parts").is_dir():
        return

    preferred = _pick_urdf_in_dir(package_dir)
    if preferred is None:
        return

    existing = found.get(rel_key)
    if existing is not None:
        if existing.urdf_path.name == "mobility.urdf":
            return
        if preferred.name == "mobility.urdf":
            found[rel_key] = UrdfPackage(rel_key=rel_key, package_dir=package_dir, urdf_path=preferred)
        return

    found[rel_key] = UrdfPackage(
        rel_key=rel_key,
        package_dir=package_dir,
        urdf_path=preferred,
    )


def discover_processed_packages(processed_dir: Path) -> List[Path]:
    """
    Find all processed object directories that contain ``obj_info.json``.

  Skips ``origin_info.json`` parent and known non-object folders.
  """
    processed_dir = processed_dir.resolve()
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"processed_dir is not a directory: {processed_dir}")

    out: List[Path] = []
    for json_path in sorted(processed_dir.rglob("obj_info.json")):
        obj_dir = json_path.parent
        if obj_dir == processed_dir:
            continue
        if obj_dir.name in SKIP_DIR_NAMES:
            continue
        out.append(obj_dir)
    return out


def filter_packages(
    packages: Sequence[UrdfPackage],
    objects: Optional[Sequence[str]] = None,
) -> List[UrdfPackage]:
    if not objects:
        return list(packages)
    allow = set(objects)

    def _match(pkg: UrdfPackage) -> bool:
        if pkg.rel_key in allow:
            return True
        return pkg.package_dir.name in allow

    return [p for p in packages if _match(p)]
