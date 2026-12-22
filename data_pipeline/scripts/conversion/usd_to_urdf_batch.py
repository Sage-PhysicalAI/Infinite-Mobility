#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as _dt
import subprocess
import sys
from enum import Enum, auto
from pathlib import Path
from typing import List, Set, Tuple


def _now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _out_dir_for_usd(*, base_dir: Path, save_path: Path, usd_path: Path) -> Path:
    """
    Mirror directory layout: save_path / <usd_parent relative to base_dir>.

    Example:
      base_dir=/path/to/usd
      usd=/path/to/usd/cabinet/002/2_refined.usd
      -> save_path/cabinet/002/
    """
    usd_abs = usd_path.resolve()
    rel_parent = usd_abs.parent.relative_to(base_dir)
    return save_path / rel_parent


def _usd_rel_to_base(usd_path: Path, *, base_dir: Path) -> str:
    return usd_path.resolve().relative_to(base_dir).as_posix()


def _object_id(usd_path: Path, *, base_dir: Path) -> str:
    """Human-readable id: USD parent path relative to base_dir."""
    usd_abs = usd_path.resolve()
    return usd_abs.parent.relative_to(base_dir).as_posix()


def _is_already_processed(out_dir: Path) -> bool:
    urdf_path = out_dir / "scene.urdf"
    return urdf_path.is_file() and urdf_path.stat().st_size > 0


def _error_reason(proc: subprocess.CompletedProcess[str]) -> str:
    text = (proc.stderr or "").strip() or (proc.stdout or "").strip()
    if not text:
        return f"non-zero exit code {proc.returncode}"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else f"non-zero exit code {proc.returncode}"


def _append_failure_log(
    log_path: Path,
    *,
    obj_id: str,
    usd_path: Path,
    out_dir: Path,
    reason: str,
    cmd: list[str],
    proc: subprocess.CompletedProcess[str],
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(f"time: {_now_iso()}\n")
        f.write(f"id: {obj_id}\n")
        f.write(f"path: {usd_path}\n")
        f.write(f"out_dir: {out_dir}\n")
        f.write(f"reason: {reason}\n")
        f.write(f"returncode: {proc.returncode}\n")
        f.write("cmd:\n")
        f.write("  " + " ".join(cmd) + "\n")
        f.write("\n--- stdout ---\n")
        f.write(proc.stdout or "")
        if proc.stdout and not proc.stdout.endswith("\n"):
            f.write("\n")
        f.write("\n--- stderr ---\n")
        f.write(proc.stderr or "")
        if proc.stderr and not proc.stderr.endswith("\n"):
            f.write("\n")
        f.write("\n")


class PreflightResult(Enum):
    OK = auto()
    OPEN_FAIL = auto()
    NO_LINKS = auto()
    FIXED_ONLY = auto()
    BAD_BODY = auto()


def _preflight_usd(usd_path: Path, *, mod) -> Tuple[PreflightResult, str]:
    """
    Returns (result, detail_message for logging).
    mod: loaded usd_to_urdf_single_final module (has pxr deps).
    """
    stage = mod.Usd.Stage.Open(str(usd_path))
    if stage is None:
        return PreflightResult.OPEN_FAIL, "failed to open USD stage"

    link_prims = mod.find_link_xforms(stage)
    if not link_prims:
        return PreflightResult.NO_LINKS, "no link Xforms found (find_link_xforms empty)"

    path_to_link: Set = {lp.GetPath() for lp in link_prims}

    def _is_joint_prim(type_name: str) -> bool:
        return bool(type_name) and "Joint" in type_name

    has_prismatic_or_revolute = False
    for prim in mod.Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.IsValid():
            continue
        tn = prim.GetTypeName() or ""
        if not _is_joint_prim(tn):
            continue
        t = tn.lower()
        if "prismaticjoint" in t or "revolutejoint" in t:
            has_prismatic_or_revolute = True

        b0, b1 = mod.get_body_prims(stage, prim)
        if not b0 or not b1:
            return PreflightResult.BAD_BODY, f"{prim.GetPath()}: missing physics:body0/body1 target"

        p0, p1 = b0.GetPath(), b1.GetPath()
        t = tn.lower()

        if "prismaticjoint" in t or "revolutejoint" in t:
            if p0 not in path_to_link or p1 not in path_to_link:
                return PreflightResult.BAD_BODY, (
                    f"{prim.GetPath()}: body0/body1 not among link Xforms "
                    f"(body0={p0}, body1={p1})"
                )
        elif "fixedjoint" in t:
            if p1 not in path_to_link:
                return PreflightResult.BAD_BODY, f"{prim.GetPath()}: body1 not a link Xform ({p1})"
            if p0 not in path_to_link:
                # root fixed: body0 often points to container / base, not a named link Xform
                pass
        else:
            if p0 not in path_to_link or p1 not in path_to_link:
                return PreflightResult.BAD_BODY, (
                    f"{prim.GetPath()}: body0/body1 not among link Xforms ({p0}, {p1})"
                )

    if not has_prismatic_or_revolute:
        return PreflightResult.FIXED_ONLY, "no PhysicsPrismaticJoint / PhysicsRevoluteJoint"

    return PreflightResult.OK, ""


def _load_single_final_module(single_script: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("usd_to_urdf_single_final", single_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {single_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_summary(
    path: Path,
    *,
    base_dir: Path,
    save_path: Path,
    fixed_only: List[str],
    bad_body: List[str],
    convert_failed: List[Tuple[str, str]],
    n_ok: int,
    n_skipped_existing: int,
    n_not_under_base: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(f"time: {_now_iso()}\n")
        f.write(f"base_dir: {base_dir}\n")
        f.write(f"save_path: {save_path}\n\n")

        f.write("=" * 80 + "\n")
        f.write("1) Only fixed joints (no Prismatic / Revolute USD joints) — skipped\n")
        f.write(f"count: {len(fixed_only)}\n")
        for rel in fixed_only:
            f.write(f"  {rel}\n")
        f.write("\n")

        f.write("=" * 80 + "\n")
        f.write(
            "2) Bad joint body mapping (missing body0/body1 or not pointing to link Xforms) — skipped\n"
        )
        f.write(f"count: {len(bad_body)}\n")
        for rel in bad_body:
            f.write(f"  {rel}\n")
        f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("3) Conversion failed (subprocess) — skipped\n")
        f.write(f"count: {len(convert_failed)}\n")
        for rel, reason in convert_failed:
            f.write(f"  {rel}\n")
            f.write(f"    reason: {reason}\n")
        f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("Summary counts\n")
        f.write(f"  converted_ok: {n_ok}\n")
        f.write(f"  skipped_existing_scene_urdf: {n_skipped_existing}\n")
        f.write(f"  skipped_not_under_base_dir: {n_not_under_base}\n")
        f.write(f"  skipped_fixed_only: {len(fixed_only)}\n")
        f.write(f"  skipped_bad_body: {len(bad_body)}\n")
        f.write(f"  skipped_convert_failed: {len(convert_failed)}\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Batch converter: recursively find .usd under base_dir, preflight (fixed-only / bad bodies),\n"
            "then convert via usd_to_urdf_single_final.py into save_path/ mirroring relative paths.\n"
            "Writes usd_to_urdf_batch_summary.log under save_path. Per-failure details in error log."
        )
    )
    parser.add_argument("--base-dir", required=True, help="Root directory to traverse recursively.")
    parser.add_argument("--save-path", required=True, help="Root directory to store outputs.")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Pass through to usd_to_urdf_single_final.py to disable FK verification.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess even if save_path/<mirrored-path>/scene.urdf already exists.",
    )
    parser.add_argument(
        "--error-log",
        default=None,
        help="Optional path for subprocess failure details (default: <save-path>/usd_to_urdf_batch_errors.log).",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_dir).resolve()
    save_path = Path(args.save_path).resolve()

    if not base_dir.is_dir():
        print(f"base_dir is not a directory: {base_dir}", file=sys.stderr)
        return 2

    save_path.mkdir(parents=True, exist_ok=True)

    error_log = Path(args.error_log).resolve() if args.error_log else (save_path / "usd_to_urdf_batch_errors.log")
    summary_log = save_path / "usd_to_urdf_batch_summary.log"

    single_script = Path(__file__).with_name("usd_to_urdf_single_final.py").resolve()
    if not single_script.is_file():
        print(f"Single-object script not found: {single_script}", file=sys.stderr)
        return 2

    try:
        mod = _load_single_final_module(single_script)
    except Exception as e:
        print(f"Failed to load {single_script}: {e}", file=sys.stderr)
        return 2

    usd_files = sorted(base_dir.rglob("*.usd"))
    if not usd_files:
        print(f"No .usd files found under: {base_dir}", file=sys.stderr)
        return 1

    fixed_only: List[str] = []
    bad_body: List[str] = []
    convert_failed: List[Tuple[str, str]] = []
    n_ok = 0
    n_skipped_existing = 0
    n_not_under_base = 0

    for usd_path in usd_files:
        if not usd_path.is_file():
            continue

        try:
            usd_rel = _usd_rel_to_base(usd_path, base_dir=base_dir)
        except ValueError:
            n_not_under_base += 1
            print(f"[skip] USD not under base_dir: {usd_path}", file=sys.stderr)
            continue

        try:
            out_dir = _out_dir_for_usd(base_dir=base_dir, save_path=save_path, usd_path=usd_path)
        except ValueError:
            n_not_under_base += 1
            print(f"[skip] USD not under base_dir: {usd_path}", file=sys.stderr)
            continue

        obj_id = _object_id(usd_path, base_dir=base_dir)

        try:
            pre, detail = _preflight_usd(usd_path, mod=mod)
        except Exception as e:
            convert_failed.append((usd_rel, f"preflight exception: {e}"))
            print(f"[fail] preflight {usd_rel}: {e}", file=sys.stderr)
            continue

        if pre == PreflightResult.FIXED_ONLY:
            fixed_only.append(usd_rel)
            print(f"[skip-fixed-only] {usd_rel}")
            continue
        if pre == PreflightResult.BAD_BODY:
            bad_body.append(usd_rel)
            print(f"[skip-bad-body] {usd_rel} ({detail})")
            continue
        if pre == PreflightResult.OPEN_FAIL:
            convert_failed.append((usd_rel, detail))
            print(f"[fail-open] {usd_rel}: {detail}", file=sys.stderr)
            continue
        if pre == PreflightResult.NO_LINKS:
            convert_failed.append((usd_rel, detail))
            print(f"[fail-no-links] {usd_rel}: {detail}", file=sys.stderr)
            continue

        if not args.overwrite and _is_already_processed(out_dir):
            n_skipped_existing += 1
            print(f"[skip] id={obj_id} (scene.urdf exists): {out_dir}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [sys.executable, str(single_script), "--usd", str(usd_path), "--out-dir", str(out_dir)]
        if args.no_verify:
            cmd.append("--no-verify")

        proc = subprocess.run(cmd, text=True, capture_output=True)
        if proc.returncode != 0:
            reason = _error_reason(proc)
            convert_failed.append((usd_rel, reason))
            _append_failure_log(
                error_log,
                obj_id=obj_id,
                usd_path=usd_path,
                out_dir=out_dir,
                reason=reason,
                cmd=cmd,
                proc=proc,
            )
            print(f"[fail] id={obj_id} path={usd_path}\n       reason: {reason}", file=sys.stderr)
            continue

        n_ok += 1
        sys.stdout.write(proc.stdout or "")
        print(f"[ok] id={obj_id} -> {out_dir}")

    _write_summary(
        summary_log,
        base_dir=base_dir,
        save_path=save_path,
        fixed_only=sorted(fixed_only),
        bad_body=sorted(bad_body),
        convert_failed=convert_failed,
        n_ok=n_ok,
        n_skipped_existing=n_skipped_existing,
        n_not_under_base=n_not_under_base,
    )

    print(
        f"Batch finished. total_usd_files={len(usd_files)} ok={n_ok} "
        f"skipped_existing={n_skipped_existing} skipped_fixed_only={len(fixed_only)} "
        f"skipped_bad_body={len(bad_body)} failed_convert={len(convert_failed)} "
        f"not_under_base={n_not_under_base}"
    )
    print(f"Summary: {summary_log}")
    if convert_failed:
        print(f"Subprocess failures also logged to: {error_log}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
