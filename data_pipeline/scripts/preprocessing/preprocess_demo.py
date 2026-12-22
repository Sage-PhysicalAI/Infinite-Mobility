#!/usr/bin/env python3
"""
Preprocess URDF packages in autolab_art_urdf layout for the Infinite-Mobility pipeline.

Input (base_dir):
    <base_dir>/oscilloscope/scene.urdf
    <base_dir>/oscilloscope/parts/*.obj

Output (out_dir):
    <out_dir>/oscilloscope/<link>/<idx>.obj
    <out_dir>/oscilloscope/obj_info.json
    <out_dir>/origin_info.json

Processing logic is shared with the bundled preprocess_IM.py.
Requires bpy as a normal Python package (import bpy). Example:
    python preprocess_demo.py \
        --base-dir /path/to/source_urdf \
        --out-dir /path/to/processed_assets
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# preprocess_IM.py is shipped next to this file and contains the shared mesh
# and coordinate-transform helpers used by this entry point.
import preprocess_IM as pim  # noqa: E402

R = pim.R
create_translation_matrix = pim.create_translation_matrix
create_rotation_matrix = pim.create_rotation_matrix
get_world_pose = pim.get_world_pose
transform_relative_to_world = pim.transform_relative_to_world
re_calc_normals_with_transform = pim.re_calc_normals_with_transform
convert_ndarrays_to_lists = pim.convert_ndarrays_to_lists
_axis_str_to_rotation_matrix = pim._axis_str_to_rotation_matrix
_compute_object_aabb_center_from_urdf_meshes = pim._compute_object_aabb_center_from_urdf_meshes


def preserve_obj_material_sidecars(
    source_obj: Path,
    output_obj: Path,
    output_object_dir: Path,
) -> int:
    """Preserve OBJ UV/material links and copy PBR textures after Blender export."""
    source_lines = source_obj.read_text(encoding="utf-8", errors="replace").splitlines()
    mtllib_line = next((line for line in source_lines if line.startswith("mtllib ")), None)
    if mtllib_line is None:
        return 0

    source_mtl = source_obj.parent / mtllib_line.split(maxsplit=1)[1].strip()
    if not source_mtl.is_file():
        raise FileNotFoundError(f"OBJ 引用的 MTL 不存在: {source_mtl}")

    output_lines = output_obj.read_text(encoding="utf-8", errors="replace").splitlines()
    source_has_uv = any(line.startswith("vt ") for line in source_lines)
    output_has_uv = any(line.startswith("vt ") for line in output_lines)
    if source_has_uv and not output_has_uv:
        raise RuntimeError(f"Blender 导出后 UV 丢失: {output_obj}")

    mtl_lines = source_mtl.read_text(encoding="utf-8", errors="replace").splitlines()
    material_name = "material_0"
    for line in mtl_lines:
        if line.startswith("newmtl "):
            material_name = line.split(maxsplit=1)[1].strip()
            break

    textures_dir = output_object_dir / "textures"
    copied = 0
    rewritten_mtl: List[str] = []
    map_slots = {"map_Kd": "albedo", "map_Pm": "metallic", "map_Pr": "roughness"}
    for line in mtl_lines:
        pieces = line.split(maxsplit=1)
        if len(pieces) != 2 or pieces[0] not in map_slots:
            rewritten_mtl.append(line)
            continue

        key, texture_ref = pieces
        source_texture = (source_mtl.parent / texture_ref.strip()).resolve()
        if not source_texture.is_file():
            raise FileNotFoundError(f"MTL 引用的贴图不存在: {source_texture}")
        textures_dir.mkdir(parents=True, exist_ok=True)
        target_name = (
            f"{output_obj.parent.name}_{output_obj.stem}_{map_slots[key]}"
            f"{source_texture.suffix or '.png'}"
        )
        target_texture = textures_dir / target_name
        shutil.copy2(source_texture, target_texture)
        rewritten_mtl.append(f"{key} ../textures/{target_name}")
        copied += 1

    output_mtl = output_obj.with_suffix(".mtl")
    output_mtl.write_text("\n".join(rewritten_mtl) + "\n", encoding="utf-8")

    new_obj_lines: List[str] = []
    replaced_mtllib = False
    has_usemtl = False
    for line in output_lines:
        if line.startswith("mtllib "):
            if not replaced_mtllib:
                new_obj_lines.append(f"mtllib {output_mtl.name}")
                replaced_mtllib = True
            continue
        if line.startswith("usemtl "):
            has_usemtl = True
        new_obj_lines.append(line)
    if not replaced_mtllib:
        new_obj_lines.insert(0, f"mtllib {output_mtl.name}")
    if not has_usemtl:
        face_pos = next(
            (idx for idx, line in enumerate(new_obj_lines) if line.startswith("f ")),
            len(new_obj_lines),
        )
        new_obj_lines.insert(face_pos, f"usemtl {material_name}")
    output_obj.write_text("\n".join(new_obj_lines) + "\n", encoding="utf-8")
    return copied


def discover_autolab_packages(base_dir: Path) -> List[Tuple[str, Path, Path]]:
    """
    Discover one-level URDF packages under base_dir (autolab_art_urdf layout).
    Returns list of (folder_name, package_dir, urdf_path).
    """
    if not base_dir.is_dir():
        raise FileNotFoundError(f"base_dir 不存在或不是目录: {base_dir}")

    packages: List[Tuple[str, Path, Path]] = []
    for child in sorted(base_dir.iterdir()):
        if not child.is_dir():
            continue
        urdf_path = child / "mobility.urdf"
        if not urdf_path.is_file():
            urdf_path = child / "scene.urdf"
        if urdf_path.is_file():
            packages.append((child.name, child, urdf_path))
    return packages


def resolve_urdf_path(package_dir: Path) -> Optional[Path]:
    for name in ("mobility.urdf", "scene.urdf"):
        p = package_dir / name
        if p.is_file():
            return p
    return None


def process_one_package(
    obj_name: str,
    obj_path: Path,
    obj_urdf_path: Path,
    base_dir: Path,
    out_dir: Path,
    axis: str,
    degree: float,
    origin_info: Dict,
) -> bool:
    """Process a single URDF package. Returns True on success."""
    out_key = obj_name
    print(f"\n{'=' * 60}")
    print(f"处理物体: {obj_name}")
    print(f"{'=' * 60}")
    print(f"使用 URDF: {obj_urdf_path}")

    try:
        obj_root = ET.parse(obj_urdf_path).getroot()
    except Exception as e:
        print(f"错误: 解析 URDF 失败 ({obj_name}): {e}")
        return False

    all_link_names = set()
    for link in obj_root.findall("link"):
        link_name = link.get("name")
        if link_name:
            all_link_names.add(link_name)
    print(f"URDF 中包含 {len(all_link_names)} 个 link")

    joint_map = {}
    invalid_joints = []
    for joint in obj_root.findall("joint"):
        try:
            joint_name = joint.get("name")
            parent_elem = joint.find("parent")
            child_elem = joint.find("child")
            if parent_elem is None or child_elem is None:
                print(f"警告: 关节 '{joint_name}' 缺少 parent/child，跳过")
                invalid_joints.append(joint_name)
                continue

            parent_link = parent_elem.get("link")
            child_link = child_elem.get("link")
            joint_type = joint.get("type")

            if parent_link is None or child_link is None:
                invalid_joints.append(joint_name)
                continue
            if parent_link not in all_link_names or child_link not in all_link_names:
                invalid_joints.append(joint_name)
                continue

            origin = joint.find("origin")
            if origin is not None:
                try:
                    xyz = [float(c) for c in origin.get("xyz", "0 0 0").split()]
                    rpy = [float(c) for c in origin.get("rpy", "0 0 0").split()]
                    if len(xyz) != 3:
                        xyz = [0.0, 0.0, 0.0]
                    if len(rpy) != 3:
                        rpy = [0.0, 0.0, 0.0]
                except (ValueError, AttributeError):
                    xyz, rpy = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            else:
                xyz, rpy = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]

            limit = joint.find("limit")
            if limit is not None:
                try:
                    lower = float(limit.get("lower", 0.0))
                    upper = float(limit.get("upper", 0.0))
                    effort = float(limit.get("effort", 0.0))
                    velocity = float(limit.get("velocity", 0.0))
                except (ValueError, TypeError):
                    lower = upper = effort = velocity = 0.0
            else:
                lower = upper = effort = velocity = 0.0

            axis_elem = joint.find("axis")
            if axis_elem is not None and axis_elem.get("xyz") is not None:
                try:
                    axis_vals = [float(v) for v in axis_elem.get("xyz").split()]
                    if len(axis_vals) != 3:
                        axis_vals = [0.0, 0.0, 1.0]
                except (ValueError, TypeError):
                    axis_vals = [0.0, 0.0, 1.0]
            else:
                axis_vals = [0.0, 0.0, 1.0]

            joint_map[joint_name] = {
                "parent": parent_link,
                "child": child_link,
                "type": joint_type,
                "xyz": xyz,
                "rpy": rpy,
                "limit": {"lower": lower, "upper": upper, "effort": effort, "velocity": velocity},
                "axis": axis_vals,
            }
        except Exception as e:
            print(f"错误: 处理关节时出错: {e}")
            traceback.print_exc()

    print(f"成功解析 {len(joint_map)} 个有效关节")

    obj_mesh_dict = {}
    links_without_joints = []
    obj_path_str = str(obj_path)

    for link in obj_root.findall("link"):
        try:
            link_name = link.get("name")
            if link_name is None:
                continue

            meshes = []
            visual_elements = link.findall("visual") or link.findall("collision")
            for visual in visual_elements:
                geometry = visual.find("geometry")
                if geometry is None:
                    continue
                mesh = geometry.find("mesh")
                if mesh is None:
                    continue
                mesh_filename = mesh.get("filename")
                if mesh_filename is None:
                    continue
                if mesh_filename.startswith("./"):
                    mesh_filename = mesh_filename[2:]

                origin = visual.find("origin")
                if origin is not None:
                    try:
                        xyz = [float(c) for c in origin.get("xyz", "0 0 0").split()]
                        rpy = [float(c) for c in origin.get("rpy", "0 0 0").split()]
                        if len(xyz) != 3:
                            xyz = [0.0, 0.0, 0.0]
                        if len(rpy) != 3:
                            rpy = [0.0, 0.0, 0.0]
                    except (ValueError, AttributeError):
                        xyz, rpy = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
                else:
                    xyz, rpy = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]

                meshes.append(
                    {
                        "path": os.path.join(obj_path_str, mesh_filename),
                        "relative_xyz": xyz,
                        "relative_rpy": rpy,
                    }
                )

            parent_link = None
            joint_type = None
            joint_xyz = [0.0, 0.0, 0.0]
            joint_rpy = [0.0, 0.0, 0.0]
            joint_limit = {}
            joint_axis = [0.0, 0.0, 1.0]
            for joint in joint_map.values():
                if joint["child"] == link_name:
                    parent_link = joint["parent"]
                    joint_type = joint["type"]
                    joint_xyz = joint["xyz"]
                    joint_rpy = joint["rpy"]
                    joint_limit = joint["limit"]
                    joint_axis = joint["axis"]
                    break

            if parent_link is None:
                links_without_joints.append(link_name)

            obj_mesh_dict[link_name] = {
                "mesh": meshes,
                "parent": parent_link,
                "parent_joint_type": joint_type,
                "parent_joint_position": joint_xyz,
                "parent_joint_rpy": joint_rpy,
                "parent_joint_limit": joint_limit,
                "parent_joint_axis": joint_axis,
                "parent_joint_position_world_xyz": [0.0, 0.0, 0.0],
                "parent_joint_position_world_rpy": [0.0, 0.0, 0.0],
                "parent_joint_matrix": np.eye(4),
            }
        except Exception as e:
            print(f"错误: 处理 link 时出错: {e}")
            traceback.print_exc()

    print(f"成功解析 {len(obj_mesh_dict)} 个 link")

    root_link_name = None
    for ln, linfo in obj_mesh_dict.items():
        if linfo.get("parent") is None:
            root_link_name = ln
            break

    base_link_name = None
    if root_link_name is not None:
        for ln, linfo in obj_mesh_dict.items():
            if (
                linfo.get("parent") == root_link_name
                and linfo.get("parent_joint_type") == "fixed"
            ):
                base_link_name = ln
                break

    if base_link_name is not None:
        T_base = np.eye(4, dtype=np.float64)
        T_base[:3, :3] = _axis_str_to_rotation_matrix("x", -90.0)
        T_extra = np.eye(4, dtype=np.float64)
        if abs(float(degree)) > 1e-9:
            T_extra[:3, :3] = _axis_str_to_rotation_matrix(axis, float(degree))
        T_correction = np.dot(T_extra, T_base)

        old_xyz = obj_mesh_dict[base_link_name].get("parent_joint_position", [0.0, 0.0, 0.0])
        old_rpy = obj_mesh_dict[base_link_name].get("parent_joint_rpy", [0.0, 0.0, 0.0])
        T_old = np.dot(create_translation_matrix(old_xyz), create_rotation_matrix(old_rpy))
        T_new = np.dot(T_correction, T_old)
        new_xyz = T_new[:3, 3].tolist()
        new_rpy = R.from_matrix(T_new[:3, :3]).as_euler("xyz", degrees=False).tolist()
        new_rpy = [round(a, 9) if abs(a) < 1e-9 else a for a in new_rpy]
        obj_mesh_dict[base_link_name]["parent_joint_position"] = new_xyz
        obj_mesh_dict[base_link_name]["parent_joint_rpy"] = new_rpy
        print(
            f"固定 X-90 与外部旋转已施加到 base_link={base_link_name} "
            f"(axis={axis}, degree={degree})"
        )
    else:
        print("警告: 未找到 root 下的 fixed base_link，跳过旋转施加")

    world_pose_cache = {}
    error_log = []
    failed_links = []
    for link_name in obj_mesh_dict:
        try:
            world_pose = get_world_pose(
                link_name, obj_mesh_dict, world_pose_cache, error_log=error_log
            )
            obj_mesh_dict[link_name]["parent_joint_position_world_xyz"] = world_pose["xyz"]
            obj_mesh_dict[link_name]["parent_joint_position_world_rpy"] = world_pose["rpy"]
            obj_mesh_dict[link_name]["parent_joint_matrix"] = world_pose["matrix"]
            obj_mesh_dict[link_name]["parent_joint_axis_world"] = world_pose["axis_world"]
        except Exception as e:
            print(f"错误: 计算 link '{link_name}' 世界位姿失败: {e}")
            failed_links.append(link_name)
            obj_mesh_dict[link_name]["parent_joint_position_world_xyz"] = [0.0, 0.0, 0.0]
            obj_mesh_dict[link_name]["parent_joint_position_world_rpy"] = [0.0, 0.0, 0.0]
            obj_mesh_dict[link_name]["parent_joint_matrix"] = np.eye(4).tolist()
            obj_mesh_dict[link_name]["parent_joint_axis_world"] = [0.0, 0.0, 1.0]

    if base_link_name is not None:
        center = _compute_object_aabb_center_from_urdf_meshes(obj_mesh_dict)
        if center is not None:
            delta = (-center).tolist()
            old_xyz = obj_mesh_dict[base_link_name].get("parent_joint_position", [0.0, 0.0, 0.0])
            obj_mesh_dict[base_link_name]["parent_joint_position"] = [
                float(old_xyz[0]) + float(delta[0]),
                float(old_xyz[1]) + float(delta[1]),
                float(old_xyz[2]) + float(delta[2]),
            ]
            print(f"AABB 居中: base_link={base_link_name} center={center.tolist()}")

            world_pose_cache = {}
            error_log = []
            for link_name in obj_mesh_dict:
                try:
                    world_pose = get_world_pose(
                        link_name, obj_mesh_dict, world_pose_cache, error_log=error_log
                    )
                    obj_mesh_dict[link_name]["parent_joint_position_world_xyz"] = world_pose["xyz"]
                    obj_mesh_dict[link_name]["parent_joint_position_world_rpy"] = world_pose["rpy"]
                    obj_mesh_dict[link_name]["parent_joint_matrix"] = world_pose["matrix"]
                    obj_mesh_dict[link_name]["parent_joint_axis_world"] = world_pose["axis_world"]
                except Exception as e:
                    print(f"错误: (居中后) 计算 link '{link_name}' 失败: {e}")

    obj_info_dict = obj_mesh_dict
    processed_meshes = 0
    skipped_meshes = 0
    base_dir_str = str(base_dir)
    out_dir_str = str(out_dir)

    origin_info[out_key] = {"original_obj_id": obj_name, "meshes": {}}

    for link_name in obj_mesh_dict:
        link_info = obj_mesh_dict[link_name]
        if not link_info["mesh"]:
            continue

        matrix = link_info["parent_joint_matrix"]
        if isinstance(matrix, list):
            matrix = np.array(matrix)

        link_world_pose = {
            "xyz": link_info["parent_joint_position_world_xyz"],
            "rpy": link_info["parent_joint_position_world_rpy"],
            "matrix": matrix,
        }
        link_mesh_list = []

        for idx, mesh_info in enumerate(link_info["mesh"]):
            try:
                mesh_path = mesh_info["path"]
                mesh_rel_xyz = mesh_info["relative_xyz"]
                mesh_rel_rpy = mesh_info["relative_rpy"]

                try:
                    original_mesh_relative_path = os.path.relpath(mesh_path, base_dir_str)
                except ValueError:
                    original_mesh_relative_path = os.path.relpath(mesh_path, obj_path_str)

                mesh_world_xyz, mesh_world_rpy = transform_relative_to_world(
                    mesh_rel_xyz, mesh_rel_rpy, link_world_pose
                )

                new_mesh_relative_path = os.path.join(out_key, link_name, f"{idx}.obj")
                mesh_out_path = os.path.join(out_dir_str, new_mesh_relative_path)

                os.makedirs(os.path.dirname(mesh_out_path), exist_ok=True)

                if not os.path.exists(mesh_path):
                    print(f"警告: mesh 不存在: {mesh_path}")
                    skipped_meshes += 1
                    origin_info[out_key]["meshes"][new_mesh_relative_path] = (
                        original_mesh_relative_path
                    )
                    continue

                try:
                    re_calc_normals_with_transform(
                        obj_path=mesh_path,
                        out_path=mesh_out_path,
                        xyz=mesh_world_xyz,
                        rpy=mesh_world_rpy,
                    )
                    preserve_obj_material_sidecars(
                        source_obj=Path(mesh_path),
                        output_obj=Path(mesh_out_path),
                        output_object_dir=out_dir / out_key,
                    )
                    processed_meshes += 1
                except Exception as e:
                    print(f"错误: 处理 mesh 失败 {mesh_path}: {e}")
                    skipped_meshes += 1
                    origin_info[out_key]["meshes"][new_mesh_relative_path] = (
                        original_mesh_relative_path
                    )
                    continue

                origin_info[out_key]["meshes"][new_mesh_relative_path] = (
                    original_mesh_relative_path
                )
                mesh_rel_path = os.path.join(link_name, f"{idx}.obj")
                link_mesh_list.append(
                    {
                        mesh_rel_path: {
                            "position_xyz": mesh_world_xyz,
                            "position_rpy": mesh_world_rpy,
                        }
                    }
                )
            except Exception as e:
                print(f"错误: 处理 link '{link_name}' mesh {idx}: {e}")
                skipped_meshes += 1

        obj_info_dict[link_name]["mesh"] = link_mesh_list

    print(f"成功处理 {processed_meshes} 个 mesh，跳过 {skipped_meshes} 个")

    json_path = out_dir / out_key / "obj_info.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(convert_ndarrays_to_lists(obj_info_dict), f, indent=2)
    print(f"已保存: {json_path}")
    return True


def make_args():
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess autolab_art_urdf-style URDF packages (same logic as preprocess_IM.py). "
            "Uses bpy imported as a Python package."
        )
    )
    parser.add_argument(
        "--base-dir",
        "-i",
        type=Path,
        required=True,
        help="输入根目录，例如 /path/to/source_urdf",
    )
    parser.add_argument(
        "--out-dir",
        "-o",
        type=Path,
        required=True,
        help="输出根目录；每个物体写入 <out-dir>/<urdf父目录名>/",
    )
    parser.add_argument(
        "--objects",
        nargs="*",
        default=None,
        help="仅处理指定子目录名（如 oscilloscope micropipette），默认处理全部",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="若 <out-dir>/<name>/obj_info.json 已存在则跳过",
    )
    parser.add_argument(
        "--axis",
        type=str,
        default="x",
        choices=["x", "y", "z", "X", "Y", "Z"],
        help="额外绕世界系该轴旋转（与 --degree 配合）",
    )
    parser.add_argument(
        "--degree",
        type=float,
        default=0.0,
        help="额外旋转角度（度）；为 0 时不做额外旋转",
    )
    return parser.parse_args()


def main():
    args = make_args()
    base_dir = args.base_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    packages = discover_autolab_packages(base_dir)
    if args.objects:
        allow = set(args.objects)
        packages = [p for p in packages if p[0] in allow]

    if not packages:
        print(f"在 {base_dir} 下未找到任何 URDF 包（需 */scene.urdf 或 */mobility.urdf）")
        return 1

    print(f"发现 {len(packages)} 个 URDF 包，输出目录: {out_dir}")
    origin_info: Dict = {}
    ok_count = 0
    skip_count = 0
    fail_count = 0

    for obj_name, obj_path, urdf_path in packages:
        json_marker = out_dir / obj_name / "obj_info.json"
        if args.skip_existing and json_marker.is_file():
            print(f"跳过（已存在）: {obj_name}")
            skip_count += 1
            continue

        try:
            if process_one_package(
                obj_name=obj_name,
                obj_path=obj_path,
                obj_urdf_path=urdf_path,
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
            print(f"错误: 处理 {obj_name} 时发生严重错误: {e}")
            traceback.print_exc()
            if obj_name not in origin_info:
                origin_info[obj_name] = {"original_obj_id": obj_name, "meshes": {}}
            fail_count += 1

    if origin_info:
        origin_info_path = out_dir / "origin_info.json"
        with open(origin_info_path, "w", encoding="utf-8") as f:
            json.dump(origin_info, f, indent=2, ensure_ascii=False)
        print(f"\n已保存 origin_info.json: {origin_info_path} ({len(origin_info)} 个物体)")

    print(
        f"\n完成: 成功 {ok_count}, 跳过 {skip_count}, 失败 {fail_count}, 共 {len(packages)} 个包"
    )
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
