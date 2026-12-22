#!/usr/bin/env python3
"""
USD -> URDF single-object exporter (final).

Joint axis: DOF direction in URDF child-link frame, accounting for physics:localRot0/1
(not just the physics:axis X/Y/Z token).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pxr import Usd, UsdGeom, UsdShade, Gf, Sdf, Tf


def world_unit_scale(stage: Usd.Stage) -> float:
    """
    返回 USD 1 unit 对应多少米。
    URDF 默认使用米，因此所有世界坐标平移都应乘这个比例。
    """
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    if meters_per_unit is None or meters_per_unit <= 0.0:
        return 1.0
    return float(meters_per_unit)


def convert_world_point_to_urdf(
    p: Gf.Vec3d,
    meters_per_unit: float,
) -> Gf.Vec3d:
    return Gf.Vec3d(
        p[0] * meters_per_unit,
        p[1] * meters_per_unit,
        p[2] * meters_per_unit,
    )


def convert_world_transform_to_urdf(
    xf: Gf.Matrix4d,
    meters_per_unit: float,
) -> Gf.Matrix4d:
    """
    将 USD 世界系下的刚体 frame 转成 URDF 世界系下的刚体 frame。
    这里不再做全局 Y-up/Z-up 旋转，只保留原始旋转，并对平移做单位缩放。
    """
    t_urdf = convert_world_point_to_urdf(xf.ExtractTranslation(), meters_per_unit)

    xf_urdf = Gf.Matrix4d(1.0)
    xf_urdf.SetRotateOnly(xf.ExtractRotation())
    xf_urdf.SetTranslateOnly(t_urdf)
    return xf_urdf


def convert_world_vertices_to_urdf(
    verts_world: List[Gf.Vec3f],
    meters_per_unit: float,
) -> List[Gf.Vec3f]:
    converted: List[Gf.Vec3f] = []
    for v in verts_world:
        vu = convert_world_point_to_urdf(Gf.Vec3d(v[0], v[1], v[2]), meters_per_unit)
        converted.append(Gf.Vec3f(vu[0], vu[1], vu[2]))
    return converted


def find_instance_prim(stage: Usd.Stage) -> Optional[Usd.Prim]:
    """
    Try to find the container prim that holds link Xforms.

    Assets are inconsistent:
      - some use /<model>/instance/<links...>
      - some use /<model>/root/<links...>
      - some have links directly under the top Xform (e.g. /root_piano/group_0 ...)

    This helper returns the prim that should be treated as the "links container".
    """
    pseudo = stage.GetPseudoRoot()
    pseudo_children = [c for c in pseudo.GetChildren() if c.IsValid()]

    def _pick_instance_or_root_under(p: Usd.Prim) -> Optional[Usd.Prim]:
        matches: List[Usd.Prim] = []
        for child in p.GetChildren():
            n = child.GetName().lower()
            if n in ("instance", "root"):
                matches.append(child)
        if not matches:
            return None
        matches.sort(key=lambda prim: 0 if prim.GetName().lower() == "instance" else 1)
        return matches[0]

    def _prefer_deeper_container(p: Usd.Prim) -> Usd.Prim:
        """
        If p contains a nested container named instance/root, prefer that.
        This fixes common layouts like /root/instance/<links...> where /root is a wrapper.
        """
        hit = _pick_instance_or_root_under(p)
        return hit if hit is not None else p

    # 1) If any top-level child is itself named instance/root, use it (but allow one level of descent).
    for c in pseudo_children:
        if c.GetName().lower() in ("instance", "root"):
            return _prefer_deeper_container(c)

    # 2) Prefer top-level Xforms (ignore things like /Render) and see if they contain instance/root.
    top_xforms = [c for c in pseudo_children if c.GetTypeName() == "Xform"]
    for x in top_xforms:
        hit = _pick_instance_or_root_under(x)
        if hit is not None:
            return hit

    # 3) If there is exactly one top-level Xform, treat it as the container.
    if len(top_xforms) == 1:
        return _prefer_deeper_container(top_xforms[0])

    # 4) If multiple top-level Xforms, choose the one with the most direct Xform children.
    if top_xforms:
        def _xform_child_count(p: Usd.Prim) -> int:
            return sum(1 for c in p.GetChildren() if c.GetTypeName() == "Xform")

        top_xforms.sort(key=_xform_child_count, reverse=True)
        return _prefer_deeper_container(top_xforms[0])

    return None


def find_link_xforms(stage: Usd.Stage) -> List[Usd.Prim]:
    instance = find_instance_prim(stage)
    if not instance:
        return []
    return [p for p in instance.GetChildren() if p.GetTypeName() == "Xform"]


def find_mesh_children_under(prim: Usd.Prim) -> List[Usd.Prim]:
    meshes: List[Usd.Prim] = []
    for p in Usd.PrimRange(prim):
        if not p.IsValid():
            continue
        if p.GetTypeName() == "Mesh":
            meshes.append(p)
    return meshes


def relationship_target_prim(stage: Usd.Stage, prim: Usd.Prim, rel_name: str) -> Optional[Usd.Prim]:
    rel = prim.GetRelationship(rel_name)
    if not rel:
        return None
    targets = rel.GetTargets()
    if not targets:
        return None
    return stage.GetPrimAtPath(targets[0])


def get_body_prims(stage: Usd.Stage, joint_prim: Usd.Prim) -> Tuple[Optional[Usd.Prim], Optional[Usd.Prim]]:
    body0 = (
        relationship_target_prim(stage, joint_prim, "physics:body0")
        or relationship_target_prim(stage, joint_prim, "body0")
    )
    body1 = (
        relationship_target_prim(stage, joint_prim, "physics:body1")
        or relationship_target_prim(stage, joint_prim, "body1")
    )
    return body0, body1


def get_joint_range(joint_prim: Usd.Prim) -> Tuple[Optional[float], Optional[float]]:
    """
    Read joint limits from USD as scalar floats, unchanged.

    Deliberately no stage unit scaling (no metersPerUnit): exported URDF <limit>
    values are whatever the authored attributes encode in this asset.
    """
    lower_attr = joint_prim.GetAttribute("physics:lowerLimit") or joint_prim.GetAttribute("lowerLimit")
    upper_attr = joint_prim.GetAttribute("physics:upperLimit") or joint_prim.GetAttribute("upperLimit")
    lower = lower_attr.Get() if lower_attr else None
    upper = upper_attr.Get() if upper_attr else None

    def _scalar(v):
        if v is None:
            return None
        if isinstance(v, (list, tuple)):
            return float(v[0])
        try:
            return float(v)
        except Exception:
            return None

    return _scalar(lower), _scalar(upper)


def map_joint_type_to_urdf(joint_prim: Usd.Prim) -> str:
    type_name = joint_prim.GetTypeName() or ""
    t = type_name.lower()
    if "prismaticjoint" in t:
        return "prismatic"
    if "revolutejoint" in t:
        import math

        lower, upper = get_joint_range(joint_prim)
        if lower is None or upper is None or math.isinf(lower) or math.isinf(upper):
            return "continuous"
        if abs(upper - lower) >= 1e-6:
            return "revolute"
        return "fixed"
    return "fixed"


def extract_rpy_from_matrix(xf: Gf.Matrix4d) -> Tuple[float, float, float]:
    # pxr.Gf 使用 row-vector 语义；URDF/ROS 使用标准 column-vector 语义。
    # 导出 URDF rpy 前，需要先把旋转部分转成 column-vector 约定。
    rot_only = Gf.Matrix4d(1.0)
    rot_only.SetRotateOnly(xf.ExtractRotation())
    rot = rot_only.GetTranspose().ExtractRotation()
    q = rot.GetQuat()
    R = Gf.Matrix3d(q)
    import math

    sy = -R[2][0]
    sy_clamped = max(min(sy, 1.0), -1.0)
    pitch = math.asin(sy_clamped)
    if abs(sy_clamped) > 0.9999:
        roll = 0.0
        yaw = math.atan2(-R[0][1], R[1][1])
    else:
        roll = math.atan2(R[2][1], R[2][2])
        yaw = math.atan2(R[1][0], R[0][0])
    return roll, pitch, yaw


def collect_child_joint_info(
    stage: Usd.Stage, link_prims: List[Usd.Prim]
) -> Dict[str, Tuple[Optional[str], str, Usd.Prim]]:
    path_to_link: Dict[Sdf.Path, str] = {}
    for lp in link_prims:
        path_to_link[lp.GetPath()] = lp.GetName()

    child_to_info: Dict[str, Tuple[Optional[str], str, Usd.Prim]] = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        type_name = prim.GetTypeName()
        if not type_name or "Joint" not in type_name:
            continue
        body0, body1 = get_body_prims(stage, prim)
        if not body0 or not body1:
            continue
        parent_name = path_to_link.get(body0.GetPath())
        child_name = path_to_link.get(body1.GetPath())
        if not child_name:
            continue
        if child_name in child_to_info:
            continue
        urdf_type = map_joint_type_to_urdf(prim)
        child_to_info[child_name] = (parent_name, urdf_type, prim)

    return child_to_info


def _read_joint_local_rot0(joint_prim: Usd.Prim) -> Gf.Rotation:
    rot0_attr = joint_prim.GetAttribute("physics:localRot0") or joint_prim.GetAttribute(
        "localRot0"
    )
    if rot0_attr and rot0_attr.HasAuthoredValue():
        q0 = rot0_attr.Get()
        if isinstance(q0, (Gf.Quatf, Gf.Quatd)):
            if isinstance(q0, Gf.Quatf):
                q0d = Gf.Quatd(q0.GetReal(), *q0.GetImaginary())
            else:
                q0d = q0
        else:
            raise RuntimeError(
                f"{joint_prim.GetPath()}: physics:localRot0/localRot0 类型不合法: {type(q0)}"
            )
        return Gf.Rotation(q0d)
    return Gf.Rotation()


def _read_joint_local_pos0(joint_prim: Usd.Prim) -> Gf.Vec3d:
    pos0_attr = joint_prim.GetAttribute("physics:localPos0") or joint_prim.GetAttribute(
        "localPos0"
    )
    if pos0_attr and pos0_attr.HasAuthoredValue():
        p0 = pos0_attr.Get()
        if isinstance(p0, (Gf.Vec3f, Gf.Vec3d)):
            return Gf.Vec3d(p0[0], p0[1], p0[2])
        try:
            return Gf.Vec3d(float(p0[0]), float(p0[1]), float(p0[2]))
        except Exception:
            raise RuntimeError(
                f"{joint_prim.GetPath()}: physics:localPos0/localPos0 格式不合法: {p0}"
            )
    return Gf.Vec3d(0.0, 0.0, 0.0)


def compute_joint_world_transform(
    stage: Usd.Stage,
    joint_prim: Usd.Prim,
    time: Usd.TimeCode,
) -> Gf.Matrix4d:
    """
    计算单个 joint 在世界坐标系下的变换：
    使用 body0 的世界变换 + physics:localPos0/localPos0 + physics:localRot0/localRot0（如果存在）。

    要求：
      - 必须能获取到 body0；
      - localPos0 / localRot0 若存在，格式必须合法，否则直接抛错；
      - 未设值时按 0 平移 / 单位四元数处理（符合 USD 语义）。

    Rotation uses extract_rigid_transform(body0) so stage / Xform scale (e.g. mpu=0.0254
    assets) does not corrupt the joint frame orientation.
    """
    body0, _ = get_body_prims(stage, joint_prim)
    if not body0:
        raise RuntimeError(f"{joint_prim.GetPath()}: 无法获取 body0，关节世界变换计算失败")

    body0_img = UsdGeom.Imageable(body0)
    T_world_body0_full = body0_img.ComputeLocalToWorldTransform(time)
    T_world_body0_rigid = extract_rigid_transform(T_world_body0_full)

    joint_rot = _read_joint_local_rot0(joint_prim)
    t_local = _read_joint_local_pos0(joint_prim)

    T_body0_joint = Gf.Matrix4d(1.0)
    T_body0_joint.SetRotateOnly(joint_rot)
    T_body0_joint.SetTranslateOnly(t_local)

    # Translation: keep full body0 transform (includes stage units / scale).
    T_world_joint = T_body0_joint * T_world_body0_full

    # Rotation: compose rigid body0 rotation with localRot0 (matches PhysX DOF direction).
    R_world_body0 = Gf.Matrix3d(T_world_body0_rigid.ExtractRotation().GetQuat())
    R_joint = Gf.Matrix3d(T_body0_joint.ExtractRotation().GetQuat())
    R_world = R_joint * R_world_body0

    T_out = Gf.Matrix4d(1.0)
    T_out.SetRotateOnly(Gf.Rotation(Gf.Quatd(R_world.ExtractRotation().GetQuat())))
    T_out.SetTranslateOnly(T_world_joint.ExtractTranslation())
    return T_out


def compute_joint_world_from_physx(
    stage: Usd.Stage,
    child_joint_info: Dict[str, Tuple[Optional[str], str, Usd.Prim]],
    time: Usd.TimeCode,
) -> Dict[str, Gf.Matrix4d]:
    """
    为每个 child link 计算 joint 坐标系在世界下的位姿。
    这里假设每个 child link 若在 child_joint_info 中出现，则一定有合法的 PhysX joint 定义；
    若计算失败则直接抛错，不做任何降级。
    """
    joint_world: Dict[str, Gf.Matrix4d] = {}

    for child_name, (_, _, joint_prim) in child_joint_info.items():
        T_world_joint = compute_joint_world_transform(stage, joint_prim, time)
        joint_world[child_name] = T_world_joint

    return joint_world


def compute_link_world_transforms(
    link_prims: List[Usd.Prim], time: Usd.TimeCode
) -> Dict[str, Gf.Matrix4d]:
    link_world: Dict[str, Gf.Matrix4d] = {}
    for lp in link_prims:
        img = UsdGeom.Imageable(lp)
        link_world[lp.GetName()] = img.ComputeLocalToWorldTransform(time)
    return link_world


def mesh_world_vertices(
    mesh_prim: Usd.Prim, time: Usd.TimeCode
) -> Tuple[List[Gf.Vec3f], List[int], List[int]]:
    """
    返回：在「世界坐标系」下的 mesh 顶点和面信息。
    """
    mesh = UsdGeom.Mesh(mesh_prim)
    img = UsdGeom.Imageable(mesh_prim)
    T_world_mesh = img.ComputeLocalToWorldTransform(time)

    points_attr = mesh.GetPointsAttr()
    indices_attr = mesh.GetFaceVertexIndicesAttr()
    counts_attr = mesh.GetFaceVertexCountsAttr()

    points = points_attr.Get(time)
    indices = indices_attr.Get(time)
    counts = counts_attr.Get(time)

    verts_world: List[Gf.Vec3f] = []
    for p in points:
        pw = T_world_mesh.Transform(Gf.Vec3d(p[0], p[1], p[2]))
        verts_world.append(Gf.Vec3f(pw[0], pw[1], pw[2]))

    face_indices: List[int] = list(indices)
    return verts_world, face_indices, list(counts)


def mesh_vertex_uvs(mesh_prim: Usd.Prim) -> Optional[List[Tuple[float, float]]]:
    """Read per-point UVs authored by convert_to_usd_final_version.py."""
    points = UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get()
    st_attr = mesh_prim.GetAttribute("primvars:st")
    if not st_attr or not st_attr.HasAuthoredValue():
        return None
    values = st_attr.Get()
    if values is None or points is None or len(values) != len(points):
        return None
    return [(float(uv[0]), float(uv[1])) for uv in values]


def export_mesh_material(
    mesh_prim: Usd.Prim,
    usd_dir: Path,
    parts_dir: Path,
    mesh_name: str,
) -> Optional[str]:
    """Export a bound USD Preview Surface material as OBJ/MTL PBR sidecars."""
    material, _ = UsdShade.MaterialBindingAPI(mesh_prim).ComputeBoundMaterial()
    if not material or not material.GetPrim().IsValid():
        return None

    texture_specs = (
        ("DiffuseTexture", "map_Kd", "albedo"),
        ("MetallicTexture", "map_Pm", "metallic"),
        ("RoughnessTexture", "map_Pr", "roughness"),
    )
    texture_dir = parts_dir / "textures"
    exported_maps: List[Tuple[str, str]] = []

    for shader_name, mtl_key, slot_name in texture_specs:
        shader_prim = material.GetPrim().GetChild(shader_name)
        if not shader_prim or not shader_prim.IsValid():
            continue
        file_attr = shader_prim.GetAttribute("inputs:file")
        asset = file_attr.Get() if file_attr else None
        if not asset:
            continue

        source_text = getattr(asset, "resolvedPath", "") or getattr(asset, "path", "") or str(asset)
        source_path = Path(source_text)
        if not source_path.is_absolute():
            source_path = (usd_dir / source_path).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(
                f"{mesh_prim.GetPath()}: material texture not found: {source_path}"
            )

        texture_dir.mkdir(parents=True, exist_ok=True)
        suffix = source_path.suffix or ".png"
        target_name = f"{mesh_name}_{slot_name}{suffix}"
        target_path = texture_dir / target_name
        shutil.copy2(source_path, target_path)
        exported_maps.append((mtl_key, f"textures/{target_name}"))

    if not exported_maps:
        return None

    mtl_path = parts_dir / f"{mesh_name}.mtl"
    with mtl_path.open("w", encoding="utf-8") as f:
        f.write("newmtl material_0\n")
        f.write("Kd 0.8 0.8 0.8\n")
        f.write("Ke 0.0 0.0 0.0\n")
        f.write("Ni 1.5\n")
        f.write("d 1.0\n")
        f.write("illum 2\n")
        for key, relative_path in exported_maps:
            f.write(f"{key} {relative_path}\n")
    return mtl_path.name


def extract_rigid_transform(xf: Gf.Matrix4d) -> Gf.Matrix4d:
    """
    从任意 4x4 变换中提取刚体部分（平移 + 旋转），忽略缩放/剪切。
    """
    rigid = Gf.Matrix4d(1.0)
    rigid.SetRotateOnly(xf.ExtractRotation())
    rigid.SetTranslateOnly(xf.ExtractTranslation())
    return rigid


def transform_vertices(
    verts: List[Gf.Vec3f], xf: Gf.Matrix4d
) -> List[Gf.Vec3f]:
    transformed: List[Gf.Vec3f] = []
    for v in verts:
        vt = xf.Transform(Gf.Vec3d(v[0], v[1], v[2]))
        transformed.append(Gf.Vec3f(vt[0], vt[1], vt[2]))
    return transformed


def write_obj(
    path: Path,
    verts: List[Gf.Vec3f],
    indices: List[int],
    counts: List[int],
    uvs: Optional[List[Tuple[float, float]]] = None,
    mtl_filename: Optional[str] = None,
) -> None:
    with path.open("w", encoding="utf-8") as f:
        if mtl_filename:
            f.write(f"mtllib {mtl_filename}\n")
        for v in verts:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        if uvs:
            for uv in uvs:
                f.write(f"vt {uv[0]} {uv[1]}\n")

        if mtl_filename:
            f.write("usemtl material_0\n")

        idx_cursor = 0
        for c in counts:
            if c <= 0:
                continue
            face_idx = indices[idx_cursor : idx_cursor + c]
            idx_cursor += c
            if not face_idx:
                continue
            if uvs:
                face_str = " ".join(f"{i + 1}/{i + 1}" for i in face_idx)
            else:
                face_str = " ".join(str(i + 1) for i in face_idx)
            f.write(f"f {face_str}\n")


def compute_joint_axis_local(
    stage: Usd.Stage,
    joint_prim: Usd.Prim,
    time: Usd.TimeCode,
) -> Optional[Gf.Vec3d]:
    """
    URDF <axis xyz> in the child link frame used by this exporter (PhysX joint anchor).

    DOF world direction = R_rigid(body0) @ R(localRot0) @ e(physics:axis).
    Project into the child URDF frame (same rotation as joint_world_xf[child]).
    """
    axis_attr = joint_prim.GetAttribute("physics:axis") or joint_prim.GetAttribute("axis")
    if not axis_attr or not axis_attr.HasAuthoredValue():
        raise RuntimeError(f"{joint_prim.GetPath()}: physics:axis / axis 未设置，无法确定关节轴向")

    val = axis_attr.Get()
    base_axis: Gf.Vec3d

    # 1) token / 字符串形式: "X", "Y", "Z", "-X", ...
    s = str(val).upper()
    if s == "X":
        base_axis = Gf.Vec3d(1.0, 0.0, 0.0)
    elif s == "-X":
        base_axis = Gf.Vec3d(-1.0, 0.0, 0.0)
    elif s == "Y":
        base_axis = Gf.Vec3d(0.0, 1.0, 0.0)
    elif s == "-Y":
        base_axis = Gf.Vec3d(0.0, -1.0, 0.0)
    elif s == "Z":
        base_axis = Gf.Vec3d(0.0, 0.0, 1.0)
    elif s == "-Z":
        base_axis = Gf.Vec3d(0.0, 0.0, -1.0)
    # 2) Vec3 形式
    elif isinstance(val, (Gf.Vec3f, Gf.Vec3d)):
        base_axis = Gf.Vec3d(val[0], val[1], val[2])
    else:
        raise RuntimeError(
            f"{joint_prim.GetPath()}: 不支持的 physics:axis 类型 {type(val)}={val}"
        )

    body0, _ = get_body_prims(stage, joint_prim)
    if not body0:
        raise RuntimeError(f"{joint_prim.GetPath()}: 无法获取 body0，关节轴向计算失败")

    T_world_body0_rigid = extract_rigid_transform(
        UsdGeom.Imageable(body0).ComputeLocalToWorldTransform(time)
    )
    R_world_body0 = Gf.Matrix3d(T_world_body0_rigid.ExtractRotation().GetQuat())
    R_local0 = Gf.Matrix3d(_read_joint_local_rot0(joint_prim).GetQuat())
    axis_world = R_world_body0 * (R_local0 * base_axis)

    T_world_child = compute_joint_world_transform(stage, joint_prim, time)
    R_world_child = Gf.Matrix3d(T_world_child.ExtractRotation().GetQuat())
    axis_local = R_world_child.GetInverse() * axis_world

    length = axis_local.GetLength()
    if length <= 1e-8:
        return None
    axis_local /= length
    return axis_local


def _verify_joint_world_transforms(
    joint_world_xf: Dict[str, Gf.Matrix4d],
    child_joint_info: Dict[str, Tuple[Optional[str], str, Usd.Prim]],
    link_prims: List[Usd.Prim],
) -> None:
    """
    用 URDF 链式规则（joint origin 来自 PhysX joint_world 的刚体部分）重建各 link 世界位姿，
    并与 extract_rigid(joint_world_xf) 对比。
    """
    world_from_urdf = compute_urdf_link_world_transforms(
        joint_world_xf, child_joint_info, link_prims
    )

    # 3) 对比每个 link 的 T_world
    import math

    def _rotation_matrix_from_mat4(m: Gf.Matrix4d) -> Gf.Matrix3d:
        rot = m.ExtractRotation()
        q = rot.GetQuat()
        return Gf.Matrix3d(q)

    for name in world_from_urdf.keys():
        T_world_true = extract_rigid_transform(joint_world_xf[name])
        T_world_fk = world_from_urdf[name]

        # 平移误差
        p_true = T_world_true.ExtractTranslation()
        p_fk = T_world_fk.ExtractTranslation()
        dp = Gf.Vec3d(
            p_fk[0] - p_true[0],
            p_fk[1] - p_true[1],
            p_fk[2] - p_true[2],
        )
        pos_err = dp.GetLength()

        # 旋转误差
        R_true = _rotation_matrix_from_mat4(T_world_true)
        R_fk = _rotation_matrix_from_mat4(T_world_fk)
        R_err = R_fk * R_true.GetInverse()
        trace = R_err[0][0] + R_err[1][1] + R_err[2][2]
        cos_theta = max(min((trace - 1.0) * 0.5, 1.0), -1.0)
        ang_err = math.acos(cos_theta)

        if pos_err > 1e-4 or ang_err > 1e-3:
            raise RuntimeError(
                f"URDF FK 与 USD PhysX joint_world（刚体）不一致: link={name}, "
                f"pos_err={pos_err}, ang_err={ang_err} rad"
            )


def compute_urdf_link_world_transforms(
    joint_world_xf: Dict[str, Gf.Matrix4d],
    child_joint_info: Dict[str, Tuple[Optional[str], str, Usd.Prim]],
    link_prims: List[Usd.Prim],
) -> Dict[str, Gf.Matrix4d]:
    """
    按 URDF tree 链式规则，重建每个 link 在刚体意义下的世界位姿。
    与 joint <origin> 一致：parent/child 均取 extract_rigid_transform(joint_world_xf[·])。
    """
    def rigid_joint_world(name: str) -> Gf.Matrix4d:
        return extract_rigid_transform(joint_world_xf[name])

    parent_map: Dict[str, Optional[str]] = {}
    local_xf_map: Dict[str, Gf.Matrix4d] = {}

    for lp in link_prims:
        parent_map[lp.GetName()] = None

    for child_name, (parent_name, _, _) in child_joint_info.items():
        parent_map[child_name] = parent_name

    for link_name, parent_name in parent_map.items():
        T_world_link = rigid_joint_world(link_name)
        if parent_name is None:
            T_world_parent = Gf.Matrix4d(1.0)
        else:
            T_world_parent = rigid_joint_world(parent_name)
        local_xf_map[link_name] = T_world_link * T_world_parent.GetInverse()

    world_from_urdf: Dict[str, Gf.Matrix4d] = {}

    def dfs_build_world(link_name: str) -> Gf.Matrix4d:
        if link_name in world_from_urdf:
            return world_from_urdf[link_name]
        parent_name = parent_map[link_name]
        if parent_name is None:
            T_world_parent = Gf.Matrix4d(1.0)
        else:
            T_world_parent = dfs_build_world(parent_name)
        T_world_link = local_xf_map[link_name] * T_world_parent
        world_from_urdf[link_name] = T_world_link
        return T_world_link

    for lp in link_prims:
        dfs_build_world(lp.GetName())

    return world_from_urdf


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--usd",
        required=True,
        help="Path to the USD file for a single object.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for scene.urdf and parts/ meshes.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Disable internal FK verification between URDF and USD joint transforms.",
    )
    args = parser.parse_args()

    usd_path = Path(args.usd).resolve()
    out_dir = Path(args.out_dir).resolve()

    if not usd_path.is_file():
        print(f"USD file not found: {usd_path}")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        print(f"Failed to open USD stage: {usd_path}")
        return 1

    time = Usd.TimeCode.Default()
    link_prims = find_link_xforms(stage)
    if not link_prims:
        print(f"No instance Xform links found in {usd_path}")
        return 1

    # 1) link 的世界位姿（body frame）
    link_world_xf = compute_link_world_transforms(link_prims, time)

    # 2) child -> (parent, joint_type, joint_prim)
    child_joint_info = collect_child_joint_info(stage, link_prims)

    # 3) PhysX joint 世界位姿；URDF / mesh 的 link 系均用 extract_rigid(joint_world_xf) 与 PhysX 锚点对齐
    joint_world_xf = compute_joint_world_from_physx(stage, child_joint_info, time)
    for lp in link_prims:
        name = lp.GetName()
        if name not in joint_world_xf:
            joint_world_xf[name] = link_world_xf[name]

    # 4) 可选：URDF FK 与 PhysX joint_world（刚体）一致
    if not args.no_verify:
        _verify_joint_world_transforms(joint_world_xf, child_joint_info, link_prims)

    # 6) 构建 URDF
    urdf_lines: List[str] = []
    urdf_lines.append('<?xml version="1.0"?>')
    urdf_lines.append('<robot name="scene">')

    # 合成 base_link（世界原点）
    urdf_lines.append('  <link name="base_link"/>')

    # link + mesh：
    #   - mesh_world_vertices：world 顶点（已烘焙 Xform scale）。
    #   - 写入 OBJ：inv(extract_rigid(joint_world_xf[link]))，与 URDF link 坐标系一致（PhysX 关节锚点刚体部分），
    #     避免仅用 link Xform 时与 PhysX 锚点不一致（如同一父下多子 link 的 Xform 原点相同但关节不同）。
    #   - joint <origin>：parent/child 同样用 extract_rigid(joint_world_xf[·])。
    for link_prim in link_prims:
        link_name = link_prim.GetName()
        safe_link = link_name.replace(" ", "_")

        mesh_prims = find_mesh_children_under(link_prim)
        urdf_lines.append(f'  <link name="{safe_link}">')

        T_world_link_rigid = extract_rigid_transform(joint_world_xf[link_name])
        T_linkframe_world = T_world_link_rigid.GetInverse()

        for mesh_prim in mesh_prims:
            mesh_name = mesh_prim.GetName()

            # 1) world mesh 顶点（已包含 USD 中所有 world 变换）
            verts_world, indices, counts = mesh_world_vertices(mesh_prim, time)
            if not verts_world:
                continue

            # 2) world -> link 刚体系（米制尺度，不引入 1/scale）
            verts_link = transform_vertices(verts_world, T_linkframe_world)

            # 3) 在 link frame 下计算 mesh 几何中心（bbox center）
            min_x = min(v[0] for v in verts_link)
            max_x = max(v[0] for v in verts_link)
            min_y = min(v[1] for v in verts_link)
            max_y = max(v[1] for v in verts_link)
            min_z = min(v[2] for v in verts_link)
            max_z = max(v[2] for v in verts_link)
            center_link = Gf.Vec3d(
                0.5 * (min_x + max_x),
                0.5 * (min_y + max_y),
                0.5 * (min_z + max_z),
            )

            T_link_mesh = Gf.Matrix4d(1.0)
            T_link_mesh.SetTranslateOnly(center_link)

            # 4) mesh 局部顶点 = link 局部顶点减去几何中心
            verts_local: List[Gf.Vec3f] = []
            for v in verts_link:
                verts_local.append(
                    Gf.Vec3f(
                        v[0] - center_link[0],
                        v[1] - center_link[1],
                        v[2] - center_link[2],
                    )
                )

            obj_path = parts_dir / f"{mesh_name}.obj"
            uvs = mesh_vertex_uvs(mesh_prim)
            mtl_filename = export_mesh_material(
                mesh_prim=mesh_prim,
                usd_dir=usd_path.parent,
                parts_dir=parts_dir,
                mesh_name=mesh_name,
            )
            write_obj(
                obj_path,
                verts_local,
                indices,
                counts,
                uvs=uvs,
                mtl_filename=mtl_filename,
            )

            # 5) OBJ 顶点已在 mesh 局部系，origin 写 link/joint -> mesh
            mt = T_link_mesh.ExtractTranslation()
            mroll, mpitch, myaw = extract_rpy_from_matrix(T_link_mesh)

            urdf_lines.append('    <visual>')
            urdf_lines.append(
                f'      <origin xyz="{mt[0]} {mt[1]} {mt[2]}" rpy="{mroll} {mpitch} {myaw}"/>'
            )
            urdf_lines.append('      <geometry>')
            urdf_lines.append(f'        <mesh filename="parts/{obj_path.name}"/>')
            urdf_lines.append('      </geometry>')
            urdf_lines.append('    </visual>')

            urdf_lines.append('    <collision>')
            urdf_lines.append(
                f'      <origin xyz="{mt[0]} {mt[1]} {mt[2]}" rpy="{mroll} {mpitch} {myaw}"/>'
            )
            urdf_lines.append('      <geometry>')
            urdf_lines.append(f'        <mesh filename="parts/{obj_path.name}"/>')
            urdf_lines.append('      </geometry>')
            urdf_lines.append('    </collision>')

        urdf_lines.append('  </link>')

    # joints（父 joint → 子 joint，相对位姿 + axis）
    for link_prim in link_prims:
        link_name = link_prim.GetName()
        safe_link = link_name.replace(" ", "_")

        if link_name in child_joint_info:
            parent_name, urdf_joint_type, joint_prim = child_joint_info[link_name]
            if parent_name is None:
                safe_parent = "base_link"
                T_world_parent_linkframe = Gf.Matrix4d(1.0)
            else:
                safe_parent = parent_name.replace(" ", "_")
                # 与 mesh 一致：PhysX 关节锚点（刚体）在 world 下的位姿
                T_world_parent_linkframe = extract_rigid_transform(joint_world_xf[parent_name])
        else:
            # 没有作为任何 joint child 的 link，当作 root：parent=base_link, fixed
            safe_parent = "base_link"
            urdf_joint_type = "fixed"
            joint_prim = None  # type: ignore[assignment]
            T_world_parent_linkframe = Gf.Matrix4d(1.0)

        # child：与 mesh 一致
        T_world_child_linkframe = extract_rigid_transform(joint_world_xf[link_name])
        T_parent_child = T_world_child_linkframe * T_world_parent_linkframe.GetInverse()

        t = T_parent_child.ExtractTranslation()
        roll, pitch, yaw = extract_rpy_from_matrix(T_parent_child)

        urdf_lines.append(f'  <joint name="joint_{safe_link}" type="{urdf_joint_type}">')
        urdf_lines.append(f'    <parent link="{safe_parent}"/>')
        urdf_lines.append(f'    <child link="{safe_link}"/>')
        urdf_lines.append(
            f'    <origin xyz="{t[0]} {t[1]} {t[2]}" rpy="{roll} {pitch} {yaw}"/>'
        )

        if joint_prim is not None and urdf_joint_type in ("revolute", "continuous", "prismatic"):
            axis_local = compute_joint_axis_local(stage, joint_prim, time)
            if axis_local is not None:
                urdf_lines.append(
                    f'    <axis xyz="{axis_local[0]} {axis_local[1]} {axis_local[2]}"/>'
                )

            # USD angular joint limits are authored in degrees, while URDF
            # revolute limits are radians. Prismatic limits remain unchanged
            # because they use the same model-length unit as the exported mesh.
            lower, upper = get_joint_range(joint_prim)
            if lower is not None and upper is not None and urdf_joint_type != "continuous":
                if urdf_joint_type == "revolute":
                    import math

                    lower = math.radians(lower)
                    upper = math.radians(upper)
                urdf_lines.append(
                    f'    <limit lower="{lower}" upper="{upper}" effort="1000.0" velocity="1.0"/>'
                )

        urdf_lines.append('  </joint>')

    urdf_lines.append('</robot>')

    urdf_str = "\n".join(urdf_lines) + "\n"
    urdf_path = out_dir / "scene.urdf"
    urdf_path.write_text(urdf_str, encoding="utf-8")
    print(f"Wrote URDF to {urdf_path}")
    print(f"Wrote mesh OBJ files under {parts_dir}")

    return 0


if __name__ == "__main__":
    import sys as _sys

    _sys.exit(main())
