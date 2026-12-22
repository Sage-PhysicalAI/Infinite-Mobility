# import point_cloud_utils as pcu
import bpy
from collections import deque
import argparse
import xml.etree.ElementTree as ET
import bmesh
import numpy as np
from pathlib import Path
import json
import os
from scipy.spatial.transform import Rotation as R
from typing import Optional


def _bpy_import_obj(filepath: str) -> None:
    """Import OBJ; bpy 5.x pip package uses wm.obj_import, older builds use import_scene.obj."""
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=filepath)
    else:
        bpy.ops.import_scene.obj(filepath=filepath)


def _bpy_export_obj(
    filepath: str,
    *,
    use_selection: bool = True,
    use_normals: bool = True,
    use_triangles: bool = True,
) -> None:
    """Export OBJ; bpy 5.x pip package uses wm.obj_export, older builds use export_scene.obj."""
    if hasattr(bpy.ops.wm, "obj_export"):
        bpy.ops.wm.obj_export(
            filepath=filepath,
            export_selected_objects=use_selection,
            export_normals=use_normals,
            export_triangulated_mesh=use_triangles,
        )
    else:
        bpy.ops.export_scene.obj(
            filepath=filepath,
            use_selection=use_selection,
            use_normals=use_normals,
            use_triangles=use_triangles,
        )


def find_category_dict(data, target_name):
    if isinstance(data, dict):
        current_text = data.get("text", "").lower()
        current_name = data.get("name", "").lower()
        target = target_name.lower()

        if current_text == target or current_name == target:
            return data
        if "children" in data:
            for child in data["children"]:
                result = find_category_dict(child, target_name)
                if result is not None:
                    return result
    elif isinstance(data, list):
        for item in data:
            result = find_category_dict(item, target_name)
            if result is not None:
                return result
    return None

def find_objs_by_category(data, target_name):
    objs = []
    dict = find_category_dict(data, target_name)
    if dict is None:
        print("this obj do not have this part!!!")
        return None

    if 'children' not in dict.keys():
        objs.extend(dict['objs'])
    else:
        for item in dict['children']:
            if 'children' in item.keys():
                objs.extend(item['children'][0]['objs'])
            else:
                objs.extend(item['objs'])

    return objs

def re_calc_normals(obj_path, out_path, obj_name, part):
    _bpy_import_obj(obj_path)

    obj = bpy.context.selected_objects[0]
    mesh = obj.data

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    tree_path = os.path.join(out_path, obj_name)
    if not os.path.exists(tree_path):
        os.makedirs(tree_path, exist_ok=True)
    save_path = os.path.join(out_path, obj_name, part)

    _bpy_export_obj(
        save_path,
        use_selection=True,
        use_normals=True,
        use_triangles=True,
    )

    return obj

def re_calc_normals_w_mtl(obj_path, out_path, obj_name, part):
    _bpy_import_obj(obj_path)

    obj = bpy.context.selected_objects[0]
    mesh = obj.data

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    tree_path = os.path.join(out_path, obj_name)
    if not os.path.exists(tree_path):
        os.makedirs(tree_path, exist_ok=True)
    save_path = os.path.join(out_path, obj_name, f'{part}'+'.obj')

    _bpy_export_obj(
        save_path,
        use_selection=True,
        use_normals=True,
        use_triangles=True,
    )

    return obj

# 新增：读取顶点坐标
def read_co(obj):
    """读取对象的顶点坐标"""
    arr = np.zeros(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", arr)
    return arr.reshape(-1, 3)

# 新增：写入顶点坐标
def write_co(obj, coordinates):
    """将顶点坐标写回对象"""
    flat_coords = coordinates.flatten()
    obj.data.vertices.foreach_set("co", flat_coords)
    obj.data.update()

def re_calc_normals_with_transform(obj_path, out_path, xyz=None, rpy=None):
    """导入模型，应用变换，重新计算法线并导出"""
    # 清除场景
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()

    # 导入模型
    _bpy_import_obj(obj_path)
    obj = bpy.context.selected_objects[0]

    # 应用世界坐标系变换 - 符合ROS的右手坐标系
    if xyz is not None and rpy is not None:
        # 创建变换矩阵：先旋转后平移，符合ROS规范
        # 1. 创建旋转矩阵 (ROS的XYZ旋转顺序)
        rot = R.from_euler('xyz', [rpy[0], rpy[1], rpy[2]], degrees=False)
        rot_matrix = rot.as_matrix()

        # 2. 创建平移矩阵
        trans_matrix = np.eye(4)
        trans_matrix[:3, 3] = xyz

        # 3. 组合变换矩阵：T * R (先旋转后平移)
        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = rot_matrix
        transform_matrix = trans_matrix @ transform_matrix

        # 4. 处理Blender与ROS的坐标系差异 (Y轴方向相反) — 已取消，使 mesh 与关节数据同处 URDF 系，避免关节位置 Y 和 limit 方向错误
        # flip_y_matrix = np.array([
        #     [1, 0, 0, 0],
        #     [0, -1, 0, 0],
        #     [0, 0, 1, 0],
        #     [0, 0, 0, 1]
        # ])
        # final_matrix = flip_y_matrix @ transform_matrix
        final_matrix = transform_matrix

        # 5. 应用变换到顶点坐标 (参考您提供的方法)
        co = read_co(obj)
        # 转换为齐次坐标
        co = np.concatenate([co, np.ones((len(co), 1))], axis=1)
        # 应用变换矩阵 (注意矩阵乘法顺序)
        co = co @ final_matrix.T

        # 转换回3D坐标
        co = co[:, :3]
        # 写回顶点坐标
        write_co(obj, co)

    # 重新计算法线
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    # 确保输出目录存在
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # 导出处理后的模型
    _bpy_export_obj(
        out_path,
        use_selection=True,
        use_normals=True,
        use_triangles=True,
    )

    return obj

def re_calc_normals_single(obj_path, out_path):
    _bpy_import_obj(obj_path)

    obj = bpy.context.selected_objects[0]
    mesh = obj.data

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    _bpy_export_obj(
        out_path,
        use_selection=True,
        use_normals=True,
        use_triangles=True,
    )

    return obj

def make_water_tight(obj_path, simplify=False, output_path=None):
    try:
        import point_cloud_utils as pcu
    except ImportError as exc:
        raise RuntimeError(
            "make_water_tight requires the optional point-cloud-utils package"
        ) from exc

    v, f = pcu.load_mesh_vf(obj_path)

    resolution = 20_000
    v_watertight, f_watertight = pcu.make_mesh_watertight(v, f, resolution=resolution)

    target = (
        Path(output_path)
        if output_path is not None
        else Path(obj_path).with_name(f"{Path(obj_path).stem}_watertight.obj")
    )
    pcu.save_mesh_vf(str(target), v_watertight, f_watertight)
    return target

def make_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output_folder", type=Path, default=None)
    parser.add_argument("-i", "--input_folder", type=Path, default=None)

    parser.add_argument("--normals", type=bool, default=True, help='choose to process normals or wartertight, true is normals, false is watertight')
    parser.add_argument("--isfolder", type=bool, default=True, help='whether the input is a folder')

    parser.add_argument("--dataset_name", type=str, default='Artvip', help='whether the input is a folder')

    parser.add_argument("--output_obj", type=str, default=None)
    parser.add_argument("--input_obj", type=str, default=None)

    parser.add_argument("--use_all_parts", type=bool, default=False)
    parser.add_argument("--partname", type=str, default='Door')
    parser.add_argument("--obj_name", type=str, default='Microwave')

    parser.add_argument("--from_urdf", type=bool, default=True)

    parser.add_argument(
        "--axis",
        type=str,
        default="x",
        choices=["x", "y", "z", "X", "Y", "Z"],
        help="在现有管线结果之上，额外绕世界系该轴旋转（与 --degree 配合）",
    )
    parser.add_argument(
        "--degree",
        type=float,
        default=0.0,
        help="额外旋转角度（度）；为 0 时不做额外旋转与居中",
    )

    return parser.parse_args()

def create_translation_matrix(xyz):
    """创建平移变换的4x4矩阵（遵循ROS右手坐标系）"""
    x, y, z = xyz
    return np.array([
        [1, 0, 0, x],
        [0, 1, 0, y],
        [0, 0, 1, z],
        [0, 0, 0, 1]
    ], dtype=np.float64)

def create_rotation_matrix(rpy):
    """创建旋转变换的4x4矩阵（遵循ROS的XYZ旋转顺序）"""
    roll, pitch, yaw = rpy  # roll=x, pitch=y, yaw=z
    # ROS标准旋转顺序为XYZ (rpy)
    rot = R.from_euler('xyz', [roll, pitch, yaw], degrees=False)
    rot_matrix = rot.as_matrix()

    # 扩展为4x4矩阵
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot_matrix
    return mat

def create_x_axis_rotation_matrix(angle_degrees):
    """保留接口但不再使用（历史遗留）。"""
    angle_rad = np.deg2rad(angle_degrees)
    rot = R.from_euler('x', angle_rad, degrees=False)
    rot_matrix = rot.as_matrix()
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot_matrix
    return mat

def apply_rotation_to_xyz(xyz, rotation_matrix):
    """历史函数（不再在主流程中使用）。"""
    xyz_vec = np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64)
    rotated = np.dot(rotation_matrix, xyz_vec)
    return rotated[:3].tolist()

def apply_rotation_to_rpy(rpy, rotation_matrix):
    """历史函数（不再在主流程中使用）。"""
    original_rot = R.from_euler('xyz', rpy, degrees=False)
    original_matrix = original_rot.as_matrix()
    rot_compensation = rotation_matrix[:3, :3]
    new_rot_matrix = np.dot(rot_compensation, original_matrix)
    new_rot = R.from_matrix(new_rot_matrix)
    new_rpy = new_rot.as_euler('xyz', degrees=False).tolist()
    new_rpy = [round(a, 9) if abs(a) < 1e-9 else a for a in new_rpy]
    return new_rpy

def apply_rotation_to_axis(axis, rotation_matrix):
    """历史函数（不再在主流程中使用）。"""
    axis_vec = np.array(axis[:3], dtype=np.float64)
    rot_3x3 = rotation_matrix[:3, :3]
    rotated = np.dot(rot_3x3, axis_vec)
    norm = np.linalg.norm(rotated)
    if norm > 0:
        rotated = rotated / norm
    return rotated.tolist()

def transform_point(point, transform_matrix):
    """使用4x4变换矩阵变换点（遵循ROS坐标变换规则）"""
    # 将点转换为齐次坐标 [x, y, z, 1]
    point_homogeneous = np.array([point[0], point[1], point[2], 1.0], dtype=np.float64)

    # 应用变换矩阵：T * p (ROS中变换矩阵左乘点向量)
    transformed_homogeneous = np.dot(transform_matrix, point_homogeneous)

    # 转换回三维坐标
    return transformed_homogeneous[:3].tolist()

def get_world_pose(link_name, link_map, cache=None, visited=None, error_log=None):
    """
    递归计算关节在世界坐标系中的位姿，遵循ROS变换规则：
    - 变换矩阵表示为从子坐标系到父坐标系的变换
    - 世界坐标 = 父坐标变换 × 子坐标变换
    """
    if cache is None:
        cache = {}
    if visited is None:
        visited = set()
    if error_log is None:
        error_log = []

    # 检测循环依赖
    if link_name in visited:
        error_msg = f"检测到循环依赖：link '{link_name}' 在父链中重复出现"
        error_log.append(error_msg)
        raise ValueError(error_msg)
    visited.add(link_name)

    if link_name in cache:
        visited.remove(link_name)
        return cache[link_name]

    # 检查link是否存在
    if link_name not in link_map:
        error_msg = f"Link '{link_name}' 不存在于link_map中"
        error_log.append(error_msg)
        visited.remove(link_name)
        raise KeyError(error_msg)

    link_info = link_map[link_name]
    parent_link = link_info['parent']

    # 根节点世界坐标为原点（右手坐标系）
    if parent_link is None:
        transform_matrix = np.eye(4, dtype=np.float64)
        cache[link_name] = {
            'xyz': [0.0, 0.0, 0.0],
            'rpy': [0.0, 0.0, 0.0],
            'matrix': transform_matrix,  # 从根坐标系到世界坐标系的变换
            'axis_world': link_info.get('parent_joint_axis', [0.0, 0.0, 1.0])
        }
        visited.remove(link_name)
        return cache[link_name]

    # 检查父节点是否存在
    if parent_link not in link_map:
        error_msg = f"Link '{link_name}' 的父节点 '{parent_link}' 不存在于link_map中，将其视为根节点"
        error_log.append(error_msg)
        # 如果父节点不存在，将其视为根节点
        transform_matrix = np.eye(4, dtype=np.float64)
        cache[link_name] = {
            'xyz': [0.0, 0.0, 0.0],
            'rpy': [0.0, 0.0, 0.0],
            'matrix': transform_matrix,
            'axis_world': link_info.get('parent_joint_axis', [0.0, 0.0, 1.0])
        }
        visited.remove(link_name)
        return cache[link_name]

    # 获取父节点世界位姿 (T_parent_world)
    try:
        parent_pose = get_world_pose(parent_link, link_map, cache, visited, error_log)
    except (KeyError, ValueError) as e:
        # 如果父节点计算失败，将当前节点视为根节点
        error_msg = f"计算父节点 '{parent_link}' 的世界位姿失败: {str(e)}，将 '{link_name}' 视为根节点"
        error_log.append(error_msg)
        transform_matrix = np.eye(4, dtype=np.float64)
        cache[link_name] = {
            'xyz': [0.0, 0.0, 0.0],
            'rpy': [0.0, 0.0, 0.0],
            'matrix': transform_matrix
        }
        visited.remove(link_name)
        return cache[link_name]

    T_parent_world = parent_pose['matrix']

    # 当前关节相对于父关节的位姿 (T_child_parent)
    joint_xyz = link_info['parent_joint_position']  # 平移
    joint_rpy = link_info['parent_joint_rpy']      # 旋转

    # 创建关节的平移和旋转矩阵
    try:
        T_translation_child_parent = create_translation_matrix(joint_xyz)
        T_rotation_child_parent = create_rotation_matrix(joint_rpy)
    except Exception as e:
        error_msg = f"创建变换矩阵时出错 (link: {link_name}, xyz: {joint_xyz}, rpy: {joint_rpy}): {str(e)}"
        error_log.append(error_msg)
        visited.remove(link_name)
        raise RuntimeError(error_msg)

    # 关节的局部变换矩阵 = 先旋转后平移 (ROS标准)
    # T_child_parent = T_translation_child_parent × T_rotation_child_parent
    T_child_parent = np.dot(T_translation_child_parent, T_rotation_child_parent)

    # 世界变换矩阵 = 父节点变换 × 关节变换 (T_child_world = T_parent_world × T_child_parent)
    T_child_world = np.dot(T_parent_world, T_child_parent)

    # 从矩阵中提取xyz和rpy，严格遵循ROS的xyz旋转顺序
    try:
        xyz = T_child_world[:3, 3].tolist()
        rot_matrix = T_child_world[:3, :3]
        rpy = R.from_matrix(rot_matrix).as_euler('xyz', degrees=False).tolist()
    except Exception as e:
        error_msg = f"从变换矩阵提取位姿时出错 (link: {link_name}): {str(e)}"
        error_log.append(error_msg)
        visited.remove(link_name)
        raise RuntimeError(error_msg)

    # 处理浮点计算误差
    rpy = [round(angle, 9) if abs(angle) < 1e-9 else angle for angle in rpy]

    # 计算关节轴在世界坐标系下的方向
    local_axis = np.array(link_info.get('parent_joint_axis', [0.0, 0.0, 1.0]), dtype=np.float64)
    axis_world = np.dot(rot_matrix, local_axis)
    axis_norm = np.linalg.norm(axis_world)
    if axis_norm > 0:
        axis_world = axis_world / axis_norm
    axis_world = axis_world.tolist()

    # 缓存结果
    result = {
        'xyz': xyz,
        'rpy': rpy,
        'matrix': T_child_world,  # 从当前link坐标系到世界坐标系的变换
        'axis_world': axis_world  # 当前关节轴在世界坐标系下的方向
    }
    cache[link_name] = result
    visited.remove(link_name)
    return result

def transform_relative_to_world(relative_xyz, relative_rpy, parent_pose):
    """
    将相对坐标转换为世界坐标，遵循ROS变换规则：
    - 相对变换是从子坐标系到父坐标系
    - 世界变换 = 父世界变换 × 相对变换
    """
    # 获取父节点的世界变换矩阵 (T_parent_world)
    T_parent_world = parent_pose['matrix']

    # 创建相对变换的平移和旋转矩阵 (T_child_parent)
    T_translation_child_parent = create_translation_matrix(relative_xyz)
    T_rotation_child_parent = create_rotation_matrix(relative_rpy)

    # 相对变换矩阵 = 先旋转后平移 (ROS标准)
    T_child_parent = np.dot(T_translation_child_parent, T_rotation_child_parent)

    # 世界变换矩阵 = 父世界变换 × 相对变换 (T_child_world = T_parent_world × T_child_parent)
    T_child_world = np.dot(T_parent_world, T_child_parent)

    # 从矩阵中提取xyz和rpy
    xyz = T_child_world[:3, 3].tolist()
    rot_matrix = T_child_world[:3, :3]
    rpy = R.from_matrix(rot_matrix).as_euler('xyz', degrees=False).tolist()

    # 处理浮点计算误差
    rpy = [round(angle, 9) if abs(angle) < 1e-9 else angle for angle in rpy]

    return xyz, rpy

def multiply_transform_matrices(mat1, mat2):
    """将两个4x4变换矩阵相乘，遵循ROS变换组合规则：mat1 × mat2"""
    return np.dot(mat1, mat2)

def convert_ndarrays_to_lists(obj):
    """递归将字典中的ndarray转换为列表，以便JSON序列化"""
    if isinstance(obj, dict):
        return {k: convert_ndarrays_to_lists(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_ndarrays_to_lists(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def _axis_str_to_rotation_matrix(axis_str, degree_deg):
    """绕世界系 X/Y/Z 轴旋转 degree_deg 度（右手系）。"""
    ax = axis_str.lower().strip()
    rad = np.deg2rad(float(degree_deg))
    if ax == "x":
        return R.from_euler("x", rad, degrees=False).as_matrix()
    if ax == "y":
        return R.from_euler("y", rad, degrees=False).as_matrix()
    if ax == "z":
        return R.from_euler("z", rad, degrees=False).as_matrix()
    raise ValueError(f"axis 必须是 x/y/z，收到: {axis_str!r}")


def _read_obj_vertices(path):
    """从 OBJ 文本读取所有 'v x y z' 顶点。"""
    verts = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    try:
                        verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    except ValueError:
                        continue
    if not verts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(verts, dtype=np.float64)


def _compute_object_aabb_center_from_urdf_meshes(obj_mesh_dict: dict) -> Optional[np.ndarray]:
    """
    基于当前 obj_mesh_dict 中的：
      - link 的 parent_joint_matrix (T_world_link)
      - mesh 的 relative_xyz/relative_rpy (T_link_mesh)
    计算所有 mesh 顶点在世界系下的 AABB 中心。
    """
    bbox_min = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    bbox_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    scanned = 0

    for link_name, link_info in obj_mesh_dict.items():
        meshes = link_info.get("mesh", [])
        if not meshes:
            continue
        T_world_link = link_info.get("parent_joint_matrix")
        if T_world_link is None:
            continue
        T_world_link = np.asarray(T_world_link, dtype=np.float64)

        for mesh_info in meshes:
            try:
                mesh_path = mesh_info.get("path")
                if not mesh_path or not os.path.exists(mesh_path):
                    continue
                rel_xyz = mesh_info.get("relative_xyz", [0.0, 0.0, 0.0])
                rel_rpy = mesh_info.get("relative_rpy", [0.0, 0.0, 0.0])
                T_link_mesh = np.dot(create_translation_matrix(rel_xyz), create_rotation_matrix(rel_rpy))
                T_world_mesh = np.dot(T_world_link, T_link_mesh)

                v = _read_obj_vertices(mesh_path)
                if v.shape[0] == 0:
                    continue
                vh = np.concatenate([v, np.ones((v.shape[0], 1), dtype=np.float64)], axis=1)
                vw = (vh @ T_world_mesh.T)[:, :3]
                bbox_min = np.minimum(bbox_min, np.min(vw, axis=0))
                bbox_max = np.maximum(bbox_max, np.max(vw, axis=0))
                scanned += 1
            except Exception:
                continue

    if scanned == 0 or not np.isfinite(bbox_min).all() or not np.isfinite(bbox_max).all():
        return None
    return (bbox_min + bbox_max) * 0.5


def _apply_homogeneous_to_obj_file_with_bpy(path, T_4x4):
    """对单个 OBJ 应用 4x4 变换并通过 bpy 导出覆盖，保持与现有导出风格一致。"""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    _bpy_import_obj(path)
    if not bpy.context.selected_objects:
        raise RuntimeError(f"导入 OBJ 失败: {path}")
    obj = bpy.context.selected_objects[0]

    co = read_co(obj)
    co = np.concatenate([co, np.ones((len(co), 1))], axis=1)
    co = co @ np.asarray(T_4x4, dtype=np.float64).T
    write_co(obj, co[:, :3])

    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    _bpy_export_obj(
        path,
        use_selection=True,
        use_normals=True,
        use_triangles=True,
    )


def compute_extra_global_transform(axis_str, degree_deg, mesh_paths):
    """
    在现有管线结果之上：先绕指定轴旋转，再对所有 mesh 顶点旋转后的整体做质心平移（居中）。
    返回 4x4 齐次矩阵 T，使得 p' = R @ p + t。
    """
    R_mat = _axis_str_to_rotation_matrix(axis_str, degree_deg)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_mat
    if not mesh_paths:
        return T
    rotated_chunks = []
    for p in mesh_paths:
        try:
            v = _read_obj_vertices(p)
        except Exception:
            continue
        if v.shape[0] == 0:
            continue
        rotated_chunks.append((R_mat @ v.T).T)
    if not rotated_chunks:
        return T
    all_rot = np.vstack(rotated_chunks)
    centroid = all_rot.mean(axis=0)
    T[:3, 3] = -centroid
    return T


def apply_extra_global_transform_to_object(obj_info_dict, T_global):
    """
    用 T_global 左乘更新各 link 世界位姿、mesh 世界位姿与关节轴世界方向；
    再按变换后的父子世界矩阵反推 parent_joint_position / parent_joint_rpy / parent_joint_axis（局部）。
    """
    T = np.asarray(T_global, dtype=np.float64)
    link_names = list(obj_info_dict.keys())

    for link_name in link_names:
        li = obj_info_dict[link_name]
        M_old = np.asarray(li["parent_joint_matrix"], dtype=np.float64)
        M_new = T @ M_old
        li["parent_joint_matrix"] = M_new
        li["parent_joint_position_world_xyz"] = M_new[:3, 3].tolist()
        rpy_w = R.from_matrix(M_new[:3, :3]).as_euler("xyz", degrees=False).tolist()
        li["parent_joint_position_world_rpy"] = [
            round(a, 9) if abs(a) < 1e-9 else a for a in rpy_w
        ]

        aw = np.asarray(li.get("parent_joint_axis_world", [0.0, 0.0, 1.0]), dtype=np.float64)
        aw_n = T[:3, :3] @ aw
        norm = np.linalg.norm(aw_n)
        if norm > 1e-9:
            aw_n = aw_n / norm
        li["parent_joint_axis_world"] = aw_n.tolist()

        for mesh_item in li.get("mesh", []):
            for _rel_path, pose in mesh_item.items():
                xyz = np.asarray(pose["position_xyz"], dtype=np.float64)
                xyz_h = np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64)
                xyz_new = (T @ xyz_h)[:3]
                pose["position_xyz"] = xyz_new.tolist()
                rpy_old = pose["position_rpy"]
                R_old = R.from_euler("xyz", rpy_old, degrees=False).as_matrix()
                R_new = T[:3, :3] @ R_old
                rpy_new = R.from_matrix(R_new).as_euler("xyz", degrees=False).tolist()
                pose["position_rpy"] = [
                    round(a, 9) if abs(a) < 1e-9 else a for a in rpy_new
                ]

    for link_name in link_names:
        li = obj_info_dict[link_name]
        parent = li.get("parent")
        if parent is None:
            continue
        if parent not in obj_info_dict:
            continue
        T_parent = np.asarray(obj_info_dict[parent]["parent_joint_matrix"], dtype=np.float64)
        T_child = np.asarray(li["parent_joint_matrix"], dtype=np.float64)
        T_rel = np.linalg.inv(T_parent) @ T_child
        li["parent_joint_position"] = T_rel[:3, 3].tolist()
        rpy_rel = R.from_matrix(T_rel[:3, :3]).as_euler("xyz", degrees=False).tolist()
        li["parent_joint_rpy"] = [
            round(a, 9) if abs(a) < 1e-9 else a for a in rpy_rel
        ]
        R_parent = T_parent[:3, :3]
        aw = np.asarray(li["parent_joint_axis_world"], dtype=np.float64)
        al = np.linalg.inv(R_parent) @ aw
        norm = np.linalg.norm(al)
        if norm > 1e-9:
            al = al / norm
        li["parent_joint_axis"] = al.tolist()

    return obj_info_dict


if __name__ == "__main__":
    args = make_args()
    print(f"{args.from_urdf}")

    if args.normals and not args.from_urdf:
        if args.isfolder:
            dir_path = args.input_folder
            obj_dirs = os.listdir(dir_path)
            obj_nums = 0
            exist_flag=True
            for obj_idx, obj_name in enumerate(obj_dirs):
                obj_path  = os.path.join(dir_path, obj_name)
                obj_json_path = os.path.join(obj_path, 'result.json')

                with open(obj_json_path, 'r') as f:
                    obj_info = json.load(f)
                    part_list = find_objs_by_category(obj_info, args.partname)
                    if part_list is None:
                        continue

                    for part in part_list:
                        part_obj_path = os.path.join(dir_path, obj_name, 'textured_objs', f'{part}'+'.obj')
                        if not os.path.exists(part_obj_path):
                            print("the part is missing, we skip this part!!!")
                            exist_flag = False
                            continue
                        re_calc_normals_w_mtl(part_obj_path, args.output_folder, str(obj_nums), part)
                        exist_flag=True
                    if exist_flag == True:
                        obj_nums+=1

    elif args.from_urdf:
        if args.isfolder:
            dir_path = args.input_folder
            obj_dirs = sorted(os.listdir(dir_path))  # 排序确保顺序一致
            obj_nums = 0
            exist_flag=True
            # 用于存储原始物体ID和mesh路径映射信息
            origin_info = {}
            for obj_idx, obj_name in enumerate(obj_dirs):
                try:
                    obj_path = os.path.join(dir_path, obj_name)

                    # 确保obj_name是文件夹名，只处理目录
                    if not os.path.isdir(obj_path):
                        print(f"跳过非目录项: {obj_name}")
                        continue

                    print(f"\n{'='*60}")
                    print(f"处理第 {obj_idx} 个物体: {obj_name}")
                    print(f"{'='*60}")
                    obj_urdf_path = os.path.join(obj_path, 'mobility.urdf')
                    # 处理Artvip数据集的URDF路径
                    if not os.path.exists(obj_urdf_path):
                        obj_urdf_path = os.path.join(obj_path, 'scene.urdf')

                        if not os.path.exists(obj_urdf_path):
                            print(f"警告: 物体 {obj_name} 没有找到URDF文件，跳过")
                            continue

                    print(f"使用URDF文件: {obj_urdf_path}")

                    try:
                        obj_tree = ET.parse(obj_urdf_path)
                        obj_root = obj_tree.getroot()
                    except Exception as e:
                        print(f"错误: 解析URDF文件失败 (物体 {obj_name}): {str(e)}")
                        continue

                    # 先收集所有link名称，用于验证关节
                    all_link_names = set()
                    for link in obj_root.findall('link'):
                        link_name = link.get('name')
                        if link_name:
                            all_link_names.add(link_name)

                    print(f"URDF中包含 {len(all_link_names)} 个链接")

                    joint_map = {}
                    invalid_joints = []
                    for joint in obj_root.findall('joint'):
                        try:
                            joint_name = joint.get('name')
                            parent_elem = joint.find('parent')
                            child_elem = joint.find('child')

                            if parent_elem is None or child_elem is None:
                                print(f"警告: 关节 '{joint_name}' 缺少parent或child元素，跳过")
                                invalid_joints.append(joint_name)
                                continue

                            parent_link = parent_elem.get('link')
                            child_link = child_elem.get('link')
                            joint_type = joint.get('type')

                            if parent_link is None or child_link is None:
                                print(f"警告: 关节 '{joint_name}' 的parent或child link为空，跳过")
                                invalid_joints.append(joint_name)
                                continue

                            # 验证parent和child link是否存在
                            if parent_link not in all_link_names:
                                print(f"警告: 关节 '{joint_name}' 的parent link '{parent_link}' 不存在，跳过")
                                invalid_joints.append(joint_name)
                                continue

                            if child_link not in all_link_names:
                                print(f"警告: 关节 '{joint_name}' 的child link '{child_link}' 不存在，跳过")
                                invalid_joints.append(joint_name)
                                continue

                            # 提取关节坐标(origin的xyz和rpy) - 遵循ROS右手坐标系
                            origin = joint.find('origin')
                            if origin is not None:
                                try:
                                    xyz_str = origin.get('xyz', '0 0 0')
                                    rpy_str = origin.get('rpy', '0 0 0')
                                    xyz = [float(coord) for coord in xyz_str.split()]
                                    rpy = [float(angle) for angle in rpy_str.split()]
                                    if len(xyz) != 3:
                                        print(f"警告: 关节 '{joint_name}' 的xyz格式错误，使用默认值")
                                        xyz = [0.0, 0.0, 0.0]
                                    if len(rpy) != 3:
                                        print(f"警告: 关节 '{joint_name}' 的rpy格式错误，使用默认值")
                                        rpy = [0.0, 0.0, 0.0]
                                except (ValueError, AttributeError) as e:
                                    print(f"警告: 解析关节 '{joint_name}' 的origin时出错: {str(e)}，使用默认值")
                                    xyz = [0.0, 0.0, 0.0]
                                    rpy = [0.0, 0.0, 0.0]
                            else:
                                xyz = [0.0, 0.0, 0.0]
                                rpy = [0.0, 0.0, 0.0]

                            # 提取关节限制范围
                            limit = joint.find('limit')
                            if limit is not None:
                                try:
                                    lower = float(limit.get('lower', 0.0))
                                    upper = float(limit.get('upper', 0.0))
                                    effort = float(limit.get('effort', 0.0))
                                    velocity = float(limit.get('velocity', 0.0))
                                except (ValueError, TypeError) as e:
                                    print(f"警告: 解析关节 '{joint_name}' 的limit时出错: {str(e)}，使用默认值")
                                    lower = 0.0
                                    upper = 0.0
                                    effort = 0.0
                                    velocity = 0.0
                            else:
                                lower = 0.0
                                upper = 0.0
                                effort = 0.0
                                velocity = 0.0

                            # 提取关节轴 axis（若未指定，URDF 默认 [0, 0, 1]）
                            axis_elem = joint.find('axis')
                            if axis_elem is not None and axis_elem.get('xyz') is not None:
                                axis_str = axis_elem.get('xyz')
                                try:
                                    axis_vals = [float(v) for v in axis_str.split()]
                                    if len(axis_vals) != 3:
                                        axis_vals = [0.0, 0.0, 1.0]
                                except (ValueError, TypeError):
                                    axis_vals = [0.0, 0.0, 1.0]
                            else:
                                axis_vals = [0.0, 0.0, 1.0]

                            joint_map[joint_name] = {
                                'parent': parent_link,
                                'child': child_link,
                                'type': joint_type,
                                'xyz': xyz,
                                'rpy': rpy,
                                'limit': {
                                    'lower': lower,
                                    'upper': upper,
                                    'effort': effort,
                                    'velocity': velocity
                                },
                                'axis': axis_vals,
                            }
                        except Exception as e:
                            print(f"错误: 处理关节时出错: {str(e)}")
                            import traceback
                            traceback.print_exc()
                            continue

                    print(f"成功解析 {len(joint_map)} 个有效关节")
                    if invalid_joints:
                        print(f"警告: 跳过了 {len(invalid_joints)} 个无效关节: {invalid_joints[:5]}{'...' if len(invalid_joints) > 5 else ''}")

                    # 收集link信息
                    obj_mesh_dict = {}
                    links_without_joints = []
                    for link in obj_root.findall('link'):
                        try:
                            link_name = link.get('name')
                            if link_name is None:
                                print(f"警告: 发现没有名称的link，跳过")
                                continue

                            meshes = []

                            # 查找该link下所有的visual元素及其origin
                            # 优先使用visual元素，如果没有则使用collision
                            visual_elements = link.findall('visual')
                            if not visual_elements:
                                visual_elements = link.findall('collision')

                            for visual in visual_elements:
                                try:
                                    geometry = visual.find('geometry')
                                    if geometry is None:
                                        continue
                                    mesh = geometry.find('mesh')
                                    if mesh is not None:
                                        mesh_filename = mesh.get('filename')
                                        if mesh_filename is None:
                                            continue
                                        if mesh_filename.startswith("./"):
                                            mesh_filename = mesh_filename[2:]

                                        # 获取mesh相对于link的origin（遵循ROS坐标系）
                                        origin = visual.find('origin')
                                        if origin is not None:
                                            try:
                                                xyz_str = origin.get('xyz', '0 0 0')
                                                rpy_str = origin.get('rpy', '0 0 0')
                                                xyz = [float(coord) for coord in xyz_str.split()]
                                                rpy = [float(angle) for angle in rpy_str.split()]
                                                if len(xyz) != 3:
                                                    xyz = [0.0, 0.0, 0.0]
                                                if len(rpy) != 3:
                                                    rpy = [0.0, 0.0, 0.0]
                                            except (ValueError, AttributeError) as e:
                                                print(f"警告: 解析link '{link_name}' 的mesh origin时出错: {str(e)}，使用默认值")
                                                xyz = [0.0, 0.0, 0.0]
                                                rpy = [0.0, 0.0, 0.0]
                                        else:
                                            xyz = [0.0, 0.0, 0.0]
                                            rpy = [0.0, 0.0, 0.0]

                                        meshes.append({
                                            'path': os.path.join(obj_path, mesh_filename),
                                            'relative_xyz': xyz,
                                            'relative_rpy': rpy
                                        })
                                except Exception as e:
                                    print(f"警告: 处理link '{link_name}' 的visual元素时出错: {str(e)}")
                                    continue

                            # 查找该link的父节点信息
                            parent_link = None
                            joint_type = None
                            joint_xyz = [0.0, 0.0, 0.0]  # 相对父节点的坐标
                            joint_rpy = [0.0, 0.0, 0.0]  # 相对父节点的旋转
                            joint_limit = {}
                            joint_axis = [0.0, 0.0, 1.0]

                            # 遍历所有关节，找到当前link作为子节点的关节
                            for joint in joint_map.values():
                                if joint['child'] == link_name:
                                    parent_link = joint['parent']
                                    joint_type = joint['type']
                                    joint_xyz = joint['xyz']
                                    joint_rpy = joint['rpy']
                                    joint_limit = joint['limit']
                                    joint_axis = joint['axis']
                                    break

                            # 记录没有关节的link（可能是根节点）
                            if parent_link is None:
                                links_without_joints.append(link_name)

                            # 构建link字典
                            link_dict = {
                                'mesh': meshes,
                                'parent': parent_link,
                                'parent_joint_type': joint_type,
                                'parent_joint_position': joint_xyz,
                                'parent_joint_rpy': joint_rpy,
                                'parent_joint_limit': joint_limit,
                                'parent_joint_axis': joint_axis,
                                'parent_joint_position_world_xyz': [0.0, 0.0, 0.0],
                                'parent_joint_position_world_rpy': [0.0, 0.0, 0.0],
                                'parent_joint_matrix': np.eye(4)
                            }
                            obj_mesh_dict[link_name] = link_dict
                        except Exception as e:
                            print(f"错误: 处理link时出错: {str(e)}")
                            import traceback
                            traceback.print_exc()
                            continue

                    print(f"成功解析 {len(obj_mesh_dict)} 个链接")
                    if links_without_joints:
                        print(f"信息: 发现 {len(links_without_joints)} 个根节点（无父关节）: {links_without_joints[:5]}{'...' if len(links_without_joints) > 5 else ''}")

                    # 将外部旋转施加在 root(l_world) 下的 fixed base_link 上，
                    # 让 l_world 保持为原点/无旋转，同时整棵子树一起旋转
                    root_link_name = None
                    for ln, linfo in obj_mesh_dict.items():
                        if linfo.get("parent") is None:
                            root_link_name = ln
                            break
                    base_link_name = None
                    if root_link_name is not None:
                        for ln, linfo in obj_mesh_dict.items():
                            if linfo.get("parent") == root_link_name and linfo.get("parent_joint_type") == "fixed":
                                base_link_name = ln
                                break

                    if base_link_name is not None:
                        # 保留原有固定修正：绕 X 轴 -90 度
                        T_base = np.eye(4, dtype=np.float64)
                        T_base[:3, :3] = _axis_str_to_rotation_matrix("x", -90.0)

                        # 额外外部旋转（可选）
                        T_extra = np.eye(4, dtype=np.float64)
                        if abs(float(args.degree)) > 1e-9:
                            T_extra[:3, :3] = _axis_str_to_rotation_matrix(args.axis, float(args.degree))

                        # 总修正 = 额外旋转 × 固定 X-90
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
                            f"(parent={root_link_name}, axis={args.axis}, degree={args.degree})"
                        )
                    else:
                        print("警告: 未找到 root 下的 fixed base_link，跳过旋转施加步骤")

                    # 步骤1: 计算所有关节在世界坐标系中的位姿（基于原始URDF数据，不旋转）
                    print(f"开始计算世界坐标系位姿（原始URDF数据）...")
                    world_pose_cache = {}
                    error_log = []
                    failed_links = []
                    for link_name in obj_mesh_dict.keys():
                        try:
                            world_pose = get_world_pose(link_name, obj_mesh_dict, world_pose_cache, error_log=error_log)
                            obj_mesh_dict[link_name]['parent_joint_position_world_xyz'] = world_pose['xyz']
                            obj_mesh_dict[link_name]['parent_joint_position_world_rpy'] = world_pose['rpy']
                            obj_mesh_dict[link_name]['parent_joint_matrix'] = world_pose['matrix']
                            # 记录关节轴在世界坐标系下的方向（原始）
                            obj_mesh_dict[link_name]['parent_joint_axis_world'] = world_pose['axis_world']
                        except Exception as e:
                            print(f"错误: 计算link '{link_name}' 的世界位姿失败: {str(e)}")
                            failed_links.append(link_name)
                            # 使用默认值，确保不会丢失数据
                            obj_mesh_dict[link_name]['parent_joint_position_world_xyz'] = [0.0, 0.0, 0.0]
                            obj_mesh_dict[link_name]['parent_joint_position_world_rpy'] = [0.0, 0.0, 0.0]
                            obj_mesh_dict[link_name]['parent_joint_matrix'] = np.eye(4).tolist()
                            obj_mesh_dict[link_name]['parent_joint_axis_world'] = [0.0, 0.0, 1.0]

                    if failed_links:
                        print(f"警告: 以下 {len(failed_links)} 个链接的世界位姿计算失败，已使用默认值: {failed_links[:5]}{'...' if len(failed_links) > 5 else ''}")
                    if error_log:
                        print(f"信息: 处理过程中记录了 {len(error_log)} 条信息/警告")

                    print(f"成功计算 {len(obj_mesh_dict) - len(failed_links)}/{len(obj_mesh_dict)} 个链接的世界位姿")

                    # 物体整体居中（AABB center）：
                    # 将平移量收进 l_world->base_link 的 fixed 关节局部 xyz，使 l_world 保持原点不动
                    if base_link_name is not None:
                        center = _compute_object_aabb_center_from_urdf_meshes(obj_mesh_dict)
                        if center is not None:
                            delta = (-center).tolist()
                            old_xyz = obj_mesh_dict[base_link_name].get("parent_joint_position", [0.0, 0.0, 0.0])
                            new_xyz = [
                                float(old_xyz[0]) + float(delta[0]),
                                float(old_xyz[1]) + float(delta[1]),
                                float(old_xyz[2]) + float(delta[2]),
                            ]
                            obj_mesh_dict[base_link_name]["parent_joint_position"] = new_xyz
                            print(
                                f"AABB 居中: base_link={base_link_name} "
                                f"center={center.tolist()} delta={delta}"
                            )

                            # 重新计算所有 link 的世界位姿/世界轴（只涉及平移，不改局部 rpy/axis）
                            world_pose_cache = {}
                            error_log = []
                            failed_links = []
                            for link_name in obj_mesh_dict.keys():
                                try:
                                    world_pose = get_world_pose(
                                        link_name, obj_mesh_dict, world_pose_cache, error_log=error_log
                                    )
                                    obj_mesh_dict[link_name]['parent_joint_position_world_xyz'] = world_pose['xyz']
                                    obj_mesh_dict[link_name]['parent_joint_position_world_rpy'] = world_pose['rpy']
                                    obj_mesh_dict[link_name]['parent_joint_matrix'] = world_pose['matrix']
                                    obj_mesh_dict[link_name]['parent_joint_axis_world'] = world_pose['axis_world']
                                except Exception as e:
                                    print(f"错误: (居中后) 计算link '{link_name}' 的世界位姿失败: {str(e)}")
                                    failed_links.append(link_name)
                                    obj_mesh_dict[link_name]['parent_joint_position_world_xyz'] = [0.0, 0.0, 0.0]
                                    obj_mesh_dict[link_name]['parent_joint_position_world_rpy'] = [0.0, 0.0, 0.0]
                                    obj_mesh_dict[link_name]['parent_joint_matrix'] = np.eye(4).tolist()
                                    obj_mesh_dict[link_name]['parent_joint_axis_world'] = [0.0, 0.0, 1.0]
                        else:
                            print("警告: AABB 居中失败（未扫描到 mesh 顶点），跳过居中")
                    else:
                        print("警告: 未找到 base_link，跳过 AABB 居中")

                    # 处理并保存模型，同时计算mesh的世界坐标
                    obj_info_dict = obj_mesh_dict
                    processed_meshes = 0
                    skipped_meshes = 0
                    # 初始化当前物体的origin信息
                    # original_obj_id存储源文件夹下的文件夹名
                    origin_info[str(obj_idx)] = {
                        'original_obj_id': obj_name,  # 源文件夹下的物体文件夹名
                        'meshes': {}
                    }

                    for link_name in obj_mesh_dict.keys():
                        link_info = obj_mesh_dict[link_name]
                        if not link_info['mesh']:  # 如果没有mesh，跳过
                            continue

                        # 获取link在世界坐标系中的位姿（包含4x4矩阵）
                        # 确保matrix是numpy数组
                        matrix = link_info['parent_joint_matrix']
                        if isinstance(matrix, list):
                            matrix = np.array(matrix)

                        link_world_pose = {
                            'xyz': link_info['parent_joint_position_world_xyz'],
                            'rpy': link_info['parent_joint_position_world_rpy'],
                            'matrix': matrix
                        }

                        link_mesh_list = []

                        for idx, mesh_info in enumerate(link_info['mesh']):
                            try:
                                mesh_path = mesh_info['path']
                                mesh_rel_xyz = mesh_info['relative_xyz']
                                mesh_rel_rpy = mesh_info['relative_rpy']

                                # 计算原始mesh相对于输入文件夹的相对路径
                                try:
                                    # 获取相对于输入文件夹的路径
                                    original_mesh_relative_path = os.path.relpath(mesh_path, dir_path)
                                except ValueError:
                                    # 如果无法计算相对路径（跨驱动器等），使用相对于obj_path的路径
                                    original_mesh_relative_path = os.path.relpath(mesh_path, obj_path)

                                # 步骤2: 计算mesh在世界坐标系中的绝对位置和旋转（原始URDF数据）
                                mesh_world_xyz, mesh_world_rpy = transform_relative_to_world(
                                    mesh_rel_xyz, mesh_rel_rpy,
                                    link_world_pose
                                )

                                # 新mesh相对于输出文件夹的相对路径
                                new_mesh_relative_path = os.path.join(str(obj_idx), link_name, f"{idx}.obj")
                                mesh_out_path = os.path.join(args.output_folder, new_mesh_relative_path)

                                if not os.path.exists(os.path.dirname(mesh_out_path)):
                                    os.makedirs(os.path.dirname(mesh_out_path), exist_ok=True)

                                if not os.path.exists(mesh_path):
                                    print(f"警告: mesh文件不存在: {mesh_path}")
                                    skipped_meshes += 1
                                    # 记录路径映射关系
                                    origin_info[str(obj_idx)]['meshes'][new_mesh_relative_path] = original_mesh_relative_path
                                    continue

                                # 重新计算法线并保存（使用修正后的变换方法）
                                try:
                                    re_calc_normals_with_transform(obj_path=mesh_path, out_path=mesh_out_path,
                                                                 xyz=mesh_world_xyz, rpy=mesh_world_rpy)
                                    processed_meshes += 1
                                except Exception as e:
                                    print(f"错误: 处理mesh文件失败 {mesh_path}: {str(e)}")
                                    skipped_meshes += 1
                                    # 即使处理失败，也记录路径映射关系
                                    origin_info[str(obj_idx)]['meshes'][new_mesh_relative_path] = original_mesh_relative_path
                                    continue

                                # 记录路径映射关系：新mesh路径 -> 旧mesh路径
                                origin_info[str(obj_idx)]['meshes'][new_mesh_relative_path] = original_mesh_relative_path

                                # 构建包含路径和世界坐标的字典
                                mesh_rel_path = os.path.join(link_name, f"{idx}.obj")
                                link_mesh_list.append({
                                    mesh_rel_path: {
                                        'position_xyz': mesh_world_xyz,
                                        'position_rpy': mesh_world_rpy
                                    }
                                })
                            except Exception as e:
                                print(f"错误: 处理link '{link_name}' 的mesh {idx} 时出错: {str(e)}")
                                skipped_meshes += 1
                                continue

                        obj_info_dict[link_name]['mesh'] = link_mesh_list

                    print(f"成功处理 {processed_meshes} 个mesh文件，跳过 {skipped_meshes} 个")

                    # 保存包含世界坐标系关节信息的字典到json
                    json_path = os.path.join(args.output_folder, str(obj_idx), 'obj_info.json')

                    # 确保输出目录存在
                    os.makedirs(os.path.dirname(json_path), exist_ok=True)

                    # 转换所有ndarray为列表，以便JSON序列化
                    serializable_dict = convert_ndarrays_to_lists(obj_info_dict)

                    with open(json_path, "w") as f:
                        json.dump(serializable_dict, f, indent=2)

                    print(f"成功保存物体信息到: {json_path}")
                    print(f"物体 {obj_name} 处理完成\n")

                except Exception as e:
                    print(f"错误: 处理物体 {obj_name} 时发生严重错误: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    # 即使处理失败，也记录原始物体信息（如果已初始化）
                    if str(obj_idx) not in origin_info:
                        origin_info[str(obj_idx)] = {
                            'original_obj_id': obj_name,
                            'meshes': {}
                        }
                    continue

            # 在处理完所有物体后，保存origin_info.json
            if origin_info:
                origin_info_path = os.path.join(args.output_folder, 'origin_info.json')
                try:
                    with open(origin_info_path, "w", encoding='utf-8') as f:
                        json.dump(origin_info, f, indent=2, ensure_ascii=False)
                    print(f"\n{'='*60}")
                    print(f"成功保存原始物体映射信息到: {origin_info_path}")
                    print(f"共记录了 {len(origin_info)} 个物体的映射关系")
                    print(f"{'='*60}\n")
                except Exception as e:
                    print(f"错误: 保存origin_info.json失败: {str(e)}")
                    import traceback
                    traceback.print_exc()

        else:
            obj_path = args.input_obj
            re_calc_normals_single(obj_path, args.output_obj)

    else:
        dir_path = args.input_folder
        parts = os.listdir(dir_path)
        paths = [f"{dir_path}/{part}" for part in parts if part.endswith('obj')]
        for obj_path in paths:
            make_water_tight(obj_path)
