#!/usr/bin/env python3
"""
Convert PartNet Mobility objects to USD format with three-level hierarchy:
Group -> Xform -> Mesh

Usage:
    python convert_to_usd_final_version.py <input_dir> --output_dir <output_dir>
"""

import os
import json
import argparse
import numpy as np
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

try:
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Sdf, Tf
    try:
        from pxr import PhysxSchema
    except ImportError:
        # PhysxSchema might not be available in all USD versions
        PhysxSchema = None
    import trimesh
except ImportError as e:
    print(f"Error importing required packages: {e}")
    print("Please ensure you have pxr (USD) and trimesh installed")
    raise


def parse_mass(mass_str: Any) -> float:
    """Parse mass value.

    Accepts either:
      - numeric (float/int): treated as kg
      - string like '0.6 kg': parsed as float
    """
    if mass_str is None:
        return 0.0
    if isinstance(mass_str, (int, float)):
        return float(mass_str)
    try:
        return float(str(mass_str).split()[0])
    except Exception:
        return 0.0


def parse_density(density_str: Any) -> float:
    """Parse density value.

    Accepts either:
      - numeric (float/int): treated as kg/m^3
      - string like '1250 kg/m^3': parsed as float
    """
    if density_str is None:
        return 0.0
    if isinstance(density_str, (int, float)):
        return float(density_str)
    try:
        return float(str(density_str).split()[0])
    except Exception:
        return 0.0


def radians_to_degrees(radians: float) -> float:
    """Convert radians to degrees."""
    return radians * 180.0 / math.pi


def rpy_to_quat(rpy: List[float]) -> Gf.Quatf:
    """Convert roll-pitch-yaw (in radians) to quaternion."""
    roll, pitch, yaw = rpy
    # Convert RPY to quaternion
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return Gf.Quatf(w, x, y, z)


# USD Revolute/Prismatic: physics:axis is only X|Y|Z (DOF axis in joint frame).
# Arbitrary hinge/slide directions use LocalRot0/LocalRot1, not a dominant-world-axis pick.
USD_JOINT_DOF_AXIS = "Z"


def _canonical_axis_unit(axis_token: str) -> np.ndarray:
    if axis_token == "X":
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if axis_token == "Y":
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def quat_align_joint_dof_axis_to_direction(
    axis_token: str,
    direction: List[float],
) -> Tuple[Gf.Quatf, bool]:
    """
    Quaternion (w,x,y,z) for rotation R where R @ e_dof == normalize(direction).
    e_dof is the unit vector for physics:axis (X/Y/Z) in the joint frame.
    """
    v = np.asarray(direction, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return Gf.Quatf(1.0, 0.0, 0.0, 0.0), False

    target = v / n
    e = _canonical_axis_unit(axis_token)
    cross = np.cross(e, target)
    dot = float(np.clip(np.dot(e, target), -1.0, 1.0))
    cross_norm = float(np.linalg.norm(cross))

    if cross_norm < 1e-12:
        if dot > 0.0:
            return Gf.Quatf(1.0, 0.0, 0.0, 0.0), True
        if abs(e[0]) < 0.9:
            perp = np.cross(e, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        else:
            perp = np.cross(e, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        perp = perp / np.linalg.norm(perp)
        return Gf.Quatf(0.0, float(perp[0]), float(perp[1]), float(perp[2])), True

    axis_rot = cross / cross_norm
    angle = math.atan2(cross_norm, dot)
    half = 0.5 * angle
    s = math.sin(half)
    w = math.cos(half)
    return Gf.Quatf(w, float(axis_rot[0] * s), float(axis_rot[1] * s), float(axis_rot[2] * s)), True


def load_obj_mesh(
    obj_path: str,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, List[int]]]:
    """
    Load OBJ file and return vertices, face indices, optional UVs, and per-material face indices.

    Returns:
        vertices: (N, 3) float32
        faces: (F, 3) int32
        uvs: (N, 2) float32 or None
        material_faces: dict mapping material/geometry name -> list of face indices (in [0, F-1])
    """
    try:
        loaded = trimesh.load(obj_path)
        material_faces: Dict[str, List[int]] = {}

        # Handle Scene (multiple meshes, typically per-material geometry)
        if isinstance(loaded, trimesh.Scene):
            geoms = list(loaded.geometry.items())  # (name, Trimesh)
            if len(geoms) == 0:
                raise ValueError(f"No meshes found in scene: {obj_path}")

            # Concatenate all geometries into a single mesh while tracking face ranges per geometry
            meshes = [g for _, g in geoms]
            mesh = trimesh.util.concatenate(meshes)

            # Compute face index ranges per original geometry
            # Try to use material name from geometry, fallback to geometry name
            face_offset = 0
            for geom_name, g in geoms:
                n_faces = len(g.faces)
                if n_faces > 0:
                    # Try to get material name from geometry
                    material_name = geom_name  # Default to geometry name
                    try:
                        if hasattr(g, "visual") and hasattr(g.visual, "material"):
                            mat = g.visual.material
                            if hasattr(mat, "name") and mat.name:
                                material_name = mat.name
                    except Exception:
                        pass  # Use geometry name as fallback

                    material_faces[material_name] = list(range(face_offset, face_offset + n_faces))
                    face_offset += n_faces
        else:
            # Single mesh case: get material name from mesh if available
            mesh = loaded
            if not hasattr(mesh, "faces"):
                raise ValueError(f"Invalid mesh object: {type(mesh)}")
            n_faces = len(mesh.faces)

            # Try to get material name from mesh visual
            material_name = "default"
            try:
                if hasattr(mesh, "visual") and hasattr(mesh.visual, "material"):
                    mat = mesh.visual.material
                    if hasattr(mat, "name") and mat.name:
                        material_name = mat.name
                    elif hasattr(mat, "main_color") and hasattr(mat, "__class__"):
                        # Fallback: use material class name or generate from properties
                        material_name = getattr(mat, "name", "default")
            except Exception as mat_e:
                print(f"Warning: Could not extract material name from mesh: {mat_e}")

            material_faces[material_name] = list(range(n_faces))

        if not hasattr(mesh, "vertices") or not hasattr(mesh, "faces"):
            raise ValueError(f"Invalid mesh object: {type(mesh)}")

        vertices = np.array(mesh.vertices, dtype=np.float32)
        faces = np.array(mesh.faces, dtype=np.int32)

        # Try to get UVs from mesh.visual.uv
        uvs = None
        try:
            if hasattr(mesh, "visual") and getattr(mesh.visual, "uv", None) is not None:
                uvs = np.array(mesh.visual.uv, dtype=np.float32)
                # If UVs don't match vertex count, try to handle it
                if uvs.shape[0] != vertices.shape[0]:
                    print(
                        f"Warning: UV count ({uvs.shape[0]}) does not match vertex count "
                        f"({vertices.shape[0]}) in {obj_path}."
                    )
                    # If we have fewer UVs than vertices, we can't use them directly
                    # But if we have more, we might be able to use the first N
                    if uvs.shape[0] < vertices.shape[0]:
                        print(f"  UV count is less than vertex count, will generate default UVs if needed.")
                        uvs = None
                    else:
                        # Use first N UVs matching vertex count
                        uvs = uvs[:vertices.shape[0]]
                        print(f"  Using first {vertices.shape[0]} UVs.")
        except Exception as uv_e:
            print(f"Warning: Error reading UVs from {obj_path}: {uv_e}")
            uvs = None

        print(f"Loaded mesh: {len(vertices)} vertices, {len(faces)} faces from {obj_path}")

        return vertices, faces, uvs, material_faces
    except Exception as e:
        print(f"Error loading OBJ file {obj_path}: {e}")
        import traceback
        traceback.print_exc()
        raise


def resolve_mesh_and_mtl_paths(
    obj_path: Path,
    input_dir: Path,
    mesh_mapping: Optional[Dict[str, str]] = None,
    original_base_path: Optional[str] = None,
    obj_key: Optional[str] = None,
) -> Tuple[Path, Path]:
    """
    Resolve final OBJ/MTL paths.
    Prefer original mesh via mapping when available; otherwise use processed mesh.
    """
    rel_obj_path = obj_path.relative_to(input_dir)
    rel_obj_path_str = str(rel_obj_path).replace("\\", "/")
    mapping_key = f"{obj_key}/{rel_obj_path_str}" if obj_key else rel_obj_path_str

    final_obj_path = obj_path
    final_mtl_path = obj_path.with_suffix(".mtl")

    if mesh_mapping and original_base_path and mapping_key in mesh_mapping:
        original_mesh_rel = mesh_mapping[mapping_key]
        original_mesh_path = Path(original_base_path) / original_mesh_rel
        if original_mesh_path.exists():
            final_obj_path = original_mesh_path
            final_mtl_path = original_mesh_path.with_suffix(".mtl")
            print(f"Using original mesh: {final_obj_path}")
        else:
            print(
                f"Warning: Original mesh not found: {original_mesh_path}, "
                f"using processed mesh: {obj_path}"
            )

    return final_obj_path, final_mtl_path


def parse_mtl_file(mtl_path: str) -> Dict[str, Dict]:
    """
    Parse MTL file and return a dictionary of material properties.

    MTL format:
    - Ns: Shininess (specular exponent) -> convert to roughness
    - Ka: Ambient color
    - Kd: Diffuse color -> diffuseColor
    - Ks: Specular color -> specularColor
    - Ke: Emissive color -> emissiveColor
    - Ni: Index of refraction
    - d: Dissolve (opacity) -> opacity
    - illum: Illumination model

    Returns:
        Dictionary mapping material name to properties
    """
    materials = {}
    current_material = None

    if not os.path.exists(mtl_path):
        return materials

    try:
        with open(mtl_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                if not parts:
                    continue

                command = parts[0].lower()

                if command == 'newmtl':
                    # New material definition
                    if len(parts) > 1:
                        current_material = ' '.join(parts[1:])
                        materials[current_material] = {
                            'Ns': 0.0,  # Shininess
                            'Ka': [1.0, 1.0, 1.0],  # Ambient
                            'Kd': [0.7, 0.7, 0.7],  # Diffuse
                            'Ks': [0.0, 0.0, 0.0],  # Specular
                            'Ke': [0.0, 0.0, 0.0],  # Emissive
                            'Ni': 1.0,  # IOR
                            'd': 1.0,  # Opacity
                            'illum': 2
                        }

                elif current_material and command in [
                    'ns', 'ka', 'kd', 'ks', 'ke', 'ni', 'd', 'illum',
                    'map_kd', 'map_pm', 'map_pr'
                ]:
                    # Parse material properties
                    if command == 'ns':
                        # Shininess (0-1000, typically 0-128)
                        materials[current_material]['Ns'] = float(parts[1]) if len(parts) > 1 else 0.0
                    elif command == 'ka':
                        # Ambient color (RGB)
                        if len(parts) >= 4:
                            materials[current_material]['Ka'] = [float(parts[1]), float(parts[2]), float(parts[3])]
                    elif command == 'kd':
                        # Diffuse color (RGB)
                        if len(parts) >= 4:
                            materials[current_material]['Kd'] = [float(parts[1]), float(parts[2]), float(parts[3])]
                    elif command == 'ks':
                        # Specular color (RGB)
                        if len(parts) >= 4:
                            materials[current_material]['Ks'] = [float(parts[1]), float(parts[2]), float(parts[3])]
                    elif command == 'ke':
                        # Emissive color (RGB)
                        if len(parts) >= 4:
                            materials[current_material]['Ke'] = [float(parts[1]), float(parts[2]), float(parts[3])]
                    elif command == 'ni':
                        # Index of refraction
                        materials[current_material]['Ni'] = float(parts[1]) if len(parts) > 1 else 1.0
                    elif command == 'd':
                        # Dissolve (opacity, 0-1)
                        materials[current_material]['d'] = float(parts[1]) if len(parts) > 1 else 1.0
                    elif command == 'illum':
                        # Illumination model
                        materials[current_material]['illum'] = int(parts[1]) if len(parts) > 1 else 2
                    elif command == 'map_kd':
                        # Diffuse texture map
                        # Handle paths that may contain spaces or be absolute paths
                        # Join all parts after "map_Kd" to handle paths with spaces
                        if len(parts) >= 2:
                            # Join all remaining parts to handle paths with spaces
                            texture_path = ' '.join(parts[1:])
                            # Remove quotes if present
                            texture_path = texture_path.strip().strip('"').strip("'")
                            materials[current_material]['map_Kd'] = texture_path
                    elif command in ('map_pm', 'map_pr'):
                        # Common PBR MTL extensions used by the generated assets:
                        # map_Pm = metallic, map_Pr = roughness.
                        if len(parts) >= 2:
                            texture_path = ' '.join(parts[1:]).strip().strip('"').strip("'")
                            property_name = 'map_Pm' if command == 'map_pm' else 'map_Pr'
                            materials[current_material][property_name] = texture_path
    except Exception as e:
        print(f"Warning: Error parsing MTL file {mtl_path}: {e}")

    return materials


def shininess_to_roughness(ns: float) -> float:
    """
    Convert MTL shininess (Ns) to USD roughness.
    Ns typically ranges from 0-1000, with common values 0-128.
    Higher Ns = shinier = lower roughness.
    """
    # Map Ns (0-1000) to roughness (0-1)
    # Common mapping: Ns=0 -> roughness=1.0, Ns=1000 -> roughness=0.0
    # Using a logarithmic scale for better distribution
    if ns <= 0:
        return 1.0
    # Clamp Ns to reasonable range and convert
    ns_clamped = min(ns, 1000.0)
    # Inverse relationship: higher Ns -> lower roughness
    roughness = 1.0 - (ns_clamped / 1000.0) * 0.9  # Keep minimum roughness of 0.1
    return max(0.0, min(1.0, roughness))


def create_material_from_mtl(
    stage: Usd.Stage,
    mtl_path: str,
    material_name: str = None,
    texture_dest_dir: Optional[str] = None,
) -> UsdShade.Material:
    """
    Create USD Material from MTL file.
    If MTL file has multiple materials, use the first one or merge them.

    Args:
        stage: USD stage
        mtl_path: Path to MTL file
        material_name: Optional material name (default: derived from MTL file)

    Returns:
        UsdShade.Material object
    """
    # Parse MTL file
    mtl_materials = parse_mtl_file(mtl_path)

    if not mtl_materials:
        # Fallback: create default material
        if material_name is None:
            material_name = "DefaultMaterial"
        safe_name = (
            material_name.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("/", "_")
            .replace("-", "_")
        )
        material_path = f"/Materials/{safe_name}"
    else:
        # Use first material or merge all materials
        # For simplicity, we'll use the first material's properties
        # In a more complex scenario, we might need to handle multiple materials per mesh
        first_mtl_name = list(mtl_materials.keys())[0]
        mtl_props = mtl_materials[first_mtl_name]

        # If multiple materials, create a merged material name
        if material_name is None:
            material_name = first_mtl_name
        safe_name = (
            material_name.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("/", "_")
            .replace("-", "_")
        )
        material_path = f"/Materials/{safe_name}"

    # Create Material prim
    material_prim = stage.DefinePrim(material_path, "Material")
    material = UsdShade.Material(material_prim)

    # Add userProperties:blender:data_name with the material name
    # This stores the original Blender material name for reference
    if mtl_materials:
        first_mtl_name = list(mtl_materials.keys())[0]
        material_prim.CreateAttribute("userProperties:blender:data_name", Sdf.ValueTypeNames.String).Set(first_mtl_name)
    else:
        # Use the provided material_name as fallback
        material_prim.CreateAttribute("userProperties:blender:data_name", Sdf.ValueTypeNames.String).Set(material_name if material_name else "DefaultMaterial")

    # Create PreviewSurface shader
    shader_path = f"{material_path}/PreviewSurface"
    shader_prim = stage.DefinePrim(shader_path, "Shader")
    shader = UsdShade.Shader(shader_prim)
    shader.CreateIdAttr("UsdPreviewSurface")

    # Default values
    diffuse_color = Gf.Vec3f(0.7, 0.7, 0.7)
    specular_color = Gf.Vec3f(0.0, 0.0, 0.0)
    roughness = 0.5
    opacity = 1.0
    emissive_color = Gf.Vec3f(0.0, 0.0, 0.0)
    metallic = 0.0
    texture_path = None

    if mtl_materials:
        # Use MTL properties
        first_mtl_name = list(mtl_materials.keys())[0]
        mtl_props = mtl_materials[first_mtl_name]

        # Convert MTL properties to USD PreviewSurface
        # Kd (diffuse) -> diffuseColor
        kd = mtl_props.get('Kd', [0.7, 0.7, 0.7])
        diffuse_color = Gf.Vec3f(kd[0], kd[1], kd[2])

        # Ks (specular) -> specularColor
        ks = mtl_props.get('Ks', [0.0, 0.0, 0.0])
        specular_color = Gf.Vec3f(ks[0], ks[1], ks[2])

        # Ns (shininess) -> roughness (inverse relationship)
        ns = mtl_props.get('Ns', 0.0)
        roughness = shininess_to_roughness(ns)

        # d (dissolve/opacity) -> opacity
        opacity = mtl_props.get('d', 1.0)

        # Ke (emissive) -> emissiveColor
        ke = mtl_props.get('Ke', [0.0, 0.0, 0.0])
        emissive_color = Gf.Vec3f(ke[0], ke[1], ke[2])

        # Optional diffuse texture map (map_Kd)
        map_kd = mtl_props.get("map_Kd", None)
        if map_kd:
            # Build source texture path based on MTL location
            mtl_dir = os.path.dirname(mtl_path)
            src_texture_path = os.path.abspath(os.path.join(mtl_dir, map_kd))

            # Determine destination directory for textures (e.g., ckpt folder)
            if texture_dest_dir is not None:
                os.makedirs(texture_dest_dir, exist_ok=True)
                dst_filename = os.path.basename(map_kd)
                dst_texture_path = os.path.abspath(os.path.join(texture_dest_dir, dst_filename))

                # Copy texture into destination folder if not already present
                try:
                    if not os.path.exists(dst_texture_path):
                        shutil.copy2(src_texture_path, dst_texture_path)
                except Exception as copy_e:
                    print(f"Warning: Failed to copy texture {src_texture_path} -> {dst_texture_path}: {copy_e}")
                    dst_texture_path = src_texture_path
            else:
                dst_texture_path = src_texture_path

            # Use relative path from USD file: textures/filename
            # This ensures textures are referenced from the textures folder next to the USD file
            if texture_dest_dir is not None and dst_texture_path.startswith(texture_dest_dir):
                texture_filename = os.path.basename(dst_texture_path)
                texture_path = f"textures/{texture_filename}"
            else:
                # Fallback: use just filename if texture wasn't copied
                texture_path = os.path.basename(dst_texture_path)

        # Ni (index of refraction) - USD PreviewSurface doesn't have direct IOR
        # We can use it to estimate metallic if Ni > 1.5 (glass-like)
        ni = mtl_props.get('Ni', 1.0)
        # For glass-like materials (Ni > 1.0), we might want to adjust properties
        # But USD PreviewSurface doesn't support IOR directly, so we'll leave metallic at 0

    # Set base material properties
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(diffuse_color)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(specular_color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(emissive_color)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)

    # If a diffuse texture is specified in the MTL, create a texture reader and connect it
    if texture_path:
        tex_shader_path = f"{material_path}/DiffuseTexture"
        tex_shader_prim = stage.DefinePrim(tex_shader_path, "Shader")
        tex_shader = UsdShade.Shader(tex_shader_prim)
        tex_shader.CreateIdAttr("UsdUVTexture")

        # Set texture file path
        tex_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_path))

        # Connect UV coordinates: use primvar reader to get UVs from mesh
        primvar_reader_path = f"{material_path}/PrimvarReader_st"
        primvar_reader_prim = stage.DefinePrim(primvar_reader_path, "Shader")
        primvar_reader = UsdShade.Shader(primvar_reader_prim)
        primvar_reader.CreateIdAttr("UsdPrimvarReader_float2")
        primvar_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        primvar_reader_output = primvar_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        # Connect primvar reader output to texture shader's st input
        tex_shader.CreateInput("st", Sdf.ValueTypeNames.TexCoord2f).ConnectToSource(primvar_reader_output)

        # Resulting color from texture
        tex_output = tex_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Color3f)

        # Connect texture output to PreviewSurface diffuseColor
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_output)

    # Connect shader to material
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    return material


def create_materials_from_mtl(
    stage: Usd.Stage,
    mtl_path: str,
    link_label: str,
    obj_name: str,
    materials_scope_path: str,
    texture_dest_dir: Optional[str] = None,
) -> Dict[str, UsdShade.Material]:
    """
    Create a USD Material for each `newmtl` entry in the given MTL file.
    Materials are created under the _materials scope.

    Args:
        stage: USD stage
        mtl_path: Path to MTL file
        link_label: Label of the link (for material naming)
        obj_name: Name of the OBJ file (for material naming)
        materials_scope_path: Path to the _materials scope (e.g., "/root/_materials")
        texture_dest_dir: Optional directory for texture files

    Returns:
        Dict mapping mtl material name -> UsdShade.Material
    """
    mtl_materials = parse_mtl_file(mtl_path)
    materials: Dict[str, UsdShade.Material] = {}

    if not mtl_materials:
        return materials

    mtl_dir = os.path.dirname(mtl_path)

    # Track texture files that have been copied to avoid duplicate copies
    # Key: (link_label, obj_name, texture_filename) -> copied_path
    texture_cache = {}

    for mtl_name, mtl_props in mtl_materials.items():
        # Sanitize names for USD paths
        def _sanitize(name: str) -> str:
            if not name:
                return "default"
            cleaned = (
                name.strip()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("/", "_")
                .replace("-", "_")
                .replace(".", "_")
            )
            return Tf.MakeValidIdentifier(cleaned or "default")

        safe_mtl = _sanitize(mtl_name)
        safe_link = _sanitize(link_label) if link_label else "link"
        safe_obj = _sanitize(obj_name) if obj_name else "mesh"

        # Create unique material name: link_obj_mtl
        # Ensure all parts are non-empty
        parts = [p for p in [safe_link, safe_obj, safe_mtl] if p]
        material_name = "_".join(parts) if parts else "default_material"

        # Ensure material_name is not empty
        if not material_name or material_name.strip() == "":
            material_name = f"{safe_link}_{safe_obj}_{safe_mtl}"

        material_path = f"{materials_scope_path}/{material_name}"

        material_prim = stage.DefinePrim(material_path, "Material")
        material = UsdShade.Material(material_prim)

        # Add userProperties:blender:data_name with the original MTL material name
        # This stores the original Blender material name for reference
        material_prim.CreateAttribute("userProperties:blender:data_name", Sdf.ValueTypeNames.String).Set(mtl_name)

        shader_path = f"{material_path}/Principled_BSDF"
        shader_prim = stage.DefinePrim(shader_path, "Shader")
        shader = UsdShade.Shader(shader_prim)
        shader.CreateIdAttr("UsdPreviewSurface")

        # Base properties from MTL
        kd = mtl_props.get("Kd", [0.7, 0.7, 0.7])
        ks = mtl_props.get("Ks", [0.0, 0.0, 0.0])
        ns = mtl_props.get("Ns", 0.0)
        d = mtl_props.get("d", 1.0)
        ke = mtl_props.get("Ke", [0.0, 0.0, 0.0])
        ni = mtl_props.get("Ni", 1.5)  # Index of refraction from MTL, default 1.5

        diffuse_color = Gf.Vec3f(kd[0], kd[1], kd[2])
        specular_color = Gf.Vec3f(ks[0], ks[1], ks[2])
        roughness = shininess_to_roughness(ns)
        opacity = float(d)
        emissive_color = Gf.Vec3f(ke[0], ke[1], ke[2])
        ior = float(ni)  # Use IOR from MTL file

        # Check if texture exists first - if it does, we'll connect texture instead of setting diffuseColor
        map_kd = mtl_props.get("map_Kd", None)
        has_texture = False
        src_texture_path = None
        if map_kd:
            # Handle texture path - may contain spaces, be relative, or absolute
            map_kd_clean = map_kd.strip().strip('"').strip("'")  # Remove quotes if present

            print(f"  Processing texture map_Kd: {map_kd_clean}")

            # Check if path is absolute
            if os.path.isabs(map_kd_clean):
                src_texture_path = map_kd_clean
            else:
                # Relative path: join with MTL directory
                src_texture_path = os.path.abspath(os.path.join(mtl_dir, map_kd_clean))

            # Check if texture file exists
            if not os.path.exists(src_texture_path):
                # Try alternative: check if it's a relative path from MTL dir with different separators
                alt_path = os.path.join(mtl_dir, map_kd_clean.replace("\\", os.sep).replace("/", os.sep))
                if os.path.exists(alt_path) and alt_path != src_texture_path:
                    src_texture_path = alt_path
                    has_texture = True
                    print(f"  Found texture at alternative path: {src_texture_path}")
                else:
                    print(f"Warning: Texture file not found: {src_texture_path}")
                    if alt_path != src_texture_path:
                        print(f"  Also tried alternative path: {alt_path}")
            else:
                has_texture = True
                print(f"  Found texture file: {src_texture_path}")

        # Set shader properties
        # IMPORTANT: Only set diffuseColor if there's no texture - if texture exists, connect it instead
        if not has_texture:
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(diffuse_color)

        # Principled BSDF uses specular as float (0-1), not specularColor
        specular_intensity = max(specular_color[0], specular_color[1], specular_color[2]) if isinstance(specular_color, Gf.Vec3f) else 0.5
        shader.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(specular_intensity)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(emissive_color)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        # Use IOR from MTL file (Ni), default to 1.5 if not specified
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(ior)
        # Clearcoat properties (not in MTL standard, use defaults)
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.03)

        # Texture map if present and file exists
        if has_texture and src_texture_path:
            try:
                # Always copy texture to texture_dest_dir if provided
                # This ensures textures are in a consistent location relative to USD file
                if texture_dest_dir is not None:
                    os.makedirs(texture_dest_dir, exist_ok=True)

                    # Generate unique filename to avoid conflicts between different links
                    # Format: {link_label}_{obj_name}_{original_filename}
                    # IMPORTANT: Preserve the original file extension (png, jpg, etc.)
                    original_filename = os.path.basename(map_kd_clean)
                    if not original_filename:
                        # Fallback: use basename from src_texture_path
                        original_filename = os.path.basename(src_texture_path)

                    filename_base, filename_ext = os.path.splitext(original_filename)
                    # filename_ext includes the dot (e.g., ".png", ".jpg") and is preserved as-is
                    # If no extension, try to detect from src_texture_path
                    if not filename_ext:
                        _, filename_ext = os.path.splitext(src_texture_path)

                    # Reuse the _sanitize function defined above in this loop
                    # safe_link and safe_obj are already computed above, reuse them
                    # Only sanitize the base filename, NOT the extension
                    safe_base = _sanitize(filename_base) if filename_base else "texture"

                    # Create unique filename: link_obj_originalname.ext
                    # The extension (filename_ext) is preserved exactly as in the original file
                    dst_filename = f"{safe_link}_{safe_obj}_{safe_base}{filename_ext}"
                    dst_texture_path = os.path.abspath(os.path.join(texture_dest_dir, dst_filename))

                    try:
                        if not os.path.exists(dst_texture_path):
                            shutil.copy2(src_texture_path, dst_texture_path)
                            print(f"  Copied texture: {src_texture_path} -> {dst_texture_path}")
                        else:
                            print(f"  Texture already exists: {dst_texture_path}")
                    except Exception as copy_e:
                        print(f"Warning: Failed to copy texture {src_texture_path} -> {dst_texture_path}: {copy_e}")
                        import traceback
                        traceback.print_exc()
                        # Fallback: use source path if copy fails
                        dst_texture_path = src_texture_path
                        print(f"  Using source texture path instead: {dst_texture_path}")
                else:
                    # If texture_dest_dir is None, use source path but this should not happen
                    print(f"Warning: texture_dest_dir is None, using source texture path: {src_texture_path}")
                    dst_texture_path = src_texture_path

                # Use relative path from USD file: textures/filename
                # This ensures USD file can find the texture when loaded
                texture_filename = os.path.basename(dst_texture_path)
                texture_asset = f"textures/{texture_filename}"

                print(f"  Creating texture shader for material {mtl_name}:")
                print(f"    Source texture: {src_texture_path}")
                print(f"    Destination texture: {dst_texture_path}")
                print(f"    Texture asset path: {texture_asset}")

                # Create texture shader
                tex_shader_path = f"{material_path}/DiffuseTexture"
                tex_shader_prim = stage.DefinePrim(tex_shader_path, "Shader")
                tex_shader = UsdShade.Shader(tex_shader_prim)
                tex_shader.CreateIdAttr("UsdUVTexture")
                tex_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_asset))
                tex_shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")

                # Set texture wrapping mode
                # wrapS and wrapT control how the texture is repeated when UV coordinates are outside [0,1]
                # "repeat" is the most common mode for diffuse textures
                # Other options: "clamp", "mirror", "black"
                tex_shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                tex_shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")

                # Connect UV coordinates using primvar reader
                # Create a primvar reader shader to read the "st" primvar from the mesh
                # This is the standard way to connect UVs to textures in USD
                primvar_reader_path = f"{material_path}/PrimvarReader_st"
                primvar_reader_prim = stage.DefinePrim(primvar_reader_path, "Shader")
                primvar_reader = UsdShade.Shader(primvar_reader_prim)
                primvar_reader.CreateIdAttr("UsdPrimvarReader_float2")
                # Set the primvar name to "st" - this will read from the mesh's primvars:st
                # The primvar reader will automatically read from the mesh that has this material bound
                primvar_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                # Set default value for primvar reader (fallback if primvar doesn't exist)
                primvar_reader.CreateInput("fallback", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.0, 0.0))
                # Get the output from the primvar reader
                primvar_reader_output = primvar_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

                # Connect primvar reader output to texture shader's st input
                # The st input expects TexCoord2f, which is compatible with Float2 from PrimvarReader
                st_input = tex_shader.CreateInput("st", Sdf.ValueTypeNames.TexCoord2f)
                st_input.ConnectToSource(primvar_reader_output)

                # Get texture output (rgb channel)
                tex_output = tex_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Color3f)

                # Connect texture output to shader's diffuseColor input
                # This replaces the diffuse color value with the texture
                # IMPORTANT: Clear any existing value before connecting
                diffuse_input = shader.GetInput("diffuseColor")
                if diffuse_input:
                    # Disconnect any existing connection
                    if diffuse_input.HasConnectedSource():
                        diffuse_input.DisconnectSource()
                else:
                    diffuse_input = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
                # Connect the texture output to the diffuse color input
                diffuse_input.ConnectToSource(tex_output)
                print(f"  Successfully connected texture '{texture_asset}' to material {mtl_name}")
            except Exception as tex_e:
                print(f"Error creating texture shader for material {mtl_name} (path: {material_path}): {tex_e}")
                import traceback
                traceback.print_exc()
                # Continue without texture - material will use diffuse color instead
                has_texture = False  # Mark as no texture since creation failed

        def _connect_scalar_texture(map_key: str, node_name: str, shader_input_name: str) -> bool:
            """Copy and connect a single-channel PBR texture to PreviewSurface."""
            texture_value = mtl_props.get(map_key)
            if not texture_value:
                return False

            texture_clean = texture_value.strip().strip('"').strip("'")
            if os.path.isabs(texture_clean):
                source_path = texture_clean
            else:
                source_path = os.path.abspath(os.path.join(mtl_dir, texture_clean))

            if not os.path.exists(source_path):
                alternative = os.path.join(
                    mtl_dir, texture_clean.replace("\\", os.sep).replace("/", os.sep)
                )
                if os.path.exists(alternative):
                    source_path = alternative
                else:
                    print(f"Warning: Texture file not found for {map_key}: {source_path}")
                    return False

            try:
                if texture_dest_dir is not None:
                    os.makedirs(texture_dest_dir, exist_ok=True)
                    original_filename = os.path.basename(texture_clean) or os.path.basename(source_path)
                    filename_base, filename_ext = os.path.splitext(original_filename)
                    if not filename_ext:
                        _, filename_ext = os.path.splitext(source_path)
                    safe_base = _sanitize(filename_base) if filename_base else node_name.lower()
                    destination_name = f"{safe_link}_{safe_obj}_{safe_base}{filename_ext}"
                    destination_path = os.path.abspath(
                        os.path.join(texture_dest_dir, destination_name)
                    )
                    if not os.path.exists(destination_path):
                        shutil.copy2(source_path, destination_path)
                        print(f"  Copied {map_key} texture: {source_path} -> {destination_path}")
                else:
                    destination_path = source_path

                texture_asset = f"textures/{os.path.basename(destination_path)}"
                texture_prim = stage.DefinePrim(f"{material_path}/{node_name}", "Shader")
                texture_shader = UsdShade.Shader(texture_prim)
                texture_shader.CreateIdAttr("UsdUVTexture")
                texture_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                    Sdf.AssetPath(texture_asset)
                )
                texture_shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                texture_shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                texture_shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")

                primvar_path = f"{material_path}/PrimvarReader_st"
                primvar_prim = stage.DefinePrim(primvar_path, "Shader")
                primvar = UsdShade.Shader(primvar_prim)
                primvar.CreateIdAttr("UsdPrimvarReader_float2")
                primvar.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                primvar.CreateInput("fallback", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.0, 0.0))
                primvar_output = primvar.CreateOutput("result", Sdf.ValueTypeNames.Float2)
                texture_shader.CreateInput("st", Sdf.ValueTypeNames.TexCoord2f).ConnectToSource(
                    primvar_output
                )

                channel_output = texture_shader.CreateOutput("r", Sdf.ValueTypeNames.Float)
                destination_input = shader.GetInput(shader_input_name)
                if not destination_input:
                    destination_input = shader.CreateInput(shader_input_name, Sdf.ValueTypeNames.Float)
                if destination_input.HasConnectedSource():
                    destination_input.DisconnectSource()
                destination_input.ConnectToSource(channel_output)
                print(f"  Connected {map_key} texture '{texture_asset}' to {shader_input_name}")
                return True
            except Exception as texture_error:
                print(
                    f"Warning: Failed to create {map_key} texture for material "
                    f"{mtl_name}: {texture_error}"
                )
                import traceback
                traceback.print_exc()
                return False

        _connect_scalar_texture("map_Pm", "MetallicTexture", "metallic")
        _connect_scalar_texture("map_Pr", "RoughnessTexture", "roughness")

        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[mtl_name] = material
        print(f"Created material: {mtl_name} -> {material_path} (has_texture: {has_texture})")

    return materials

def create_material(stage: Usd.Stage, material_name: str, material_path: str = None) -> UsdShade.Material:
    """
    Create a USD Material with PreviewSurface shader.
    Material properties are set based on material type keywords.

    Args:
        stage: USD stage
        material_name: Name of the material (e.g., "Plastic and Rubber")
        material_path: Optional path for the material prim (default: /Materials/{material_name})

    Returns:
        UsdShade.Material object
    """
    if material_path is None:
        # Sanitize material name for USD path (replace spaces and special chars)
        safe_name = (
            material_name.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("/", "_")
            .replace("-", "_")
        )
        material_path = f"/Materials/{safe_name}"

    # Create Material prim
    material_prim = stage.DefinePrim(material_path, "Material")
    material = UsdShade.Material(material_prim)

    # Create PreviewSurface shader
    shader_path = f"{material_path}/PreviewSurface"
    shader_prim = stage.DefinePrim(shader_path, "Shader")
    shader = UsdShade.Shader(shader_prim)
    shader.CreateIdAttr("UsdPreviewSurface")

    # Determine material properties based on material name keywords
    material_lower = material_name.lower()

    # Default values
    diffuse_color = Gf.Vec3f(0.7, 0.7, 0.7)  # Gray
    metallic = 0.0
    roughness = 0.5
    specular_color = Gf.Vec3f(0.0, 0.0, 0.0)
    opacity = 1.0

    # Glass materials: high specular, low roughness, potentially transparent
    if "glass" in material_lower:
        diffuse_color = Gf.Vec3f(0.9, 0.9, 0.95)  # Slightly blue-white
        metallic = 0.0
        roughness = 0.1  # Very smooth
        specular_color = Gf.Vec3f(0.8, 0.8, 0.8)  # High specular
        opacity = 0.9  # Slightly transparent

    # Metal materials: high metallic, low roughness
    elif "metal" in material_lower or "steel" in material_lower or "aluminum" in material_lower:
        diffuse_color = Gf.Vec3f(0.6, 0.6, 0.65)  # Metallic gray
        metallic = 0.9
        roughness = 0.2
        specular_color = Gf.Vec3f(0.8, 0.8, 0.8)

    # Plastic materials: medium roughness, low metallic
    elif "plastic" in material_lower:
        diffuse_color = Gf.Vec3f(0.7, 0.7, 0.7)  # Gray
        metallic = 0.0
        roughness = 0.4
        specular_color = Gf.Vec3f(0.2, 0.2, 0.2)

    # Rubber materials: high roughness, low metallic
    elif "rubber" in material_lower:
        diffuse_color = Gf.Vec3f(0.3, 0.3, 0.3)  # Dark gray/black
        metallic = 0.0
        roughness = 0.8  # Very rough
        specular_color = Gf.Vec3f(0.0, 0.0, 0.0)

    # Wood materials: medium roughness, warm color
    elif "wood" in material_lower:
        diffuse_color = Gf.Vec3f(0.6, 0.4, 0.3)  # Brown
        metallic = 0.0
        roughness = 0.6
        specular_color = Gf.Vec3f(0.1, 0.1, 0.1)

    # Set material properties for Principled BSDF
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(diffuse_color)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    # Principled BSDF uses specular as float (0-1), not specularColor
    specular_intensity = max(specular_color[0], specular_color[1], specular_color[2]) if isinstance(specular_color, Gf.Vec3f) else 0.5
    shader.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(specular_intensity)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    # Add IOR, clearcoat, and clearcoatRoughness (default values from reference USD)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
    shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.03)

    # Connect shader to material
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    return material


def create_mesh_prim(
    stage: Usd.Stage,
    parent_path: str,
    mesh_name: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    material: Optional[UsdShade.Material] = None,
    uvs: Optional[np.ndarray] = None,
    subset_materials: Optional[Dict[str, Tuple[UsdShade.Material, List[int]]]] = None,
) -> UsdGeom.Mesh:
    """
    Create a USD Mesh prim with vertices and faces.

    Args:
        stage: USD stage
        parent_path: Path to parent prim
        mesh_name: Name of the mesh prim
        vertices: Vertex positions
        faces: Face indices
        material: Optional material to bind to the mesh

    Returns:
        UsdGeom.Mesh object
    """
    mesh_path = f"{parent_path}/{mesh_name}"
    mesh_prim = stage.DefinePrim(mesh_path, "Mesh")
    mesh = UsdGeom.Mesh(mesh_prim)

    # Set vertices (convert numpy types to Python float)
    points = [Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in vertices]
    mesh.GetPointsAttr().Set(points)

    # Set face vertex counts and indices
    face_vertex_counts = [len(face) for face in faces]
    face_vertex_indices = []
    for face in faces:
        face_vertex_indices.extend(face.tolist())

    mesh.GetFaceVertexCountsAttr().Set(face_vertex_counts)
    mesh.GetFaceVertexIndicesAttr().Set(face_vertex_indices)

    # Create primvars:st for texture mapping
    # Always create UV coordinates - use provided UVs if available, otherwise generate default
    primvars_api = UsdGeom.PrimvarsAPI(mesh_prim)

    if uvs is not None and len(uvs) == len(vertices):
        # Use provided UV coordinates
        st_values = [Gf.Vec2f(float(uv[0]), float(uv[1])) for uv in uvs]
    else:
        # Generate default UV coordinates (planar projection or simple mapping)
        # For now, use a simple mapping: project vertices to XY plane and normalize
        if uvs is None:
            print(f"Warning: No UV coordinates found for {mesh_path}, generating default UVs")
        else:
            print(f"Warning: UV count mismatch for {mesh_path}, generating default UVs")

        # Generate default UVs: project vertices to XY plane and map to [0,1]
        # This is a simple planar projection
        vertex_array = np.array(vertices)
        if len(vertex_array) > 0:
            # Get bounding box
            min_coords = vertex_array.min(axis=0)
            max_coords = vertex_array.max(axis=0)
            ranges = max_coords - min_coords

            # Avoid division by zero
            ranges = np.where(ranges < 1e-6, 1.0, ranges)

            # Project to XY plane and normalize to [0, 1]
            # Use X and Z coordinates for UV (assuming Y is up)
            u_coords = (vertex_array[:, 0] - min_coords[0]) / ranges[0]
            v_coords = (vertex_array[:, 2] - min_coords[2]) / ranges[2] if len(vertex_array[0]) > 2 else (vertex_array[:, 1] - min_coords[1]) / ranges[1]

            st_values = [Gf.Vec2f(float(u), float(v)) for u, v in zip(u_coords, v_coords)]
        else:
            # Fallback: use zero UVs
            st_values = [Gf.Vec2f(0.0, 0.0)] * len(vertices)

    # Create primvar for UV coordinates
    st_primvar = primvars_api.CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying
    )
    st_primvar.Set(st_values)

    # Bind material:
    # - If subset_materials is provided:
    #   * If only one material: bind directly to mesh (no GeomSubset)
    #   * If multiple materials: create GeomSubsets for each material
    # - Otherwise, bind the single material to the whole mesh
    if subset_materials:
        # Check if we have only one material
        valid_materials = {name: (mat, faces) for name, (mat, faces) in subset_materials.items()
                          if mat is not None and faces}

        if len(valid_materials) == 1:
            # Single material: bind directly to mesh (no GeomSubset)
            single_material = list(valid_materials.values())[0][0]
            UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(single_material)
        elif len(valid_materials) > 1:
            # Multiple materials: create GeomSubsets
            print(f"Creating {len(valid_materials)} GeomSubsets for {mesh_path}")
            for subset_name, (subset_material, face_indices) in valid_materials.items():
                if not face_indices or subset_material is None:
                    print(f"  Skipping subset '{subset_name}': face_indices={face_indices}, material={subset_material}")
                    continue

                # Sanitize subset name for USD path
                cleaned = (
                    (subset_name or "default").strip()
                    .replace(" ", "_")
                    .replace("(", "")
                    .replace(")", "")
                    .replace("/", "_")
                    .replace("-", "_")
                    .replace(".", "_")
                )
                safe_name = Tf.MakeValidIdentifier(cleaned or "default")
                subset_path = f"{mesh_path}/subset_{safe_name}"

                subset = UsdGeom.Subset.Define(stage, subset_path)
                subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
                subset.CreateIndicesAttr().Set(face_indices)

                # Bind material to this subset
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(subset_material)
                print(f"  Created GeomSubset '{subset_name}' with {len(face_indices)} faces, material: {subset_material.GetPath()}")

            # Also bind the first material to the mesh itself as a fallback
            # This ensures compatibility with viewers that don't fully support GeomSubset bindings
            first_material = list(valid_materials.values())[0][0]
            UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(
                first_material,
                bindingStrength=UsdShade.Tokens.weakerThanDescendants,
            )
    elif material:
        UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(material)

    # Add collider to mesh prim - collider should be on the mesh, not the xform
    add_collider_properties(stage, mesh_prim)

    return mesh


def create_rigid_body(stage: Usd.Stage, prim: Usd.Prim,
                     mass: float, density: float):
    """
    Add RigidBodyAPI to prim (typically Group prim).
    """
    rigid_body_api = UsdPhysics.RigidBodyAPI.Apply(prim)

    # Mass and density are set via MassAPI
    mass_api = UsdPhysics.MassAPI.Apply(prim)

    if mass > 0:
        mass_api.CreateMassAttr().Set(mass)

    if density > 0:
        mass_api.CreateDensityAttr().Set(density)

    return rigid_body_api


def add_collider_properties(stage: Usd.Stage, prim: Usd.Prim, approximation_type: str = "convexHull"):
    """
    Add collision properties for PhysX/Isaac Sim to a mesh prim.
    This applies UsdPhysics.CollisionAPI and MeshCollisionAPI with specified approximation type.

    Args:
        stage: USD stage
        prim: Mesh prim to add collider to
        approximation_type: Collider approximation type, either "convexHull" (default) or "convexDecomposition"
    """
    try:
        # Apply CollisionAPI to the mesh prim - this is required for Isaac Sim
        collision_api = UsdPhysics.CollisionAPI.Apply(prim)

        # Enable collision by default
        collision_api.CreateCollisionEnabledAttr().Set(True)

        # Apply MeshCollisionAPI to set approximation type
        mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(prim)

        # Set approximation type (default is convexHull)
        # This is the key setting that determines the collider approximation type
        mesh_collision_api.CreateApproximationAttr().Set(approximation_type)

        # If using convexDecomposition, set additional parameters
        if approximation_type == "convexDecomposition":
            # Set convex decomposition parameters (matching the Isaac Sim code provided)
            # These attributes will be used when Isaac Sim's utils.setCollider() is called
            prim.CreateAttribute("physxConvexDecompositionCollision:maxConvexHulls", Sdf.ValueTypeNames.Int).Set(64)
            prim.CreateAttribute("physxConvexDecompositionCollision:hullVertexLimit", Sdf.ValueTypeNames.Int).Set(64)
            prim.CreateAttribute("physxConvexDecompositionCollision:minThickness", Sdf.ValueTypeNames.Float).Set(0.001)
            prim.CreateAttribute("physxConvexDecompositionCollision:shrinkWrap", Sdf.ValueTypeNames.Bool).Set(True)
            prim.CreateAttribute("physxConvexDecompositionCollision:errorPercentage", Sdf.ValueTypeNames.Float).Set(0.1)

            # If PhysxSchema is available, also apply PhysxConvexDecompositionCollisionAPI
            if PhysxSchema is not None:
                try:
                    physx_cvx_api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
                    # Set error percentage through the API if available
                    if hasattr(physx_cvx_api, 'CreateErrorPercentageAttr'):
                        physx_cvx_api.CreateErrorPercentageAttr().Set(0.1)
                except Exception as physx_e:
                    # PhysxSchema might not be available or API might differ
                    print(f"Note: Could not apply PhysxConvexDecompositionCollisionAPI: {physx_e}")

        print(f"Successfully added CollisionAPI with {approximation_type} approximation to {prim.GetPath()}")
    except Exception as e:
        print(f"Warning: Failed to add CollisionAPI to {prim.GetPath()}: {e}")
        import traceback
        traceback.print_exc()


def create_joint(stage: Usd.Stage, parent_link_name: str, child_link_name: str,
                joint_type: str, parent_path: str, child_group_path: str,
                joint_xyz: List[float], joint_rpy: List[float],
                axis_world: List[float], stiffness: float, damping: float,
                joint_limits: Optional[Dict] = None,
                joint_world_xyz: Optional[List[float]] = None,
                joint_world_rpy: Optional[List[float]] = None,
                child_link_origin: Optional[List[float]] = None,
                parent_joint_type: str = "fixed") -> Usd.Prim:
    """
    Create a physics joint (fixed, revolute, or prismatic).
    Joint is placed under child Group (not under Xform).
    Joint naming follows USD/Isaac Sim standard: RevoluteJoint, PrismaticJoint, FixedJoint
    """

    # Joint naming: standard USD/Isaac Sim names
    # "continuous" is equivalent to "revolute" without limits
    if joint_type == "fixed":
        joint_name = "FixedJoint"
    elif joint_type == "revolute" or joint_type == "continuous":
        joint_name = "RevoluteJoint"
    elif joint_type == "prismatic":
        joint_name = "PrismaticJoint"
    else:
        raise ValueError(f"Unsupported joint type: {joint_type}")

    # Place joint under child Group (not under Xform)
    joint_path = f"{child_group_path}/{joint_name}"

    # Joint prim keeps identity xform. Hinge/slide direction:
    #   physics:axis  -> fixed DOF axis in joint frame (USD_JOINT_DOF_AXIS)
    #   localRot0/1   -> rotate joint frame so DOF axis matches JSON axis_world (body/stage frame)
    axis_vec = (
        np.asarray(axis_world, dtype=np.float64).reshape(3)
        if axis_world is not None
        else np.zeros(3)
    )
    has_dof_axis = joint_type in ("revolute", "continuous", "prismatic") and float(
        np.linalg.norm(axis_vec)
    ) > 1e-12
    if has_dof_axis:
        joint_local_rot, _ = quat_align_joint_dof_axis_to_direction(
            USD_JOINT_DOF_AXIS, axis_vec.tolist()
        )
        dof_axis_token = USD_JOINT_DOF_AXIS
    else:
        joint_local_rot = Gf.Quatf(1.0, 0.0, 0.0, 0.0)
        dof_axis_token = None

    if joint_type == "fixed":
        joint_prim = stage.DefinePrim(joint_path, "PhysicsFixedJoint")
        joint = UsdPhysics.FixedJoint.Get(stage, joint_prim.GetPath())
    elif joint_type == "revolute" or joint_type == "continuous":
        joint_prim = stage.DefinePrim(joint_path, "PhysicsRevoluteJoint")
        joint = UsdPhysics.RevoluteJoint.Get(stage, joint_prim.GetPath())

        if dof_axis_token is not None:
            joint.CreateAxisAttr().Set(dof_axis_token)

        # Set drive for revolute joint
        # Always create DriveAPI and set stiffness/damping values (even if 0)
        drive_api = UsdPhysics.DriveAPI.Apply(joint_prim, "angular")
        drive_api.CreateStiffnessAttr().Set(stiffness)
        drive_api.CreateDampingAttr().Set(damping)

        # Set joint limits
        # For "continuous" joints, explicitly don't set limits (unlimited rotation)
        # For "revolute" joints, set limits if provided
        if joint_type == "continuous":
            # Continuous joints have no limits - don't set limit attributes
            # This allows unlimited rotation
            pass
        elif joint_type == "revolute" and joint_limits and "lower" in joint_limits and "upper" in joint_limits:
            lower_limit = joint_limits["lower"]
            upper_limit = joint_limits["upper"]

            # The processed-asset annotations store revolute limits in degrees,
            # which is also the unit expected by USD/Isaac Sim.
            joint.CreateLowerLimitAttr().Set(float(lower_limit))
            joint.CreateUpperLimitAttr().Set(float(upper_limit))

    elif joint_type == "prismatic":
        joint_prim = stage.DefinePrim(joint_path, "PhysicsPrismaticJoint")
        joint = UsdPhysics.PrismaticJoint.Get(stage, joint_prim.GetPath())

        if dof_axis_token is not None:
            joint.CreateAxisAttr().Set(dof_axis_token)

        # Set drive for prismatic joint
        # Always create DriveAPI and set stiffness/damping values (even if 0)
        drive_api = UsdPhysics.DriveAPI.Apply(joint_prim, "linear")
        drive_api.CreateStiffnessAttr().Set(stiffness)
        drive_api.CreateDampingAttr().Set(damping)

        # Set joint limits
        if joint_limits and "lower" in joint_limits and "upper" in joint_limits:
            lower_limit = float(joint_limits["lower"])
            upper_limit = float(joint_limits["upper"])

            joint.CreateLowerLimitAttr().Set(lower_limit)
            joint.CreateUpperLimitAttr().Set(upper_limit)

    # Set joint position and orientation to align with parent link
    # 有世界坐标时（mesh 世界烘焙）：用 parent_joint_position_world_xyz/rpy，使关节与 mesh 对齐
    # 否则用 parent_joint_xyz/rpy（父 link 局部）
    use_world = joint_world_xyz is not None and len(joint_world_xyz) == 3
    if use_world:
        local_pos0 = Gf.Vec3f(joint_world_xyz[0], joint_world_xyz[1], joint_world_xyz[2])
    else:
        local_pos0 = Gf.Vec3f(joint_xyz[0], joint_xyz[1], joint_xyz[2])
    local_rot0 = joint_local_rot
    joint.CreateLocalPos0Attr().Set(local_pos0)
    joint.CreateLocalRot0Attr().Set(local_rot0)

    # LocalPos1: 世界烘焙时与 LocalPos0 一致（铰点在世界坐标）；否则按 link_origin 或与 LocalPos0 一致
    if use_world:
        joint.CreateLocalPos1Attr().Set(local_pos0)
    elif parent_joint_type != "fixed" and child_link_origin is not None and len(child_link_origin) == 3:
        local_pos = Gf.Vec3f(
            -float(child_link_origin[0]),
            -float(child_link_origin[1]),
            -float(child_link_origin[2]),
        )
        local_pos0 = local_pos
        joint.CreateLocalPos0Attr().Set(local_pos0)
        joint.CreateLocalPos1Attr().Set(local_pos)
    else:
        joint.CreateLocalPos1Attr().Set(local_pos0)

    joint.CreateLocalRot1Attr().Set(joint_local_rot)

    # Only fixed joints: optional Isaac auto-align. Revolute/prismatic keep explicit LocalRot.
    if joint_type == "fixed":
        joint_prim.CreateAttribute("physics:breakLock", Sdf.ValueTypeNames.Token).Set("none")

    # Connect to parent and child bodies
    # body0 is the parent (Group), body1 is the child (Group)
    # IMPORTANT: Connect bodies AFTER setting LocalPos0, LocalRot0, and breakLock
    # This ensures proper alignment when Isaac Sim loads the USD file
    parent_prim = stage.GetPrimAtPath(parent_path)

    if parent_prim:
        joint.CreateBody0Rel().SetTargets([parent_path])
    else:
        print(f"Warning: Parent prim not found: {parent_path}")

    child_group_prim = stage.GetPrimAtPath(child_group_path)
    if child_group_prim:
        joint.CreateBody1Rel().SetTargets([child_group_path])
    else:
        print(f"Warning: Child group prim not found: {child_group_path}")

    return joint_prim


def organize_parts_by_group(parts: List[Dict]) -> Dict[str, List[Dict]]:
    """
    Organize parts into groups based on joint type.
    Returns: {group_name: [parts]}
    """
    groups = {}
    fixed_parts = []
    movable_parts = []

    for part in parts:
        # A null joint type/link denotes the generated asset's root/base link.
        joint_type = part.get("parent_joint_type") or "fixed"
        if joint_type == "fixed":
            fixed_parts.append(part)
        else:
            movable_parts.append(part)

    # group 0: All fixed parts
    if fixed_parts:
        # Put the root/base part first so the group's single FixedJoint is
        # authored at the root anchor rather than at an attached fixed detail.
        fixed_parts.sort(key=lambda part: part.get("parent_link") is not None)
        groups["group_0"] = fixed_parts

    # Each movable part gets its own group
    for idx, part in enumerate(movable_parts):
        groups[f"group_{idx + 1}"] = [part]

    return groups


def find_annotation_path(input_dir: Path) -> Path:
    """Find a supported annotation file, preserving legacy-file priority."""
    candidates = (input_dir / "gpt_anno.json", input_dir / "annotation.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = ", ".join(path.name for path in candidates)
    raise FileNotFoundError(f"No supported annotation file in {input_dir}; expected {expected}")


def convert_to_usd(
    input_dir: str,
    output_path: str,
    mesh_mapping: Optional[Dict[str, str]] = None,
    original_base_path: Optional[str] = None,
    obj_key: Optional[str] = None,
    use_whole_mesh: bool = False,
    joint_limits_are_radians: Optional[bool] = None,
):
    """
    Convert PartNet Mobility object to USD format.

    Args:
        input_dir: Directory containing gpt_anno.json or annotation.json
        output_path: Path to output USD file
        mesh_mapping: Optional mapping from processed mesh paths to original mesh paths
                     e.g., {"0/link_0/0.obj": "100174/textured_objs/original-96.obj"}
        original_base_path: Optional base path for original meshes
                           e.g., "/path/to/partnet_mobility_by_category/box/100174"
        obj_key: Optional object key (e.g., "0") used as prefix in mesh_mapping keys
        use_whole_mesh: Use only link/whole/whole/whole.obj for each link
        joint_limits_are_radians: Explicit unit override for revolute limits.
            None preserves automatic schema/file-name detection.
    """
    input_dir = Path(input_dir)

    # Load annotation file
    anno_path = find_annotation_path(input_dir)
    print(f"Using annotation file: {anno_path}")

    with open(anno_path, 'r') as f:
        anno = json.load(f)

    # Both annotation.json and the generated physics schema store revolute
    # limits in radians. Legacy gpt_anno.json files without this schema keep
    # their historical degree convention.
    annotation_joint_limits_are_radians = (
        bool(joint_limits_are_radians)
        if joint_limits_are_radians is not None
        else (
            anno_path.name == "annotation.json"
            or anno.get("schema") == "processed_generated_annotation_with_physics_v1"
            or str(anno.get("joint_limit_unit", "")).lower()
            in ("radian", "radians", "rad")
        )
    )

    object_name = anno.get("object_name", "object")
    parts = anno.get("parts", [])

    if not parts:
        raise ValueError("No parts found in annotation file")

    # Create USD stage
    stage = Usd.Stage.CreateNew(output_path)

    # Set up default prim - fixed name "root"
    root_path = "/root"
    root_prim = stage.DefinePrim(root_path, "Xform")
    stage.SetDefaultPrim(root_prim)

    # Set root as articulation root for Isaac Sim
    # This is required for articulated objects with joints
    try:
        articulation_root_api = UsdPhysics.ArticulationRootAPI.Apply(root_prim)
        print(f"Successfully set {root_path} as articulation root")
    except Exception as e:
        print(f"Warning: Failed to set articulation root: {e}")
        import traceback
        traceback.print_exc()

    # Create _materials scope under root for all materials
    materials_scope_path = f"{root_path}/_materials"
    materials_scope_prim = stage.DefinePrim(materials_scope_path, "Scope")

    # Organize parts into groups
    groups = organize_parts_by_group(parts)

    # Create a mapping from link name to part info
    link_to_part = {part["name"]: part for part in parts}

    # Global material registry: maps (link_name, obj_name, mtl_name) -> UsdShade.Material
    # This ensures we don't create duplicate materials
    material_registry = {}

    # Determine destination directory for copied textures (textures folder next to USD file)
    usd_dir = os.path.dirname(os.path.abspath(str(output_path)))
    texture_dest_dir = os.path.join(usd_dir, "textures")
    os.makedirs(texture_dest_dir, exist_ok=True)

    # Phase 1: Create all groups and meshes first (before creating joints)
    # This ensures all parent groups exist when we create joints in Phase 2
    group_paths = {}  # Store group paths for later use in joint creation

    for group_name, group_parts in groups.items():
        group_path = f"{root_path}/{group_name}"
        group_prim = stage.DefinePrim(group_path, "Xform")
        group_paths[group_name] = group_path
        group_label_counts: Dict[str, int] = {}
        for group_part in group_parts:
            normalized_label = Tf.MakeValidIdentifier(str(group_part["label"]))
            group_label_counts[normalized_label] = group_label_counts.get(normalized_label, 0) + 1

        # Calculate total mass and average density for the group
        # If group has multiple parts, sum the masses and use first part's density
        total_mass = 0.0
        group_density = 0.0
        for part in group_parts:
            mass = parse_mass(part.get("mass", "0 kg"))
            density = parse_density(part.get("density", "0 kg/m^3"))
            total_mass += mass
            if group_density == 0.0:  # Use first part's density
                group_density = density

        # Add RigidBody properties to Group (not Xform)
        create_rigid_body(stage, group_prim, total_mass, group_density)

        for part in group_parts:
            link_name = part["name"]
            link_identifier = Tf.MakeValidIdentifier(str(link_name))
            label_raw = part["label"]
            label = Tf.MakeValidIdentifier(str(label_raw))
            if label != label_raw:
                print(f"Normalized USD prim label: {label_raw!r} -> {label!r}")

            # Create Xform for this semantic part (named as link_label)
            # With one whole mesh named "whole" per part, repeated semantic
            # labels in the same rigid group would otherwise author the same
            # mesh path and silently overwrite a part. Add the link name only
            # when disambiguation is needed.
            xform_name = (
                f"{label}_{link_identifier}"
                if group_label_counts.get(label, 0) > 1
                else label
            )
            xform_path = f"{group_path}/{xform_name}"
            xform_prim = stage.DefinePrim(xform_path, "Xform")

            # annotation.json stores explicit paths in part.mesh_files, while
            # legacy gpt_anno.json data stores meshes below per-link folders.
            obj_files_to_process = []
            explicit_mesh_files = part.get("mesh_files")
            if explicit_mesh_files is not None:
                if not isinstance(explicit_mesh_files, list):
                    raise TypeError(f"mesh_files must be a list for part '{link_name}'")
                for mesh_rel_path in explicit_mesh_files:
                    obj_path = input_dir / str(mesh_rel_path)
                    if not obj_path.is_file():
                        raise FileNotFoundError(
                            f"Mesh listed by part '{link_name}' was not found: {obj_path}"
                        )
                    obj_files_to_process.append((obj_path, obj_path.parent))
            else:
                # Textured generated assets keep one world-baked OBJ per part
                # in a shared directory instead of legacy per-link folders.
                textured_obj_path = input_dir / "textured_link_meshes" / f"{link_name}.obj"
                if textured_obj_path.is_file():
                    obj_files_to_process.append(
                        (textured_obj_path, textured_obj_path.parent)
                    )

                link_dir = input_dir / link_name
                if obj_files_to_process:
                    pass
                elif not link_dir.exists():
                    print(f"Warning: Link directory not found: {link_dir}")
                    continue
                # Collect OBJ files to process. The generated "whole" mesh has
                # a fixed nested layout: link/whole/whole/whole.obj.
                elif use_whole_mesh:
                    whole_obj_path = link_dir / "whole" / "whole" / "whole.obj"
                    if whole_obj_path.is_file():
                        obj_files_to_process.append((whole_obj_path, whole_obj_path.parent))
                    else:
                        print(f"Warning: Whole OBJ file not found: {whole_obj_path}")
                elif not obj_files_to_process:
                    # First, find OBJ files directly in link directory.
                    direct_obj_files = list(link_dir.glob("*.obj"))
                    for obj_path in direct_obj_files:
                        obj_files_to_process.append((obj_path, link_dir))

                    # Then find OBJ files in subdirectories, excluding "whole".
                    mesh_folders = []
                    for item in link_dir.iterdir():
                        if item.is_dir() and item.name != "whole":
                            mesh_folders.append(item)

                    for mesh_folder in mesh_folders:
                        obj_files = list(mesh_folder.glob("*.obj"))
                        for obj_path in obj_files:
                            obj_files_to_process.append((obj_path, mesh_folder))

            if not obj_files_to_process:
                print(f"Warning: No OBJ files found for part '{link_name}'")
                continue

            # Process each OBJ file
            for obj_path, parent_dir in obj_files_to_process:
                obj_name_raw = obj_path.stem  # Get filename without extension
                # USD path names cannot start with a number, so prefix with "mesh_" if needed
                if obj_name_raw and obj_name_raw[0].isdigit():
                    obj_name = f"mesh_{obj_name_raw}"
                else:
                    obj_name = obj_name_raw if obj_name_raw else "mesh"

                final_obj_path, final_mtl_path = resolve_mesh_and_mtl_paths(
                    obj_path=obj_path,
                    input_dir=input_dir,
                    mesh_mapping=mesh_mapping,
                    original_base_path=original_base_path,
                    obj_key=obj_key,
                )

                # Load OBJ and create mesh
                try:
                    # Load mesh with optional UVs and per-material face indices
                    vertices, faces, uvs, material_faces = load_obj_mesh(str(final_obj_path))

                    # Get materials from MTL file for this mesh
                    # MTL file should be in the same directory as OBJ file
                    mtl_path = final_mtl_path

                    # Determine material to use
                    mesh_material = None
                    subset_materials = None

                    if mtl_path.exists():
                        # Create materials from MTL file
                        # Check if materials already exist in registry
                        link_materials = {}
                        for mat_name in material_faces.keys():
                            registry_key = (link_name, obj_name, mat_name)
                            if registry_key in material_registry:
                                link_materials[mat_name] = material_registry[registry_key]
                            else:
                                # Create new materials
                                new_materials = create_materials_from_mtl(
                                    stage,
                                    str(mtl_path),
                                    link_identifier,
                                    obj_name,
                                    materials_scope_path,
                                    texture_dest_dir=texture_dest_dir,
                                )
                                # Register all new materials
                                print(f"Created {len(new_materials)} materials for {link_name}/{obj_name}: {list(new_materials.keys())}")
                                for mtl_mat_name, usd_mat in new_materials.items():
                                    registry_key = (link_name, obj_name, mtl_mat_name)
                                    material_registry[registry_key] = usd_mat
                                    link_materials[mtl_mat_name] = usd_mat

                        # Build subset -> (material, face_indices) mapping
                        valid_materials = {}
                        for mat_name, face_indices in material_faces.items():
                            usd_mat = link_materials.get(mat_name)
                            if usd_mat:
                                valid_materials[mat_name] = (usd_mat, face_indices)
                            else:
                                print(f"Warning: Material '{mat_name}' not found in link_materials for {link_name}/{obj_name}")
                                print(f"  Available materials: {list(link_materials.keys())}")
                                print(f"  Material faces keys: {list(material_faces.keys())}")

                        if len(valid_materials) == 1:
                            # Single material: bind directly to mesh
                            mesh_material = list(valid_materials.values())[0][0]
                        elif len(valid_materials) > 1:
                            # Multiple materials: use GeomSubsets
                            subset_materials = valid_materials
                    else:
                        # No MTL file: use default material
                        default_mat_name = f"{link_identifier}_{obj_name}_default"
                        registry_key = (link_name, obj_name, "default")
                        if registry_key in material_registry:
                            mesh_material = material_registry[registry_key]
                        else:
                            # Create default material
                            default_mat_path = f"{materials_scope_path}/{default_mat_name}"
                            default_mat_prim = stage.DefinePrim(default_mat_path, "Material")
                            default_material = UsdShade.Material(default_mat_prim)

                            # Create default shader
                            shader_path = f"{default_mat_path}/PreviewSurface"
                            shader_prim = stage.DefinePrim(shader_path, "Shader")
                            shader = UsdShade.Shader(shader_prim)
                            shader.CreateIdAttr("UsdPreviewSurface")

                            # Set default properties
                            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.7, 0.7, 0.7))
                            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
                            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
                            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)

                            default_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                            mesh_material = default_material
                            material_registry[registry_key] = default_material

                    # Create mesh with material binding, UVs, and optional GeomSubsets
                    # Use obj_name as the mesh prim name
                    create_mesh_prim(
                        stage,
                        xform_path,
                        obj_name,
                        vertices,
                        faces,
                        material=mesh_material,
                        uvs=uvs,
                        subset_materials=subset_materials,
                    )
                except Exception as e:
                    print(f"Error creating mesh for {xform_path}/{obj_name}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

    # Phase 2: Create all joints after all groups are created
    # This ensures parent groups exist when creating joints
    for group_name, group_parts in groups.items():
        group_path = group_paths[group_name]
        fixed_group_joint_created = False

        for part in group_parts:
            link_name = part["name"]

            # Create joint for ALL parts (including fixed)
            joint_type = part.get("parent_joint_type") or "fixed"
            parent_link = part.get("parent_link") or "base"
            # Fixed parts are merged into one rigid group, so that group needs
            # exactly one root FixedJoint rather than one repeatedly overwritten
            # joint (or a self-joint) per fixed detail.
            if joint_type == "fixed":
                if fixed_group_joint_created:
                    continue
                fixed_group_joint_created = True
                parent_link = "base"

            # Get joint parameters (relative to parent link)
            joint_xyz = part.get("parent_joint_xyz", [0, 0, 0])
            joint_rpy = part.get("parent_joint_rpy", [0, 0, 0])
            # Prefer new field name 'Stiffness_K' (capital S), fall back to legacy 'stiffness_K'
            stiffness = part.get("Stiffness_K", part.get("stiffness_K", 0.0))
            damping = part.get("Damping_D", 0.0)
            # axis_world: hinge direction in stage/body frame; encoded via physics:axis=Z + localRot.
            # Require axis_world (do not snap to dominant X/Y/Z without localRot).
            if "axis_world" not in part or part.get("axis_world") is None:
                raise KeyError(f"Missing required axis_world for part '{link_name}'")
            axis_world = part["axis_world"]
            joint_limits = dict(part.get("parent_joint_limit", {}))
            if (
                annotation_joint_limits_are_radians
                and joint_type == "revolute"
                and "lower" in joint_limits
                and "upper" in joint_limits
            ):
                joint_limits["lower"] = radians_to_degrees(float(joint_limits["lower"]))
                joint_limits["upper"] = radians_to_degrees(float(joint_limits["upper"]))
            child_link_origin = part.get("link_origin_xyz", None)

            # Find parent Group path for joint connection
            # In our pipelines, the logical root link may be named "l_world"/"world" and may not
            # appear as a part entry in gpt_anno.json (no folder under the object dir).
            # In that case, treat it as the root and connect directly to /root.
            if (
                parent_link in ("base", "root", "world", "l_world", "__preprocess_root__")
                or (parent_link == "base_link" and parent_link not in link_to_part)
            ):
                parent_group_path = root_path
                parent_link_name = parent_link
                parent_joint_type = "fixed"
            else:
                # Find parent part
                parent_part = link_to_part.get(parent_link)
                if not parent_part:
                    # If the parent looks like a world/root link name but wasn't included as a part,
                    # treat it as root instead of skipping joint creation.
                    if isinstance(parent_link, str) and parent_link.endswith("world"):
                        parent_group_path = root_path
                        parent_link_name = parent_link
                        parent_joint_type = "fixed"
                    else:
                        raise KeyError(f"Parent link '{parent_link}' not found for '{link_name}'")

                # Find which group contains the parent
                parent_group = None
                for g_name, g_parts in groups.items():
                    if any(p["name"] == parent_link for p in g_parts):
                        parent_group = g_name
                        break

                if not parent_group:
                    raise KeyError(f"Parent link '{parent_link}' not found in any group (child='{link_name}')")

                # Use parent group path for joint connection (RigidBody is on Group)
                # Now parent_group_path is guaranteed to exist since all groups were created in Phase 1
                parent_group_path = group_paths[parent_group]
                parent_link_name = parent_link
                parent_joint_type = parent_part.get("parent_joint_type") or "fixed"

            # Get joint world position/orientation (for world-baked mesh)
            joint_world_xyz = part.get("parent_joint_position_world_xyz", None)
            joint_world_rpy = part.get("parent_joint_position_world_rpy", None)

            # Create joint (including fixed joints)
            # Joint should be placed under child Group (not under Xform)
            # Structure: root -> Group -> link_label (Xform with mesh) and joint
            # parent_group_path is the parent Group path (where RigidBody is)
            # group_path is the child Group path (where joint should be placed)
            # Since mesh is already in correct position in Blender, LocalPos1 should be [0,0,0]
            # because the mesh origin IS the child link's coordinate frame origin
            create_joint(
                stage, parent_link_name, link_name, joint_type,
                parent_group_path, group_path,
                joint_xyz, joint_rpy, axis_world,
                stiffness, damping, joint_limits,
                joint_world_xyz, joint_world_rpy, child_link_origin, parent_joint_type
            )

    # Save stage
    stage.Save()
    print(f"Successfully created USD file: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert PartNet Mobility objects to USD format")
    parser.add_argument("input_dir", type=str,
                       help="Input category directory (e.g., /path/to/box) or single object directory")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory for USD files (e.g., /path/to/PartNet-Mobility_Format/box)")
    parser.add_argument("--original_base", type=str,
                       default=None,
                       help="Optional base path for original meshes referenced by origin_info.json")
    parser.add_argument("--use_whole_mesh", action="store_true",
                       help="Use only link/whole/whole/whole.obj for every link")

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    # Check if input_dir is a category directory or single object directory
    origin_info_path = input_dir / "origin_info.json"

    if origin_info_path.exists():
        # Category directory: batch process all objects
        print(f"Processing category directory: {input_dir}")

        # Load origin_info.json
        with open(origin_info_path, 'r') as f:
            origin_info = json.load(f)

        # Use original base path (default or specified)
        original_base = Path(args.original_base).resolve() if args.original_base else None

        category_name = input_dir.name

        # Process each object
        for obj_key, obj_info in origin_info.items():
            obj_dir = input_dir / obj_key
            if not obj_dir.exists() or not obj_dir.is_dir():
                print(f"Warning: Object directory not found: {obj_dir}, skipping")
                continue

            original_obj_id = obj_info.get("original_obj_id")
            if not original_obj_id:
                print(f"Warning: No original_obj_id found for {obj_key}, skipping")
                continue

            mesh_mapping = obj_info.get("meshes", {})

            # Create output directory structure: {output_dir}/{original_obj_id}/usd/
            obj_output_dir = output_dir / original_obj_id / "usd"
            obj_output_dir.mkdir(parents=True, exist_ok=True)

            # USD file path
            usd_path = obj_output_dir / f"{original_obj_id}.usd"

            # Original base path for this category
            # Note: original_mesh_rel in mesh_mapping already includes original_obj_id
            # e.g., "100174/textured_objs/original-96.obj"
            # So we only need category base, not object base
            category_original_base = (
                original_base / category_name if original_base is not None else None
            )

            print(f"\n{'='*80}")
            print(f"Processing object: {obj_key} -> {original_obj_id}")
            print(f"  Input: {obj_dir}")
            print(f"  Output: {usd_path}")
            print(f"  Original base: {category_original_base}")
            print(f"{'='*80}")

            try:
                convert_to_usd(
                    str(obj_dir),
                    str(usd_path),
                    mesh_mapping=mesh_mapping,
                    original_base_path=(
                        str(category_original_base)
                        if category_original_base is not None
                        else None
                    ),
                    obj_key=obj_key,
                    use_whole_mesh=args.use_whole_mesh
                )
                print(f"✓ Successfully converted {obj_key} to {usd_path}")
            except Exception as e:
                print(f"✗ Error converting {obj_key}: {e}")
                import traceback
                traceback.print_exc()
                continue

        print(f"\n{'='*80}")
        print(f"Batch processing completed!")
        print(f"{'='*80}")

    else:
        # Single object directory: process as before
        print(f"Processing single object directory: {input_dir}")

        # Validate either the legacy or generated-data annotation layout.
        find_annotation_path(input_dir)

        # Determine output path
        if not output_dir.exists():
            output_dir.mkdir(parents=True, exist_ok=True)

        # Generate output filename from input directory
        object_name = input_dir.name
        category = input_dir.parent.name
        output_filename = f"{category}_{object_name}.usd"
        output_path = output_dir / output_filename

        convert_to_usd(
            str(input_dir),
            str(output_path),
            use_whole_mesh=args.use_whole_mesh,
        )


if __name__ == "__main__":
    main()
