# Mobility-PhyX 数据处理管线

[English](README.md) | 简体中文

这套目录整理了当前使用的可动资产处理代码，覆盖：

```text
URDF / USD / OBJ + MTL + textures
        │
        ├─ URDF发现与网格预处理
        ├─ 结构标注构建
        ├─ Kimi多模态物理标注
        ├─ damping / stiffness计算
        ├─ annotation + mesh → USD
        ├─ USD → URDF
        └─ 批处理结果验证与统计
```

本目录可以直接作为仓库中的独立模块使用；标注代码不包含 API Key，凭据通过环境变量注入。

## 1. 目录结构

```text
data_pipeline/
├── README.md
├── requirements.txt
├── .env.example
├── configs/
│   ├── private_gpt_anno_category_overrides.json
│   └── private_gpt_anno_exclude.json
└── scripts/
    ├── preprocessing/    # URDF 发现与网格处理
    ├── annotation/       # 结构标注、物理标注及统计
    ├── physics/          # 关节驱动参数与柜体标注
    ├── conversion/       # USD 和 URDF 导出
    └── validation/       # 数据集验证
```

## 2. 安装环境

建议单独创建 Python 3.11 环境。`usd-core` 和 `bpy` 并不为所有 Python 版本提供 wheel，因此不建议直接使用过新的系统 Python。

```bash
cd data_pipeline
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

主要依赖：

- `usd-core`：提供 `pxr.Usd`、`UsdGeom`、`UsdPhysics`、`UsdShade` 等接口。
- `trimesh`：读取和合并 OBJ 网格。
- `bpy`：URDF预处理时导入、变换和重新导出 OBJ；`bmesh` 随 `bpy` 一起提供。
- `numpy`、`scipy`：几何、旋转和坐标变换。
- `openai`：调用承载Kimi模型的OpenAI-compatible接口。
- `Pillow`：多视角图片编码和透明背景处理。
- `tqdm`：批处理进度条。

`preprocess_IM.py` 中保留了一个非主流程的watertight辅助函数；只有直接调用该函数时才需要额外安装 `point-cloud-utils`，因此它没有列入核心 `requirements.txt`。

如果已有 Isaac Sim、Omniverse、`asset_util` 或其他带完整 `pxr`/PhysX Schema 的环境，可以直接在那个环境里运行转换脚本，不必重复安装 `usd-core`。`convert_to_usd_final_version.py` 会在存在 `PhysxSchema` 时额外使用它；基础USD转换不强制依赖该扩展。

安装后可以先检查关键模块：

```bash
python -c "import numpy, scipy, PIL, tqdm, openai, trimesh, bpy; from pxr import Usd, UsdPhysics, UsdShade; print('environment ok')"
```

## 3. API凭据

两个标注脚本默认使用 `kimi-k2.5`。凭据从环境变量读取，OpenAI-compatible服务地址可通过环境变量或命令行参数设置。

```bash
export VLM_API_KEY='your-api-key'
export VLM_BASE_URL='https://your-openai-compatible-endpoint.example/v1'
```

也可以通过 `--api_key_env` 指定另一个环境变量名。不要把真实密钥写进 `.env.example`、Python代码、日志或提交记录。

## 4. 数据目录约定

### 4.1 URDF输入包

`preprocess_private_urdf.py` 会递归寻找包含 `scene.urdf` 或 `mobility.urdf` 的目录。默认还要求同目录存在 `parts/`：

```text
source_urdf/
└── category/object_id/
    ├── scene.urdf
    └── parts/
        ├── body.obj
        ├── body.mtl
        └── textures/...
```

### 4.2 预处理输出

```text
processed_assets/
├── origin_info.json
└── category/object_id/
    ├── obj_info.json
    ├── group_0/
    │   ├── 0.obj
    │   └── 0.mtl
    ├── group_1/...
    ├── textures/...
    └── multiview/
        ├── 00000_RGB.png
        └── ...
```

`obj_info.json` 保存处理后的 link、父子关系、关节类型、局部/世界关节位姿、轴和limit。`origin_info.json` 保存处理后网格到原始网格的映射。

多视角渲染不由本目录中的脚本生成；私有数据物理标注前，需要将渲染结果放入每个对象的 `multiview/`。

### 4.3 转换器标注

`convert_to_usd_final_version.py` 优先读取对象目录中的 `gpt_anno.json`，不存在时读取 `annotation.json`。典型part至少包含：

```json
{
  "name": "group_1",
  "label": "door",
  "parent_link": "group_0",
  "parent_joint_type": "revolute",
  "parent_joint_limit": {"lower": 0.0, "upper": 1.57},
  "parent_joint_position_world_xyz": [0.0, 0.0, 0.0],
  "parent_joint_position_world_rpy": [0.0, 0.0, 0.0],
  "axis_world": [0.0, 0.0, 1.0],
  "mass": "1.0 kg",
  "density": "700 kg/m^3",
  "Damping_D": 1.0,
  "Stiffness_K": 0.0,
  "mesh_files": ["group_1/0.obj"]
}
```

转换器将 `annotation.json`、生成数据的 `processed_generated_annotation_with_physics_v1` 和显式标记 `"joint_limit_unit": "rad"` 的旋转关节限位从弧度转换为度。其余 `gpt_anno.json` 默认按度读取。如果限位来自原始 URDF，请在导出前核实单位，并在 JSON 顶层标明弧度。

## 5. 推荐工作流

### 5.1 URDF → 预处理资产

先只发现数据，不处理网格：

```bash
python scripts/preprocessing/preprocess_private_urdf.py \
  --base-dir /path/to/source_urdf \
  --out-dir /path/to/processed_assets \
  --dry-run
```

正式处理：

```bash
python scripts/preprocessing/preprocess_private_urdf.py \
  --base-dir /path/to/source_urdf \
  --out-dir /path/to/processed_assets \
  --skip-existing \
  --axis x \
  --degree 0
```

常用参数：

- `--objects id1 category/id2`：只处理指定对象。
- `--limit N`：只处理前N个，用于小规模测试。
- `--no-require-parts`：允许没有 `parts/` 的URDF包。
- `--axis/--degree`：额外施加全局旋转。
- `--skip-existing`：已有 `obj_info.json` 时跳过。

相关脚本职责：

- `urdf_package_discovery.py`：递归发现和过滤URDF包。
- `preprocess_private_urdf.py`：推荐的批量入口。
- `preprocess_demo.py`：单层Autolab布局入口和核心处理实现。
- `preprocess_IM.py`：网格、法线、变换计算的底层函数库，不建议单独调用。

### 5.2 已有生成数据 → 完整 `gpt_anno.json`

适用于原始对象目录已经有 `annotation.json`，预处理目录已经有 `obj_info.json` 和处理后OBJ的情况：

```bash
python scripts/annotation/build_generated_gpt_anno.py \
  --source-dir /path/to/generated_source \
  --processed-dir /path/to/processed_generated
```

它会：

1. 从原始annotation保留语义和物理属性。
2. 从 `obj_info.json` 读取处理后的关节坐标和轴。
3. 从处理后的OBJ重新计算绝对尺寸、bbox和归一化尺寸。
4. 将原始link稳定映射为 `group_0`、`group_1`……。
5. 在处理后对象目录写入 `gpt_anno.json`。

检查现有结果是否与当前输入一致：

```bash
python scripts/annotation/build_generated_gpt_anno.py \
  --source-dir /path/to/generated_source \
  --processed-dir /path/to/processed_generated \
  --check
```

### 5.3 私有数据 → 结构标注 → Kimi物理标注

`build_private_gpt_anno.py` 从处理后的OBJ/`obj_info.json`提取结构，并从对应USD读取对象类别和part语义。要求：

- 处理后对象目录存在 `obj_info.json`。
- 处理后对象目录存在至少一张 `multiview/*_RGB.png`。
- `--usd-dir` 中存在相同相对路径的USD对象目录。

先检查匹配关系：

```bash
python scripts/annotation/build_private_gpt_anno.py \
  --processed-dir /path/to/processed_private \
  --usd-dir /path/to/source_usd \
  --dry-run
```

生成结构标注：

```bash
python scripts/annotation/build_private_gpt_anno.py \
  --processed-dir /path/to/processed_private \
  --usd-dir /path/to/source_usd \
  --skip-existing
```

可在 `configs/private_gpt_anno_category_overrides.json` 中按相对路径覆盖类别：

```json
{
  "category/object_id": "microwave"
}
```

`configs/private_gpt_anno_exclude.json` 中的对象会在正式运行时被排除；如果已有 `gpt_anno.json`，会删除该文件。默认配置为空。

然后使用Kimi生成物理标注：

```bash
python scripts/annotation/annotate_private_data.py \
  --path /path/to/processed_private \
  --image_nums 4 \
  --model_name kimi-k2.5 \
  --image_encode_size 512 \
  --max_workers 4 \
  --log_path /path/to/logs/private_annotation.log
```

输入是对象目录中的 `gpt_anno.json` 和 `multiview/00000_RGB.png` 等图片，输出是同目录下的 `gpt_phys.json`。默认已有结果会跳过；使用 `--override` 才覆盖。

注意，USD 转换器不会自动合并 `gpt_phys.json`。导出前需根据部件名称核对并合并物理属性与结构标注，确认限位单位与驱动字段。

### 5.4 PartNet-Mobility_SimReady纯VLM标注

输入结构：

```text
dataset_root/category/uid/
├── uid_annotation.json
├── front.png
├── right.png
├── back.png
└── left.png
```

先查看将处理哪些对象：

```bash
python scripts/annotation/annotate_partnet_simready.py \
  --dataset-root /path/to/PartNet-Mobility_SimReady \
  --output-root /path/to/pm_vlm_pure \
  --categories bottle \
  --dry-run
```

执行标注：

```bash
python scripts/annotation/annotate_partnet_simready.py \
  --dataset-root /path/to/PartNet-Mobility_SimReady \
  --output-root /path/to/pm_vlm_pure \
  --model-name kimi-k2.5 \
  --max-workers 4 \
  --max-attempts 3
```

输出结构：

```text
pm_vlm_pure/category/uid/vlm_anno.json
```

脚本只把人工annotation中的结构、关节和归一化bbox作为模型输入，不把人工物理答案放进prompt。每个返回结果都会经过严格字段验证。

生成对比统计：

```bash
python scripts/annotation/summarize_partnet_vlm.py \
  --dataset-root /path/to/PartNet-Mobility_SimReady \
  --output-root /path/to/pm_vlm_pure \
  --report /path/to/pm_vlm_pure/summary.json
```

### 5.5 计算 damping 和 stiffness

底层公式在 `physx_utils.py`；批量回填入口是 `populate_joint_drives.py`。

先检查哪些值需要更新：

```bash
python scripts/physics/populate_joint_drives.py /path/to/generated_data --check
```

正式原位更新 `annotation.json`：

```bash
python scripts/physics/populate_joint_drives.py /path/to/generated_data
```

当前规则：

- 平移关节的位移 `x = abs(upper - lower)`。
- 旋转门的力臂取part尺寸中垂直于旋转轴的两个完整尺寸里的较大值。
- 普通平移/旋转关节使用JSON已有的实际 `Force` 和 `time` 计算阻尼，刚度为0。
- 只有按钮类平移关节使用 `damping_ratio` API，同时计算 `Damping_D` 和 `Stiffness_K`。
- 已有标量通过单元素range传给公式，不再次随机采样。

该脚本会修改原始 `annotation.json`。批量运行前建议先执行 `--check`，并确保数据有备份或版本控制。

### 5.6 柜子数据准备

柜子对象目录应包含 `annotation.json` 和annotation引用的本地 `meshes/`：

```bash
python scripts/physics/prepare_cabinet_gpt_anno.py /path/to/cabinet_root
```

脚本不会修改 `annotation.json`，而是在每个对象目录生成 `gpt_anno.json`，补充：

- 本地 `mesh_files`
- `Damping_D` / `Stiffness_K`
- 顶层joints视图
- 弧度limit声明和audit信息

验证现有 `gpt_anno.json` 是否需要重建：

```bash
python scripts/physics/prepare_cabinet_gpt_anno.py /path/to/cabinet_root --check
```

## 6. annotation + OBJ/MTL/纹理 → USD

`convert_to_usd_final_version.py` 不是通用的URDF直转USD工具。它从对象目录读取：

- `gpt_anno.json` 或 `annotation.json`
- part对应的OBJ
- 可选MTL和贴图
- joint limit、轴、世界关节位姿
- mass、density、`Damping_D`、`Stiffness_K`

然后创建USD Mesh、Material、RigidBody、Collider、ArticulationRoot、Fixed/Revolute/Prismatic Joint和DriveAPI。

单对象转换：

```bash
python scripts/conversion/convert_to_usd_final_version.py \
  /path/to/category/object_id \
  --output_dir /path/to/usd_output
```

生成文件名为：

```text
<output_dir>/<category>_<object_id>.usd
```

处理含 `origin_info.json` 的整批预处理目录：

```bash
python scripts/conversion/convert_to_usd_final_version.py \
  /path/to/processed_category \
  --output_dir /path/to/usd_output \
  --original_base /optional/path/to/original_mesh_root
```

`--original_base` 可省略；省略后直接使用处理目录中的OBJ/MTL。`--use_whole_mesh` 只适用于存在 `link/whole/whole/whole.obj` 的旧布局。

### 带材质笔记本数据的批处理适配器

直接子目录布局，每个对象包含 `annotation.json`：

```bash
python scripts/conversion/convert_laptops_textured_export_to_usd.py \
  /path/to/laptops_textured_export \
  /path/to/laptops_textured_export_usd
```

嵌套布局，通过递归查找 `gpt_anno.json`：

```bash
python scripts/conversion/convert_laptop_remeshes_textured_new_to_usd.py \
  /path/to/laptop_remeshes_textured_new_small_gpt_rebuilt \
  /path/to/laptop_remeshes_textured_new_usd
```

两个适配器都支持：

- `--limit N`：小批量测试。
- `--override`：覆盖已有USD。
- 自动写 `conversion.log` 和 `conversion_summary.json`。
- 转换完成后立即检查USD能否打开以及mesh/material/joint数量。

嵌套版本还支持 `--objects asset_id source/asset_id`。

## 7. USD结果验证

直接子目录笔记本数据：

```bash
python scripts/validation/validate_laptops_textured_usd.py \
  /path/to/laptops_textured_export \
  /path/to/laptops_textured_export_usd
```

嵌套重建笔记本数据：

```bash
python scripts/validation/validate_laptop_remeshes_textured_new_usd.py \
  /path/to/laptop_remeshes_textured_new_small_gpt_rebuilt \
  /path/to/laptop_remeshes_textured_new_usd
```

检查内容包括：

- USD能否打开、default prim和articulation root是否正确。
- mesh/material数量是否与parts一致。
- 每个mesh是否绑定有效材质。
- 所有纹理 `Sdf.AssetPath` 是否能解析到实际文件。
- fixed/revolute/prismatic joint数量和类型。
- joint lower/upper limit。
- DriveAPI中的damping和stiffness是否与JSON一致。

这两个validator针对对应笔记本输出目录结构，不是任意USD的通用validator。

## 8. USD → URDF

### 单对象

```bash
python scripts/conversion/usd_to_urdf_single_final.py \
  --usd /path/to/object.usd \
  --out-dir /path/to/object_urdf
```

输出：

```text
object_urdf/
├── scene.urdf
└── parts/
    ├── link_name.obj
    ├── link_name.mtl
    └── textures/...
```

该脚本会：

- 提取USD rigid link和fixed/revolute/prismatic joint。
- 将关节轴转换到URDF child-link坐标系。
- 根据 `metersPerUnit` 处理世界平移和顶点单位。
- 将USD旋转limit从度转换为URDF弧度。
- 导出USD Preview Surface为OBJ/MTL/PBR贴图sidecar。
- 默认执行URDF FK与USD PhysX关节世界位姿一致性检查。

只有确认源USD存在非标准结构时才使用 `--no-verify` 跳过FK检查。

### 批量

```bash
python scripts/conversion/usd_to_urdf_batch.py \
  --base-dir /path/to/usd_dataset \
  --save-path /path/to/urdf_dataset
```

输出目录会镜像USD相对路径。批处理会预检查并分类跳过：

- 无link的USD
- 只有fixed joint的USD
- joint body关系无效的USD
- 已经存在 `scene.urdf` 的对象

常用参数：

- `--overwrite`：重新处理已有URDF。
- `--no-verify`：传递给单对象转换器。
- `--error-log PATH`：指定详细错误日志。

批处理结束后会写：

```text
usd_to_urdf_batch_summary.log
usd_to_urdf_batch_errors.log
```

## 9. 脚本职责速查

| 阶段 | 脚本 | 主要输入 | 主要输出/作用 |
|---|---|---|---|
| 发现 | `urdf_package_discovery.py` | 数据根目录 | URDF包列表 |
| 预处理 | `preprocess_private_urdf.py` | URDF + parts | 批量处理入口 |
| 预处理 | `preprocess_demo.py` | 单层URDF包 | OBJ分组、坐标变换、材质复制 |
| 底层几何 | `preprocess_IM.py` | OBJ、关节变换 | 法线、旋转、世界坐标工具 |
| 标注辅助 | `build_autolab_annotation.py` | OBJ、obj_info、USD prim | bbox、link字段和语义辅助函数 |
| 结构标注 | `build_private_gpt_anno.py` | processed + 对应USD | `gpt_anno.json` |
| 结构合并 | `build_generated_gpt_anno.py` | 原始annotation + processed | 完整 `gpt_anno.json` |
| 柜子准备 | `prepare_cabinet_gpt_anno.py` | annotation + meshes | 柜子 `gpt_anno.json` |
| Kimi标注 | `annotate_private_data.py` | gpt_anno + multiview | `gpt_phys.json` |
| PartNet标注 | `annotate_partnet_simready.py` | refined结构 + 4视图 | `vlm_anno.json` |
| 标注统计 | `summarize_partnet_vlm.py` | vlm_anno + refined | 对比report |
| 物理公式 | `physx_utils.py` | 行程、力、时间、质量、阻尼比 | damping/stiffness函数 |
| 物理回填 | `populate_joint_drives.py` | annotation.json | 原位写入Drive参数 |
| USD生成 | `convert_to_usd_final_version.py` | JSON + OBJ/MTL/texture | articulated USD |
| 数据集批转 | `convert_laptops_textured_export_to_usd.py` | 直接子目录数据 | 批量USD、日志、summary |
| 数据集批转 | `convert_laptop_remeshes_textured_new_to_usd.py` | 嵌套重建数据 | 批量USD、日志、summary |
| USD验证 | `validate_laptops_textured_usd.py` | annotation + USD | validation report |
| USD验证 | `validate_laptop_remeshes_textured_new_usd.py` | gpt_anno + USD | validation report |
| URDF导出 | `usd_to_urdf_single_final.py` | 单个USD | scene.urdf + parts |
| URDF导出 | `usd_to_urdf_batch.py` | USD根目录 | 镜像批量URDF + 日志 |

## 10. 安全运行建议

1. 第一次处理新数据集时使用 `--dry-run`、`--limit 1` 或 `--objects`。
2. `populate_joint_drives.py` 会原位修改 `annotation.json`；先使用 `--check`。
3. `--override`、`--overwrite` 只在确认旧结果可以替换时使用。
4. 转换后不要只检查文件是否存在，应继续运行对应validator。
5. 关节异常时优先比较JSON、USD和URDF三处的joint type、axis、anchor和limit。
6. 材质异常时检查OBJ中的 `mtllib/usemtl`、MTL贴图路径以及USD的 `Sdf.AssetPath`。
7. 批处理失败时保留 `conversion.log`、summary和error log，便于精确复现单个对象。

## 11. 一条典型的生成数据命令链

```bash
# 1. 检查并回填原始物理Drive参数
python scripts/physics/populate_joint_drives.py /path/to/generated_source --check
python scripts/physics/populate_joint_drives.py /path/to/generated_source

# 2. URDF网格预处理（若尚未处理）
python scripts/preprocessing/preprocess_private_urdf.py \
  --base-dir /path/to/generated_urdf \
  --out-dir /path/to/processed_generated \
  --skip-existing

# 3. 将原始annotation与处理后的几何/关节重新合并
python scripts/annotation/build_generated_gpt_anno.py \
  --source-dir /path/to/generated_source \
  --processed-dir /path/to/processed_generated

# 4. 转成USD
python scripts/conversion/convert_to_usd_final_version.py \
  /path/to/processed_generated/object_id \
  --output_dir /path/to/usd_output

# 5. 如有需要，再把USD导出成URDF
python scripts/conversion/usd_to_urdf_single_final.py \
  --usd /path/to/usd_output/category_object_id.usd \
  --out-dir /path/to/final_urdf/object_id
```

不同数据集的目录结构不完全一致时，优先保留核心转换器不变，为数据集增加一个薄的批处理适配器，并在适配器中记录日志、summary和结构验证结果。
