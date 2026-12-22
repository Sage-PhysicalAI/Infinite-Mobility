# Mobility-PhyX data pipeline

English · [简体中文](README.zh-CN.md) · [From Parts to Sim](https://yinoqifu00.github.io/parts-to-sim/)

Use these scripts to prepare articulated meshes, annotate rigid links and joints,
compute joint drives, and export assets to USD or URDF. You can start from an
existing asset without running the procedural generator.

## Choose a starting point

| Input | Script directory | Result |
| --- | --- | --- |
| URDF packages with OBJ meshes | [Preprocessing](scripts/preprocessing/) | Grouped meshes, joint frames and `obj_info.json` |
| Processed meshes plus existing annotations or matching USD assets | [Annotation](scripts/annotation/) | Structural or merged `gpt_anno.json` |
| Object annotations and rendered views | [Annotation](scripts/annotation/) | VLM estimates in `gpt_phys.json` or `vlm_anno.json` |
| Motion ranges, forces and timing | [Physics](scripts/physics/) | Joint damping and stiffness |
| Annotated meshes or an articulated USD | [Conversion](scripts/conversion/) | USD or a URDF package with meshes and textures |
| Laptop datasets and their exported USD files | [Validation](scripts/validation/) | Dataset-specific validation reports |

## Find URDF packages

Run the examples from this directory. Replace the example paths with your own.
The discovery pass uses only the Python standard library and leaves the input
and output directories unchanged.

```bash
cd data_pipeline
python3 scripts/preprocessing/preprocess_private_urdf.py \
  --base-dir /path/to/source_urdf --out-dir /path/to/processed --dry-run
```

Each object directory should contain `scene.urdf` or `mobility.urdf` and a
`parts/` directory. Nested category directories are supported.

## Set up an isolated environment

The pipeline uses a different Blender version from the original Infinite
Mobility generator. Use a separate environment with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For mesh preprocessing, run the discovery command again with `--limit 1` in
place of `--dry-run`. Inspect the output before processing the full dataset.
Preprocessing preserves the relative object paths under the output root.

## Export an annotated object

For generated data, point both roots at a single category. The source directory
must contain `<id>/annotation.json`, and the processed directory must contain
`<id>/obj_info.json` and the corresponding OBJ files. The builder combines
source semantics and physics with processed mesh bounds and joint frames.

```bash
python scripts/annotation/build_generated_gpt_anno.py \
  --source-dir /path/to/generated/cabinet \
  --processed-dir /path/to/processed/cabinet --objects 001

python scripts/conversion/convert_to_usd_final_version.py \
  /path/to/processed/cabinet/001 --output_dir /path/to/usd

python scripts/conversion/usd_to_urdf_single_final.py \
  --usd /path/to/usd/cabinet_001.usd --out-dir /path/to/urdf/cabinet/001
```

The USD exporter reads `gpt_anno.json` first, then `annotation.json`.
For revolute limits it treats `annotation.json` and the generated-data schema
as radians. For other `gpt_anno.json` files it assumes degrees unless the
top-level field `"joint_limit_unit": "rad"` specifies radians. Check this
field when using limits from URDF. The URDF exporter verifies joint poses
by forward kinematics by default.

## Estimate physical properties

- **Structural annotations.** Run `scripts/annotation/build_private_gpt_anno.py`
  with `--processed-dir`, `--usd-dir` and `--dry-run` to check the object
  matches. Supply matching USD files and externally rendered views in
  `multiview/*_RGB.png`. The optional filters live in [configs](configs/).
  In write mode an exclusion can remove a previous structural annotation.
- **VLM estimates.** Set `VLM_API_KEY` and `VLM_BASE_URL` in your shell using
  [the example](.env.example). The annotation clients send images and object
  metadata to the configured endpoint. Run
  `scripts/annotation/annotate_private_data.py --path /path/to/processed`
  with Python. This writes `gpt_phys.json` separately. Review the estimates and
  merge the physical fields into the matching parts before exporting USD.
  The exporter does not read the estimates file automatically.
- **Joint drives.** For supported sliders, buttons and doors, run
  `python scripts/physics/populate_joint_drives.py /path/to/annotation.json --check`.
  The check fails on missing or stale drive values. Omitting `--check`
  updates the input file in place. Keep a copy of the original.

See the [detailed command reference in Chinese](README.zh-CN.md) for the input
schemas, PartNet-Mobility workflow, category-specific adapters and batch conversion.
