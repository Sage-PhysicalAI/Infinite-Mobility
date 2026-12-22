#!/usr/bin/env python3
"""Pure VLM physical annotation for PartNet-Mobility_SimReady assets.

Only structural/kinematic fields and normalized mesh bounds are copied from the
human-refined ``<uid>_annotation.json`` into the model prompt. Human physical
answers (real dimensions, material, density, mass, force, time, damping and
stiffness) are never included in the prompt.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import OpenAI
from tqdm import tqdm

import annotate_private_data as private_annotator


VIEW_NAMES = ("front", "right", "back", "left")
OUTPUT_FILENAME = "vlm_anno.json"
ALLOWED_PLACEMENTS = {"OnFloor", "OnObject", "OnWall", "OnCeiling", "OnTable"}
NONE_VALUES = {None, "None", "none", "null", ""}

MESHLESS_PROMPT_ADDENDUM = """

========================
PARTNET MESHLESS-HELPER OVERRIDE
========================
Some input parts are kinematic helper links with normalized_dimensions equal to
"None". They intentionally have no renderable mesh and no physical mass. For
each such helper, preserve its label/name and annotate its joint behavior, but
output these four common fields exactly:
- "dimensions": "None"
- "material": "None"
- "density": "None"
- "mass": "None"

This helper rule overrides the general positive-dimensions and positive-mass
rules. Joint-conditional fields remain mandatory. In particular, a meshless
prismatic helper still needs has_damping_ratio, Force_range, and either
time_range or damping_ratio_range according to the existing rules.
""".strip()

DEGENERATE_BBOX_PROMPT_ADDENDUM = """

========================
ZERO-THICKNESS PART OVERRIDE
========================
Some renderable parts have one normalized_dimensions component equal to 0.00
because the source mesh is a mathematically thin surface. This is valid source
geometry, not a missing part. Preserve the zero component when applying
scale_c and output that component as 0.000 (or the correctly rounded near-zero
value). The other components, material, density, and mass remain required;
mass must still be physically positive because a real counterpart has finite
thickness even though the source bbox is degenerate. This rule overrides only
the general requirement that all three dimension components be positive.
""".strip()


def parse_dimensions(
    value: Any,
    context: str,
    allow_none: bool = False,
    allow_zero: bool = False,
) -> list[float] | None:
    if value in NONE_VALUES:
        if allow_none:
            return None
        raise ValueError(f"{context}: dimensions may not be None")
    if not isinstance(value, str):
        raise TypeError(f"{context}: dimensions must be an 'x*y*z' string")
    # Most PartNet annotations use ``x*y*z``, while a small legacy subset uses
    # comma-separated triples.  Treat both as the same source bbox encoding.
    pieces = re.split(r"\s*(?:\*|,)\s*", value.strip())
    if len(pieces) != 3:
        raise ValueError(
            f"{context}: expected three '*' or comma separated dimensions, got {value!r}"
        )
    dims = [float(piece) for piece in pieces]
    if allow_zero:
        valid = all(math.isfinite(v) and v >= 0.0 for v in dims) and any(v > 0.0 for v in dims)
    else:
        valid = all(math.isfinite(v) and v > 0.0 for v in dims)
    if not valid:
        qualifier = "nonnegative with at least one positive component" if allow_zero else "positive"
        raise ValueError(f"{context}: dimensions must be finite and {qualifier}, got {value!r}")
    return dims


def parse_number(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{context}: bool is not a numeric value")
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", value)
        if not match:
            raise ValueError(f"{context}: no numeric value in {value!r}")
        result = float(match.group(0))
    else:
        raise TypeError(f"{context}: unsupported numeric value {value!r}")
    if not math.isfinite(result):
        raise ValueError(f"{context}: value is not finite")
    return result


def validate_range(value: Any, context: str, strictly_positive: bool = True) -> list[float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{context}: expected a two-element list")
    low = parse_number(value[0], f"{context}[0]")
    high = parse_number(value[1], f"{context}[1]")
    if strictly_positive and low <= 0.0:
        raise ValueError(f"{context}: lower value must be positive")
    if high < low:
        raise ValueError(f"{context}: upper value must be >= lower value")
    return [low, high]


def annotation_path(asset_dir: Path) -> Path:
    path = asset_dir / f"{asset_dir.name}_annotation.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing refined annotation: {path}")
    return path


def load_refined_annotation(asset_dir: Path) -> dict:
    data = json.loads(annotation_path(asset_dir).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Annotation root is not a dict: {asset_dir}")
    return data


def sanitized_structural_input(refined: dict) -> dict:
    """Return exactly the fields that may be shown to the VLM."""
    for key in ("uid", "category", "normalized_dim", "parts"):
        if key not in refined:
            raise KeyError(f"Refined annotation missing required key {key!r}")
    parse_dimensions(refined["normalized_dim"], "whole normalized_dim")
    if not isinstance(refined["parts"], list) or not refined["parts"]:
        raise ValueError("Refined annotation parts must be a non-empty list")

    safe_parts = []
    for index, part in enumerate(refined["parts"]):
        context = f"parts[{index}]"
        if not isinstance(part, dict):
            raise TypeError(f"{context}: expected dict")
        required = (
            "label",
            "name",
            "normalized_dim",
            "parent_link",
            "parent_joint_type",
            "parent_joint_limit",
        )
        for key in required:
            if key not in part:
                raise KeyError(f"{context}: missing {key!r}")
        meshless = part["normalized_dim"] in NONE_VALUES
        parse_dimensions(
            part["normalized_dim"],
            f"{context}.normalized_dim",
            allow_none=True,
            allow_zero=True,
        )
        joint_type = part["parent_joint_type"]
        if joint_type not in {"fixed", "revolute", "continuous", "prismatic"}:
            raise ValueError(f"{context}: unsupported joint type {joint_type!r}")
        limits = part["parent_joint_limit"]
        if joint_type in {"revolute", "prismatic"}:
            if not isinstance(limits, dict) or "lower" not in limits or "upper" not in limits:
                raise ValueError(f"{context}: {joint_type} joint requires lower/upper limits")
            lower = parse_number(limits["lower"], f"{context}.lower")
            upper = parse_number(limits["upper"], f"{context}.upper")
            if upper <= lower:
                raise ValueError(f"{context}: joint upper must be greater than lower")
        safe_parts.append(
            {
                "label": part["label"],
                "name": part["name"],
                "normalized_dim": "None" if meshless else part["normalized_dim"],
                "parent_link": part["parent_link"],
                "parent_joint_type": joint_type,
                "parent_joint_limit": limits,
            }
        )
    return {
        "uid": str(refined["uid"]),
        "category": refined["category"],
        "normalized_dim": refined["normalized_dim"],
        "parts": safe_parts,
    }


def build_prompt(safe_input: dict, image_count: int) -> str:
    prompt = private_annotator.build_prompt_from_gpt_anno(safe_input, image_count)
    meshless_names = [
        part["name"] for part in safe_input["parts"] if part["normalized_dim"] in NONE_VALUES
    ]
    prompt += (
        "\n\nThe four images are supplied in this order: front, right, back, left. "
        "They are visual evidence only; do not infer scale from their pixel size."
    )
    if meshless_names:
        prompt += "\n\n" + MESHLESS_PROMPT_ADDENDUM
        prompt += "\nMeshless helper link names in this object: " + json.dumps(meshless_names)
    degenerate_names = []
    for part in safe_input["parts"]:
        if part["normalized_dim"] in NONE_VALUES:
            continue
        dims = parse_dimensions(
            part["normalized_dim"],
            f"{part['name']}.normalized_dim",
            allow_zero=True,
        )
        if any(value == 0.0 for value in dims):
            degenerate_names.append(part["name"])
    if degenerate_names:
        prompt += "\n\n" + DEGENERATE_BBOX_PROMPT_ADDENDUM
        prompt += "\nZero-thickness source link names in this object: " + json.dumps(degenerate_names)
    return prompt


def load_images(asset_dir: Path, image_size: int, rgba_background: str) -> list[str]:
    images = []
    for view in VIEW_NAMES:
        path = asset_dir / f"{view}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Missing rendered view: {path}")
        images.append(private_annotator.encode_image(str(path), image_size, rgba_background))
    return images


def validate_payload(payload: dict, safe_input: dict) -> None:
    required_top = {
        "overall_description",
        "dimensions",
        "scale_c",
        "volume",
        "placement",
        "parts",
    }
    if set(payload) != required_top:
        raise ValueError(
            f"Top-level keys mismatch: missing={sorted(required_top-set(payload))}, "
            f"extra={sorted(set(payload)-required_top)}"
        )
    descriptions = payload["overall_description"]
    if not isinstance(descriptions, list) or len(descriptions) != 10:
        raise ValueError("overall_description must contain exactly 10 strings")
    if not all(isinstance(item, str) and item.strip() for item in descriptions):
        raise ValueError("overall_description entries must be non-empty strings")

    whole_dims = parse_dimensions(payload["dimensions"], "dimensions")
    scale_c = parse_number(payload["scale_c"], "scale_c")
    volume = parse_number(payload["volume"], "volume")
    if scale_c <= 0.0 or volume < 0.0:
        raise ValueError("scale_c must be positive and volume must be nonnegative")
    # Tiny objects in the source annotations store volume at four-decimal
    # precision, so a physically positive product can legitimately serialize
    # as 0.0.  Reject zero only when the displayed dimensions imply a clearly
    # non-tiny object.
    if volume == 0.0 and math.prod(whole_dims) >= 0.0005:
        raise ValueError("volume may be 0.0 only when dimensions round to a tiny volume")
    normalized_whole = parse_dimensions(safe_input["normalized_dim"], "normalized_dim")
    expected_whole = [scale_c * value for value in normalized_whole]
    if any(abs(actual - expected) > 0.0025 for actual, expected in zip(whole_dims, expected_whole)):
        raise ValueError(
            f"dimensions are inconsistent with scale_c: got={whole_dims}, expected={expected_whole}"
        )

    placement = payload["placement"]
    if not isinstance(placement, list) or not 1 <= len(placement) <= 2:
        raise ValueError("placement must contain one or two entries")
    if len(set(placement)) != len(placement) or not set(placement) <= ALLOWED_PLACEMENTS:
        raise ValueError(f"Invalid placement values: {placement!r}")

    output_parts = payload["parts"]
    input_parts = safe_input["parts"]
    if not isinstance(output_parts, list) or len(output_parts) != len(input_parts):
        raise ValueError("Output parts must preserve the complete input part list")

    for index, (result, source) in enumerate(zip(output_parts, input_parts)):
        context = f"parts[{index}]"
        if not isinstance(result, dict):
            raise TypeError(f"{context}: output must be a dict")
        if result.get("label") != source["label"] or result.get("name") != source["name"]:
            raise ValueError(f"{context}: label/name or input order changed")
        joint_type = source["parent_joint_type"]
        meshless = source["normalized_dim"] in NONE_VALUES
        expected_keys = {"label", "name", "dimensions", "material", "density", "mass"}
        if joint_type == "fixed":
            expected_keys |= {"Damping_D", "Stiffness_K"}
        else:
            expected_keys |= {"has_damping_ratio", "Force_range"}
            if joint_type in {"revolute", "continuous"}:
                expected_keys.add("arm_y")
            has_ratio = result.get("has_damping_ratio")
            if not isinstance(has_ratio, bool):
                raise TypeError(f"{context}.has_damping_ratio must be bool")
            expected_keys.add("damping_ratio_range" if has_ratio else "time_range")
        if set(result) != expected_keys:
            raise ValueError(
                f"{context}: keys mismatch: missing={sorted(expected_keys-set(result))}, "
                f"extra={sorted(set(result)-expected_keys)}"
            )

        if meshless:
            for key in ("dimensions", "material", "density", "mass"):
                if result[key] != "None":
                    raise ValueError(f"{context}.{key} must be the string 'None' for meshless helper")
        else:
            part_dims = parse_dimensions(
                result["dimensions"], f"{context}.dimensions", allow_zero=True
            )
            normalized_part = parse_dimensions(
                source["normalized_dim"], f"{context}.normalized_dim", allow_zero=True
            )
            expected_dims = [scale_c * value for value in normalized_part]
            if any(abs(actual - expected) > 0.0025 for actual, expected in zip(part_dims, expected_dims)):
                raise ValueError(
                    f"{context}.dimensions inconsistent with scale_c: "
                    f"got={part_dims}, expected={expected_dims}"
                )
            material = result["material"]
            if not isinstance(material, list) or not 1 <= len(material) <= 3:
                raise ValueError(f"{context}.material must contain one to three materials")
            if not all(isinstance(item, str) and item.strip() for item in material):
                raise ValueError(f"{context}.material values must be non-empty strings")
            density = parse_number(result["density"], f"{context}.density")
            mass = parse_number(result["mass"], f"{context}.mass")
            if density <= 0.0 or mass <= 0.0:
                raise ValueError(f"{context}: density and mass must be positive")

        if joint_type == "fixed":
            if parse_number(result["Damping_D"], f"{context}.Damping_D") != 0.0:
                raise ValueError(f"{context}.Damping_D must be zero for fixed part")
            if parse_number(result["Stiffness_K"], f"{context}.Stiffness_K") != 0.0:
                raise ValueError(f"{context}.Stiffness_K must be zero for fixed part")
            continue

        validate_range(result["Force_range"], f"{context}.Force_range")
        if result["has_damping_ratio"]:
            ratio = validate_range(
                result["damping_ratio_range"],
                f"{context}.damping_ratio_range",
            )
            if ratio != [1.0, 1.2]:
                raise ValueError(f"{context}.damping_ratio_range must be exactly [1.0, 1.2]")
        else:
            validate_range(result["time_range"], f"{context}.time_range")
        if joint_type in {"revolute", "continuous"}:
            arm = parse_number(result["arm_y"], f"{context}.arm_y")
            if arm <= 0.0:
                raise ValueError(f"{context}.arm_y must be positive")
            if not meshless:
                dims = parse_dimensions(
                    result["dimensions"], f"{context}.dimensions", allow_zero=True
                )
                if arm > max(dims) + 1e-6:
                    raise ValueError(f"{context}.arm_y exceeds part dimensions")


def relative_error(predicted: float, reference: float) -> float | None:
    if reference == 0.0:
        return None
    return abs(predicted - reference) / abs(reference)


def compare_with_refined(payload: dict, refined: dict) -> dict:
    """Compute an audit summary after inference; never used to build the prompt."""
    summary: dict[str, Any] = {"whole": {}, "parts": []}
    pred_dims = parse_dimensions(payload["dimensions"], "predicted dimensions")
    ref_dims = parse_dimensions(refined["dimensions"], "refined dimensions")
    summary["whole"] = {
        "dimension_relative_errors": [
            relative_error(pred, ref) for pred, ref in zip(pred_dims, ref_dims)
        ],
        "scale_c_relative_error": relative_error(
            parse_number(payload["scale_c"], "predicted scale_c"),
            parse_number(refined["scale_c"], "refined scale_c"),
        ),
        "volume_relative_error": relative_error(
            parse_number(payload["volume"], "predicted volume"),
            parse_number(refined["volume"], "refined volume"),
        ),
        "placement_exact": payload["placement"] == refined.get("placement"),
    }
    refined_by_name = {part["name"]: part for part in refined["parts"]}
    for part in payload["parts"]:
        reference = refined_by_name[part["name"]]
        row: dict[str, Any] = {
            "name": part["name"],
            "label": part["label"],
            "meshless": part["dimensions"] == "None",
        }
        if not row["meshless"]:
            pd = parse_dimensions(
                part["dimensions"],
                f"{part['name']} predicted dimensions",
                allow_zero=True,
            )
            rd = parse_dimensions(
                reference["dimensions"],
                f"{part['name']} refined dimensions",
                allow_zero=True,
            )
            row["dimension_relative_errors"] = [
                relative_error(pred, ref) for pred, ref in zip(pd, rd)
            ]
            row["mass_relative_error"] = relative_error(
                parse_number(part["mass"], f"{part['name']} predicted mass"),
                parse_number(reference["mass"], f"{part['name']} refined mass"),
            )
            predicted_materials = {str(value).lower() for value in part["material"]}
            refined_material = reference.get("material", [])
            if isinstance(refined_material, str):
                refined_material = [refined_material]
            row["material_overlap"] = bool(
                predicted_materials & {str(value).lower() for value in refined_material}
            )
        for key, actual_key in (("Force_range", "Force"), ("time_range", "time")):
            if key in part and actual_key in reference:
                low, high = validate_range(part[key], f"{part['name']}.{key}")
                actual = parse_number(reference[actual_key], f"{part['name']}.{actual_key}")
                row[f"refined_{actual_key}_inside_predicted_range"] = low <= actual <= high
        summary["parts"].append(row)
    return summary


def discover_assets(dataset_root: Path, categories: list[str] | None, objects: list[str] | None) -> list[Path]:
    category_filter = set(categories or [])
    object_filter = set(objects or [])
    assets = []
    for category_dir in sorted(path for path in dataset_root.iterdir() if path.is_dir()):
        if category_filter and category_dir.name not in category_filter:
            continue
        for asset_dir in sorted(path for path in category_dir.iterdir() if path.is_dir()):
            if object_filter and asset_dir.name not in object_filter and f"{category_dir.name}/{asset_dir.name}" not in object_filter:
                continue
            if (asset_dir / f"{asset_dir.name}_annotation.json").is_file():
                assets.append(asset_dir)
    return assets


class CompactConsoleFormatter(logging.Formatter):
    """Keep full comparisons on disk without flooding/blocking the terminal."""

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return re.sub(r"comparison=\{.*$", "comparison=<omitted>", rendered)


def setup_logger(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("annotate_partnet_simready")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    format_string = "[%(asctime)s][%(levelname)s] %(message)s"
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(format_string))
    logger.addHandler(file_handler)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(CompactConsoleFormatter(format_string))
    logger.addHandler(console_handler)
    return logger


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def process_asset(asset_dir: Path, args: argparse.Namespace, logger: logging.Logger) -> dict:
    category = asset_dir.parent.name
    output_path = args.output_root / category / asset_dir.name / OUTPUT_FILENAME
    result = {"asset": f"{category}/{asset_dir.name}", "status": "unknown", "usd": 0.0}
    try:
        refined = load_refined_annotation(asset_dir)
        safe_input = sanitized_structural_input(refined)
        if output_path.is_file() and not args.override:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            validate_payload(existing, safe_input)
            result["status"] = "skipped_valid"
            logger.info("[SKIP_VALID] %s", result["asset"])
            return result
        prompt = build_prompt(safe_input, len(VIEW_NAMES))
        images = load_images(asset_dir, args.image_encode_size, args.rgba_background)

        validation_error = ""
        for attempt in range(1, args.max_attempts + 1):
            attempt_prompt = prompt
            if validation_error:
                attempt_prompt += (
                    "\n\nYour previous response failed strict validation with this error:\n"
                    + validation_error
                    + "\nReturn a corrected complete JSON object."
                )
            for api_try in range(1, args.api_retries + 1):
                try:
                    raw, pt, cached_pt, ct, usd = private_annotator.chat_with_images(
                        prompt=attempt_prompt,
                        base64_image_list=images,
                        model_name=args.model_name,
                        timeout=args.api_timeout,
                    )
                    break
                except Exception as exc:
                    if api_try >= args.api_retries:
                        raise
                    delay = min(30, 2 ** (api_try - 1))
                    logger.warning(
                        "[API_RETRY] %s api_attempt=%d/%d delay=%ds %s: %s",
                        result["asset"],
                        api_try,
                        args.api_retries,
                        delay,
                        type(exc).__name__,
                        exc,
                    )
                    time.sleep(delay)
            result["usd"] += usd
            result["prompt_tokens"] = result.get("prompt_tokens", 0) + pt
            result["cached_prompt_tokens"] = result.get("cached_prompt_tokens", 0) + cached_pt
            result["completion_tokens"] = result.get("completion_tokens", 0) + ct
            try:
                payload = private_annotator.extract_json_dict(raw)
                validate_payload(payload, safe_input)
                atomic_write_json(output_path, payload)
                comparison = compare_with_refined(payload, refined)
                result["comparison"] = comparison
                result["status"] = "success"
                result["attempts"] = attempt
                logger.info(
                    "[SUCCESS] %s attempts=%d cost=$%.6f comparison=%s",
                    result["asset"],
                    attempt,
                    result["usd"],
                    json.dumps(comparison, ensure_ascii=False, separators=(",", ":")),
                )
                return result
            except Exception as exc:
                validation_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "[INVALID] %s attempt=%d/%d %s",
                    result["asset"],
                    attempt,
                    args.max_attempts,
                    validation_error,
                )
        raise ValueError(f"Model output remained invalid: {validation_error}")
    except Exception as exc:
        result["status"] = "failed"
        result["reason"] = f"{type(exc).__name__}: {exc}"
        logger.exception("[FAILED] %s %s", result["asset"], result["reason"])
        return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--model-name",
        default="kimi-k2.5",
        help="Vision annotation model (default: kimi-k2.5).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("VLM_BASE_URL", ""),
    )
    parser.add_argument(
        "--api-key-env",
        default="VLM_API_KEY",
        help="Environment-variable name containing the API credential.",
    )
    parser.add_argument("--image-encode-size", type=int, choices=(256, 512), default=512)
    parser.add_argument(
        "--rgba-background",
        choices=("auto", "black", "white", "gray"),
        default="auto",
    )
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--api-timeout", type=int, default=300)
    parser.add_argument("--api-retries", type=int, default=5)
    parser.add_argument("--override", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-path", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.dataset_root = args.dataset_root.resolve()
    args.output_root = args.output_root.resolve()
    if args.log_path is None:
        args.log_path = args.output_root / "logs" / "annotate_partnet_simready.log"
    logger = setup_logger(args.log_path.resolve())
    private_annotator._CURRENT_PRICING = private_annotator.resolve_model_pricing(args.model_name)
    assets = discover_assets(args.dataset_root, args.categories, args.objects)
    if args.limit is not None:
        assets = assets[: args.limit]
    logger.info(
        "Discovered %d assets model=%s workers=%d started=%s",
        len(assets),
        args.model_name,
        args.max_workers,
        datetime.now().isoformat(timespec="seconds"),
    )
    if args.dry_run:
        for asset in assets:
            print(f"{asset.parent.name}/{asset.name}")
        return 0
    if not assets:
        logger.error("No matching assets")
        return 1

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        logger.error(
            "Missing API credential: set environment variable %s",
            args.api_key_env,
        )
        return 2
    if not args.base_url:
        logger.error("Missing API base URL: set VLM_BASE_URL or pass --base-url")
        return 2
    private_annotator.client = OpenAI(base_url=args.base_url, api_key=api_key)

    results = []
    workers = max(1, int(args.max_workers))
    if workers == 1:
        for asset in tqdm(assets, desc="annotate"):
            results.append(process_asset(asset, args, logger))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(process_asset, asset, args, logger): asset for asset in assets
            }
            for future in tqdm(as_completed(future_map), total=len(future_map), desc="annotate"):
                results.append(future.result())

    status_counts: dict[str, int] = {}
    for result in results:
        status_counts[result["status"]] = status_counts.get(result["status"], 0) + 1
    total_cost = sum(float(result.get("usd", 0.0)) for result in results)
    logger.info("Finished status=%s total_cost=$%.6f", status_counts, total_cost)
    return 1 if status_counts.get("failed", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
