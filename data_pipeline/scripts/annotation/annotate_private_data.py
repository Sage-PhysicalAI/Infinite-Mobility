#!/usr/bin/env python3
"""Batch physical annotation for articulated objects via vision API."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from io import BytesIO

import numpy as np
from openai import OpenAI
from PIL import Image
from tqdm import tqdm

MODEL_CATALOG = [
    {
        "model_name": "gpt-5.4",
        "input_dollars_per_million_tokens": 2.5,
        "output_dollars_per_million_tokens": 15.0,
        "cached_input_dollars_per_million_tokens": 0.25,
    },
    {
        "model_name": "kimi-k2.5",
        "input_dollars_per_million_tokens": 0.58,
        "output_dollars_per_million_tokens": 3.0430,
        "cached_input_dollars_per_million_tokens": 0.1010,
    },
]
DEFAULT_BASE_URL = os.environ.get("VLM_BASE_URL", "")

# Initialized in main() after the credential is read from the selected
# environment variable. No API credential is stored in this repository.
client: OpenAI | None = None

ARTICULATED_OBJECT_ANNOTATION_PROMPT = """
You are an expert 3D vision annotator for real-world articulated objects.

You will annotate ONE articulated object using:
- Real-world semantic category: {semantic_name}
- Number of parts: {num_parts}
- Part structure, kinematics, and per-part mesh bbox (normalized dimensions):
{parts_kinematics_json}
- Multi-view RGB images of the WHOLE object: {num_images} images
- Whole-object mesh bbox size (normalized, same coordinate frame as parts):
  {whole_normalized_dimensions}

Notes on normalized dimensions:
- Format is always "x*y*z" (three positive numbers separated by '*').
- These are mesh-space bounding box sizes (NOT real-world meters).
- Example whole value: "0.10*0.20*0.10"
- Each part entry must include key "normalized_dimensions" with the same format.

Important global rules:
- Treat the object as a REAL physical articulated object (not a toy, not an abstract CAD-only model).
- Base all visual claims ONLY on the provided images. Do NOT hallucinate unseen components.
- The images contain NO reliable color/texture/material information. Therefore:
  - Captions must NOT mention color, material, finish, texture, transparency, glossiness, or appearance style.
  - Captions must focus on geometry, topology, salient components, articulation, and functional clues.
- Output EXACTLY one Python-parseable JSON object (a dict). No markdown, no code fences, no explanations, no extra keys.
- Use ONLY the keys required below. Do not add commentary fields.

========================
TASK 1) WHOLE-OBJECT ANNOTATION
========================

Step A — Rough real-world size estimate
1) Using real-world knowledge of "{semantic_name}" and the multi-view images, estimate a plausible whole-object bounding box size in meters:
   (L0, W0, H0).
2) Compute Volume0 = L0 * W0 * H0  (m^3).

Step B — Convert mesh bbox to real-world size with fixed volume
Parse whole mesh bbox from:
{whole_normalized_dimensions}
Let (rx, ry, rz) be the three numbers in order.

Enforce the mesh bbox axis proportions while keeping Volume0 unchanged:
- scale_c = (Volume0 / (rx * ry * rz))^(1/3)
- Final whole dimensions (meters):
  L = scale_c * rx
  W = scale_c * ry
  H = scale_c * rz

Step C — Whole-object text captions (for text-to-3D)
Generate TEN captions in key "overall_description" as a list of plain strings:
- Caption #1: most detailed (~50 words)
- Caption #10: most brief (<=10 words)
- Captions must become progressively shorter from #1 to #10
- Vary styles across the set, e.g.:
  - formal product description
  - creative ("Create ...")
  - goal-directed ("I'm looking for ...")
  - question form
  - imperative ("Generate ...")
- Each caption should mention, as appropriate:
  - overall form/shape (e.g., rectangular, cylindrical)
  - salient components and articulations (e.g., hinged door, sliding drawer, rotary knob)
  - functional/use clues consistent with a real {semantic_name}
- Do NOT include any numeric size values (meters, centimeters, length/width/height numbers, etc.) in captions.
- Output raw plain text strings only (no bullets, numbering, markdown).

Step D — Placement (where the object is typically placed in real scenes)
Choose 1 to 2 values from this EXACT allowed set (no other strings):
  OnFloor, OnObject, OnWall, OnCeiling, OnTable

Use object category "{semantic_name}", multi-view geometry/structure, and real-world usage:
- OnFloor: freestanding on ground (chairs, cabinets, vehicles, large appliances on ground)
- OnTable: typically sits on a desk/table/workbench (laptop, microscope, small tools)
- OnObject: typically rests on another object/surface (phone on stand, item on shelf stack)
- OnWall: wall-mounted or built-in on vertical surface (wall cabinet, wall hook rack, dishwasher)
- OnCeiling: ceiling-mounted (hanging lamp, ceiling fan, suspended fixture)

Output as list "placement" with 1–2 entries. Do NOT output more than 2. Order by most
typical first. Base on functional placement in real environments, NOT the arbitrary pose
in normalized render images.

Whole-object required outputs:
- "dimensions": "L*W*H"  (meters, 3 decimals)
- "volume": Volume0       (m^3, 4 decimals)
- "scale_c": scale_c      (4 decimals)
- "overall_description": [ ...10 strings... ]
- "placement": [ ...1 to 2 strings from allowed set... ]

========================
TASK 2) PART-LEVEL ANNOTATION
========================

For EACH part in {parts_kinematics_json} (preserve input order), output one dict in "parts".

Common required fields (all parts):
- "label": part semantic label (from input)
- "name": link name (from input)
- "dimensions": part real-world bbox size in meters, computed from that part's
  "normalized_dimensions" = "px*py*pz":
    Lp = scale_c * px
    Wp = scale_c * py
    Hp = scale_c * pz
  Output format: "Lp*Wp*Hp" (3 decimals)
- "material": list of 1 to 3 realistic, standard material names (e.g., "metal", "plastic")
- "density": string like "1150 kg/m^3"
- "mass": numeric string in kg, e.g., "5.3"
  MUST be strictly greater than 0 after rounding to the written decimal places.
  Do NOT output "0", "0.0", or "0.000" for any part — even tiny components (buttons, keys,
  knobs) must have a physically plausible positive mass (e.g., use density * volume, or a
  small minimum such as "0.001" kg if needed).

Use the estimated whole-object "dimensions" and each part's "dimensions" when reasoning about forces, lever arms, and motion time.

Joint-type conditional fields (use input "parent_joint_type"):

1) parent_joint_type == "fixed"
- Do NOT output "has_damping_ratio", "Force_range", "time_range", or "damping_ratio_range"
- Output:
  - "Damping_D": 0.0
  - "Stiffness_K": 0.0

For movable joints ("revolute", "continuous", "prismatic"), FIRST decide whether the parent joint
is a spring-back / elastic joint (e.g., spring hinge, self-closing door, reset drawer slide,
elastic support). Use images, part label, object category, and real-world function — NOT pose
or apparent image size alone.

All movable joints MUST output:
- "has_damping_ratio": true or false

All "revolute" and "continuous" parts MUST output "arm_y" (meters), regardless of
has_damping_ratio. This is mandatory for every revolute/continuous part — never omit it.

If has_damping_ratio == true (elastic joint), MUST output "damping_ratio_range": [1.0, 1.2]
exactly — for revolute, continuous, AND prismatic. Never omit damping_ratio_range when
has_damping_ratio is true.

2A) parent_joint_type == "revolute" AND has_damping_ratio == false  (non-elastic)
- Output:
  - "Force_range": [min_force, max_force]   # N, uniform motion through full travel
  - "time_range": [min_time, max_time]       # seconds, uniform motion through full travel
    Use parent_joint_limit: joint_travel = parent_joint_limit["upper"] - parent_joint_limit["lower"] (radians).
    Estimate time_range for uniform motion over joint_travel (full stroke from lower to upper).
  - "arm_y": lever arm in meters (distance from applied force point to rotation axis).
    Estimate arm_y from this part's final "dimensions" ("Lp*Wp*Hp" in meters).
    arm_y must be physically consistent with Lp, Wp, Hp and must not exceed the part's scale.
- Do NOT output "damping_ratio_range"

2B) parent_joint_type == "revolute" AND has_damping_ratio == true  (elastic / spring-back)
- Output:
  - "Force_range": [min_force, max_force]   # N, estimate force needed to overcome spring stiffness
  - "damping_ratio_range": [1.0, 1.2]       # fixed; always output exactly this range
  - "arm_y": lever arm in meters (same rules as 2A)
- Do NOT output "time_range"

3A) parent_joint_type == "continuous" AND has_damping_ratio == false  (non-elastic)
- Output:
  - "Force_range": [min_force, max_force]   # estimate for one full 2*pi rotation
  - "time_range": [min_time, max_time]       # estimate for one full 2*pi rotation
  - "arm_y": lever arm in meters (same rules as revolute)
- Do NOT output "damping_ratio_range"

3B) parent_joint_type == "continuous" AND has_damping_ratio == true  (elastic / spring-back)
- Output:
  - "Force_range": [min_force, max_force]   # estimate for one full 2*pi rotation against spring
  - "damping_ratio_range": [1.0, 1.2]       # fixed; always output exactly this range
  - "arm_y": lever arm in meters (same rules as revolute)
- Do NOT output "time_range"

4A) parent_joint_type == "prismatic" AND has_damping_ratio == false  (non-elastic)
- Output:
  - "Force_range": [min_force, max_force]
  - "time_range": [min_time, max_time]
    Use parent_joint_limit: joint_travel = parent_joint_limit["upper"] - parent_joint_limit["lower"] (meters).
    Estimate time_range for uniform motion over joint_travel (full stroke from lower to upper).
- Do NOT output "arm_y" or "damping_ratio_range"

4B) parent_joint_type == "prismatic" AND has_damping_ratio == true  (elastic / spring-back)
- Output:
  - "Force_range": [min_force, max_force]   # estimate force needed to overcome spring stiffness
  - "damping_ratio_range": [1.0, 1.2]       # fixed; always output exactly this range
- Do NOT output "time_range" or "arm_y"

Force/time estimation guidance (non-elastic only, has_damping_ratio == false):
- Ranges must be physically plausible for a real {semantic_name}.
- Interpret ranges as what is needed for uniform motion over the full joint travel.
- For "revolute" and "prismatic", full joint travel MUST be computed from input
  parent_joint_limit as: parent_joint_limit["upper"] - parent_joint_limit["lower"].
- For "continuous", assume travel = 2*pi for force/time estimation.
- Consider part function, semantic label, parent joint type, whole dimensions, and part dimensions.
- For "revolute" and "continuous", arm_y must be derived from the same part's final "dimensions",
  not from whole-object dimensions alone.

Elastic-joint force guidance (has_damping_ratio == true):
- Estimate Force_range from spring stiffness behavior: force needed to move the part against
  its restoring spring over the relevant travel (revolute/prismatic: parent_joint_limit travel;
  continuous: one full 2*pi rotation).
- Always output damping_ratio_range exactly as [1.0, 1.2]; do NOT estimate or change it.

========================
FINAL OUTPUT FORMAT (STRICT)
========================

Return exactly:

{{
  "overall_description": ["...", "...", "..."],
  "dimensions": "L*W*H",
  "scale_c": <float>,
  "volume": <float>,
  "placement": ["OnFloor"],
  "parts": [
    {{
      "label": "...",
      "name": "...",
      "dimensions": "Lp*Wp*Hp",
      "material": ["...", "..."],
      "density": "... kg/m^3",
      "mass": "...",
      ... joint-conditional fields ...
    }}
  ]
}}

Hard constraints:
1) Output ONLY the JSON dict (no extra text).
2) Stay consistent with the provided images; avoid hallucinations.
3) Follow the schema exactly.
4) Include ALL parts, in the same order as provided.
5) Do NOT echo input-only fields (e.g., "normalized_dimensions", "parent_link", "parent_joint_type", "parent_joint_limit") in the output unless explicitly required above.
   Movable joints MUST output "has_damping_ratio". Fixed joints MUST NOT output "has_damping_ratio".
   If has_damping_ratio is false, do NOT output "damping_ratio_range". If true, do NOT output "time_range".
6) The multi-view images are scale-normalized for rendering: how large the object appears in the images does NOT represent its real-world physical size. Do NOT infer whole/part dimensions, volume, mass, forces, arm lengths, or motion timing from apparent image size alone. Use real-world knowledge of "{semantic_name}", the provided whole/part normalized mesh bbox dimensions, and the Step A–B conversion rules to determine physical scale.
7) Object pose/orientation in the images is NOT fixed: the object may be tilted, rotated, or lying on its side rather than in a canonical upright pose. Do NOT treat the viewing pose as the object's functional upright orientation. Infer category, part roles, articulation, and real-world dimensions from semantic structure and provided bbox data; minimize the influence of arbitrary camera/object orientation on your annotations.
8) Every part "mass" written to JSON MUST be > 0 (no zero after decimal rounding). Re-check all parts before final output.
9) Every "revolute" and "continuous" part MUST include "arm_y". Missing arm_y is invalid.
10) Every part with has_damping_ratio == true MUST include "damping_ratio_range": [1.0, 1.2]. Missing damping_ratio_range when has_damping_ratio is true is invalid.
11) "placement" MUST be a list of 1–2 strings, each from {{OnFloor, OnObject, OnWall, OnCeiling, OnTable}} only. Never output 0 or more than 2 placements.
""".strip()

GPT_ANNO_FILENAME = "gpt_anno.json"
GPT_PHYS_FILENAME = "gpt_phys.json"
MULTIVIEW_DIRNAME = "multiview"

_log_lock = threading.Lock()


def setup_file_logger(log_path: str) -> logging.Logger:
    log_dir = os.path.dirname(os.path.abspath(log_path))
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("annotate_private_data")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def log_safe(logger: logging.Logger, msg: str) -> None:
    with _log_lock:
        logger.info(msg)


def find_object_dirs(root_path: str) -> list[str]:
    root_path = os.path.abspath(root_path)
    if not os.path.isdir(root_path):
        raise FileNotFoundError(f"Root path is not a directory: {root_path}")

    object_dirs = []
    for dirpath, _dirnames, filenames in os.walk(root_path):
        if GPT_ANNO_FILENAME in filenames:
            object_dirs.append(dirpath)
    object_dirs.sort()
    return object_dirs


def _require_key(data: dict, key: str, context: str) -> None:
    if key not in data:
        raise KeyError(f"Missing required key {key!r} in {context}")


def build_prompt_from_gpt_anno(gpt_anno: dict, num_images: int) -> str:
    _require_key(gpt_anno, "category", "gpt_anno.json")
    _require_key(gpt_anno, "parts", "gpt_anno.json")
    _require_key(gpt_anno, "normalized_dim", "gpt_anno.json")

    parts = gpt_anno["parts"]
    if not isinstance(parts, list) or len(parts) == 0:
        raise ValueError("gpt_anno.json 'parts' must be a non-empty list")

    part_entries = []
    required_part_keys = (
        "name",
        "label",
        "parent_link",
        "parent_joint_type",
        "normalized_dim",
        "parent_joint_limit",
    )
    for i, part in enumerate(parts):
        if not isinstance(part, dict):
            raise ValueError(f"parts[{i}] must be a dict")
        for k in required_part_keys:
            if k not in part:
                raise KeyError(f"Missing required key {k!r} in parts[{i}]")
        joint_type = part["parent_joint_type"]
        joint_limit = part["parent_joint_limit"]
        if joint_type in ("revolute", "prismatic"):
            if not isinstance(joint_limit, dict):
                raise ValueError(f"parts[{i}].parent_joint_limit must be a dict")
            if "lower" not in joint_limit or "upper" not in joint_limit:
                raise KeyError(
                    f"parts[{i}].parent_joint_limit must contain 'lower' and 'upper' "
                    f"for {joint_type!r} joints"
                )
        part_entries.append(
            {
                "name": part["name"],
                "label": part["label"],
                "parent_link": part["parent_link"],
                "parent_joint_type": joint_type,
                "normalized_dimensions": part["normalized_dim"],
                "parent_joint_limit": joint_limit,
            }
        )

    return ARTICULATED_OBJECT_ANNOTATION_PROMPT.format(
        semantic_name=gpt_anno["category"],
        num_parts=len(parts),
        parts_kinematics_json=json.dumps(part_entries, ensure_ascii=False, indent=2),
        num_images=num_images,
        whole_normalized_dimensions=gpt_anno["normalized_dim"],
    )


def resolve_multiview_image_path(multiview_dir: str, idx: int) -> str:
    exact = os.path.join(multiview_dir, f"{idx:05d}_RGB.png")
    if os.path.isfile(exact):
        return exact

    pattern = f"{idx:05d}_RGB"
    matches = [
        os.path.join(multiview_dir, fn)
        for fn in os.listdir(multiview_dir)
        if pattern in fn and fn.lower().endswith(".png")
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        matches.sort()
        return matches[0]
    raise FileNotFoundError(
        f"Missing multiview PNG for index {idx} (expected *{pattern}*.png) under {multiview_dir}"
    )


def load_multiview_images(
    object_dir: str,
    image_nums: int,
    image_encode_size: int,
    rgba_background: str,
) -> list[str]:
    multiview_dir = os.path.join(object_dir, MULTIVIEW_DIRNAME)
    if not os.path.isdir(multiview_dir):
        raise FileNotFoundError(f"Missing multiview directory: {multiview_dir}")

    images = []
    for idx in range(image_nums):
        image_path = resolve_multiview_image_path(multiview_dir, idx)
        images.append(encode_image(image_path, image_encode_size, rgba_background))
    return images


def color_intent(img: Image.Image) -> int:
    img_array = np.array(img)
    alpha_channel = img_array[:, :, 3]
    opaque_mask = alpha_channel > 0
    rgb_values = img_array[opaque_mask][:, :3]
    if len(rgb_values) == 0:
        return 1
    average_rgb = np.mean(rgb_values, axis=0)
    is_almost_white = np.all(average_rgb > 150)
    is_almost_black = np.all(average_rgb < 60)
    if is_almost_white:
        return 0
    if is_almost_black:
        return 1
    return 1


def encode_image(image_path: str, image_encode_size: int, rgba_background: str) -> str:
    new_size = (image_encode_size, image_encode_size)
    rgba_bg_fixed = {
        "black": (0, 0, 0),
        "white": (255, 255, 255),
        "gray": (127, 127, 127),
    }
    with Image.open(image_path) as img:
        img.load()
        if img.mode == "RGBA":
            if rgba_background == "auto":
                cflag = color_intent(img)
                bg_rgb = (0, 0, 0) if cflag == 0 else (255, 255, 255)
            else:
                bg_rgb = rgba_bg_fixed[rgba_background]
            background = Image.new("RGB", img.size, bg_rgb)
            img_rgba = img.convert("RGBA")
            new_image = Image.alpha_composite(background.convert("RGBA"), img_rgba)
            img = new_image.convert("RGB")
        elif img.mode != "RGB":
            img = img.convert("RGB")

        img_resized = img.resize(new_size, Image.LANCZOS)
        buffered = BytesIO()
        img_resized.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")


def _get_cached_prompt_tokens(usage) -> int:
    if usage is None:
        return 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None:
        return 0
    if isinstance(details, dict):
        return int(details.get("cached_tokens", 0) or 0)
    return int(getattr(details, "cached_tokens", 0) or 0)


def usage_estimated_usd(usage, pricing: dict) -> tuple[int, int, int, float]:
    if usage is None:
        return (0, 0, 0, 0.0)

    pt = int(getattr(usage, "prompt_tokens", 0) or 0)
    ct = int(getattr(usage, "completion_tokens", 0) or 0)
    cached_pt = min(_get_cached_prompt_tokens(usage), pt)
    non_cached_pt = pt - cached_pt

    in_rate = float(pricing.get("input_dollars_per_million_tokens", 0.0) or 0.0)
    out_rate = float(pricing.get("output_dollars_per_million_tokens", 0.0) or 0.0)
    cached_in_rate = float(pricing.get("cached_input_dollars_per_million_tokens", 0.0) or 0.0)

    usd = 0.0
    usd += (non_cached_pt / 1_000_000.0) * in_rate
    usd += (cached_pt / 1_000_000.0) * cached_in_rate
    usd += (ct / 1_000_000.0) * out_rate
    return (pt, cached_pt, ct, usd)


def extract_json_dict(raw_content: str) -> dict:
    json_start = raw_content.find("{")
    json_end = raw_content.rfind("}")
    if json_start == -1 or json_end == -1 or json_end <= json_start:
        raise ValueError("Model output does not contain a JSON object")
    json_text = raw_content[json_start : json_end + 1]
    data = json.loads(json_text)
    if not isinstance(data, dict):
        raise ValueError("Model output JSON root must be a dict")
    return data


def chat_with_images(
    prompt: str,
    base64_image_list: list[str],
    model_name: str,
    timeout: int = 300,
) -> tuple[str, int, int, int, float]:
    if client is None:
        raise RuntimeError(
            "API client is not initialized; configure the API key environment variable"
        )
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}]
            + [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
                for b64 in base64_image_list
            ],
        }
    ]
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        timeout=timeout,
        extra_body={"thinking": {"type": "disabled"}},
    )
    usage = getattr(response, "usage", None)
    pt, cached_pt, ct, usd = usage_estimated_usd(usage, _CURRENT_PRICING)
    content = response.choices[0].message.content
    return content, pt, cached_pt, ct, usd


_CURRENT_PRICING: dict = {}


def process_one_object(object_dir: str, args, logger: logging.Logger) -> dict:
    object_dir = os.path.abspath(object_dir)
    gpt_anno_path = os.path.join(object_dir, GPT_ANNO_FILENAME)
    gpt_phys_path = os.path.join(object_dir, GPT_PHYS_FILENAME)

    result = {
        "object_dir": object_dir,
        "status": "unknown",
        "reason": "",
        "usd": 0.0,
        "prompt_tokens": 0,
        "cached_prompt_tokens": 0,
        "completion_tokens": 0,
    }

    if os.path.isfile(gpt_phys_path) and not args.override:
        result["status"] = "skipped_exists"
        result["reason"] = f"{GPT_PHYS_FILENAME} already exists"
        log_safe(logger, f"[SKIP_EXISTS] {object_dir} | {result['reason']}")
        return result

    try:
        with open(gpt_anno_path, "r", encoding="utf-8") as f:
            gpt_anno = json.load(f)
        if not isinstance(gpt_anno, dict):
            raise ValueError(f"{GPT_ANNO_FILENAME} root must be a dict")

        prompt = build_prompt_from_gpt_anno(gpt_anno, args.image_nums)
        images = load_multiview_images(
            object_dir,
            args.image_nums,
            args.image_encode_size,
            args.rgba_background,
        )

        raw_content, pt, cached_pt, ct, usd = chat_with_images(
            prompt=prompt,
            base64_image_list=images,
            model_name=args.model_name,
            timeout=args.api_timeout,
        )
        result["prompt_tokens"] = pt
        result["cached_prompt_tokens"] = cached_pt
        result["completion_tokens"] = ct
        result["usd"] = usd

        payload = extract_json_dict(raw_content)
        with open(gpt_phys_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        result["status"] = "success"
        log_safe(
            logger,
            f"[SUCCESS] {object_dir} | usd=${usd:.6f} | "
            f"tokens prompt={pt} (cached={cached_pt}) completion={ct}",
        )
        return result

    except Exception as e:
        result["status"] = "failed"
        result["reason"] = f"{type(e).__name__}: {e}"
        log_safe(logger, f"[FAILED] {object_dir} | {result['reason']}")
        if args.log_traceback:
            log_safe(logger, traceback.format_exc())
        return result


def resolve_model_pricing(model_name: str) -> dict:
    for entry in MODEL_CATALOG:
        if entry["model_name"] == model_name:
            return {
                "input_dollars_per_million_tokens": float(
                    entry.get("input_dollars_per_million_tokens", 0.0) or 0.0
                ),
                "output_dollars_per_million_tokens": float(
                    entry.get("output_dollars_per_million_tokens", 0.0) or 0.0
                ),
                "cached_input_dollars_per_million_tokens": float(
                    entry.get("cached_input_dollars_per_million_tokens", 0.0) or 0.0
                ),
            }
    available = [e["model_name"] for e in MODEL_CATALOG]
    raise ValueError(
        f"Unknown model_name {model_name!r}. Add to MODEL_CATALOG or pick: {available}"
    )


def write_summary(logger: logging.Logger, results: list[dict], started_at: str) -> None:
    success = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] == "failed"]
    skipped = [r for r in results if r["status"] == "skipped_exists"]

    total_usd = sum(r["usd"] for r in success)

    log_safe(logger, "=" * 72)
    log_safe(logger, f"Run started at: {started_at}")
    log_safe(logger, f"Total discovered objects: {len(results)}")
    log_safe(logger, f"Success: {len(success)}")
    log_safe(logger, f"Failed: {len(failed)}")
    log_safe(logger, f"Skipped (already exists): {len(skipped)}")
    log_safe(logger, f"Total cost (successful only): ${total_usd:.6f}")
    log_safe(logger, "-" * 72)

    for r in success:
        log_safe(
            logger,
            f"  [SUCCESS] {r['object_dir']} | ${r['usd']:.6f} | "
            f"tokens={r['prompt_tokens']}+{r['completion_tokens']}",
        )

    for r in skipped:
        log_safe(logger, f"  [SKIP_EXISTS] {r['object_dir']} | {r['reason']}")

    for r in failed:
        log_safe(logger, f"  [FAILED] {r['object_dir']} | {r['reason']}")

    log_safe(logger, "=" * 72)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Annotate articulated objects (gpt_anno.json -> gpt_phys.json)."
    )
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="Root directory to recursively search for gpt_anno.json folders.",
    )
    parser.add_argument(
        "--image_nums",
        type=int,
        required=True,
        help="Number of multiview images: 00000_RGB.png .. {image_nums-1:05d}_RGB.png",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="kimi-k2.5",
        help="Model name in MODEL_CATALOG.",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=DEFAULT_BASE_URL,
        help="OpenAI-compatible API URL (default: VLM_BASE_URL).",
    )
    parser.add_argument(
        "--api_key_env",
        type=str,
        default="VLM_API_KEY",
        help="Environment-variable name containing the API credential.",
    )
    parser.add_argument(
        "--image_encode_size",
        type=int,
        choices=[256, 512],
        default=256,
        help="Square side length for images sent to the API.",
    )
    parser.add_argument(
        "--rgba_background",
        type=str,
        choices=["auto", "black", "white", "gray"],
        default="auto",
        help="Background compositing for RGBA multiview images.",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=8,
        help="Parallel workers for object-level annotation.",
    )
    parser.add_argument(
        "--log_path",
        type=str,
        required=True,
        help="Log file path.",
    )
    parser.add_argument(
        "--api_timeout",
        type=int,
        default=300,
        help="API request timeout in seconds.",
    )
    parser.add_argument(
        "--log_traceback",
        action="store_true",
        help="Log full traceback for failed objects.",
    )
    parser.add_argument(
        "--override",
        action="store_true",
        default=False,
        help="Overwrite existing gpt_phys.json. Default: skip objects already annotated.",
    )
    return parser.parse_args()


def main():
    global _CURRENT_PRICING, client

    args = parse_args()
    started_at = datetime.now().isoformat(timespec="seconds")
    logger = setup_file_logger(args.log_path)

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        log_safe(logger, f"Missing API credential: set environment variable {args.api_key_env}")
        return 2
    if not args.base_url:
        log_safe(logger, "Missing API base URL: set VLM_BASE_URL or pass --base_url")
        return 2
    client = OpenAI(base_url=args.base_url, api_key=api_key)

    _CURRENT_PRICING = resolve_model_pricing(args.model_name)

    log_safe(logger, f"Root path: {os.path.abspath(args.path)}")
    log_safe(logger, f"Model: {args.model_name}")
    log_safe(logger, f"image_nums={args.image_nums}, image_encode_size={args.image_encode_size}")
    log_safe(logger, f"max_workers={args.max_workers}")
    log_safe(logger, f"override={args.override}")

    object_dirs = find_object_dirs(args.path)
    log_safe(logger, f"Found {len(object_dirs)} directories with {GPT_ANNO_FILENAME}")

    if len(object_dirs) == 0:
        write_summary(logger, [], started_at)
        return 0

    results: list[dict] = []
    max_workers = max(1, int(args.max_workers))

    if max_workers == 1:
        for object_dir in tqdm(object_dirs, desc="annotate"):
            results.append(process_one_object(object_dir, args, logger))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_one_object, object_dir, args, logger): object_dir
                for object_dir in object_dirs
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="annotate"):
                results.append(future.result())

    write_summary(logger, results, started_at)
    return 1 if any(result["status"] == "failed" for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
