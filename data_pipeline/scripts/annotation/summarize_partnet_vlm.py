#!/usr/bin/env python3
"""Validate and compare pure-VLM PartNet annotations with refined references."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import annotate_partnet_simready as annotator


def describe(values: list[float | None]) -> dict:
    clean = sorted(value for value in values if value is not None and math.isfinite(value))
    if not clean:
        return {"count": 0, "mean": None, "median": None, "p90": None}
    p90_index = min(len(clean) - 1, math.ceil(0.9 * len(clean)) - 1)
    return {
        "count": len(clean),
        "mean": statistics.fmean(clean),
        "median": statistics.median(clean),
        "p90": clean[p90_index],
    }


def ratio(hits: int, total: int) -> dict:
    return {"hits": hits, "total": total, "rate": hits / total if total else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    assets = annotator.discover_assets(args.dataset_root.resolve(), None, None)
    categories = Counter()
    missing: list[str] = []
    invalid: list[dict] = []
    part_count = meshful_count = meshless_count = 0
    placement_exact = placement_overlap = 0
    material_hits = material_total = 0
    force_hits = force_total = 0
    time_hits = time_total = 0
    damping_ratio_parts = movable_parts = 0
    whole_dim_errors: list[float | None] = []
    scale_errors: list[float | None] = []
    volume_errors: list[float | None] = []
    part_dim_errors: list[float | None] = []
    mass_errors: list[float | None] = []

    for asset in assets:
        key = f"{asset.parent.name}/{asset.name}"
        output_path = args.output_root / asset.parent.name / asset.name / annotator.OUTPUT_FILENAME
        if not output_path.is_file():
            missing.append(key)
            continue
        try:
            refined = annotator.load_refined_annotation(asset)
            safe_input = annotator.sanitized_structural_input(refined)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            annotator.validate_payload(payload, safe_input)
            comparison = annotator.compare_with_refined(payload, refined)
        except Exception as exc:
            invalid.append({"asset": key, "error": f"{type(exc).__name__}: {exc}"})
            continue

        categories[asset.parent.name] += 1
        part_count += len(payload["parts"])
        if comparison["whole"]["placement_exact"]:
            placement_exact += 1
        if set(payload["placement"]) & set(refined.get("placement", [])):
            placement_overlap += 1
        whole_dim_errors.extend(comparison["whole"]["dimension_relative_errors"])
        scale_errors.append(comparison["whole"]["scale_c_relative_error"])
        volume_errors.append(comparison["whole"]["volume_relative_error"])

        for payload_part, row in zip(payload["parts"], comparison["parts"]):
            if row["meshless"]:
                meshless_count += 1
            else:
                meshful_count += 1
                material_total += 1
                material_hits += int(row["material_overlap"])
                part_dim_errors.extend(row["dimension_relative_errors"])
                mass_errors.append(row["mass_relative_error"])
            if "has_damping_ratio" in payload_part:
                movable_parts += 1
                damping_ratio_parts += int(payload_part["has_damping_ratio"])
            force_key = "refined_Force_inside_predicted_range"
            if force_key in row:
                force_total += 1
                force_hits += int(row[force_key])
            time_key = "refined_time_inside_predicted_range"
            if time_key in row:
                time_total += 1
                time_hits += int(row[time_key])

    valid_assets = sum(categories.values())
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": args.dataset_root.name,
        "output_root": args.output_root.name,
        "coverage": {
            "assets_total": len(assets),
            "assets_valid": valid_assets,
            "assets_missing": missing,
            "assets_invalid": invalid,
            "categories": dict(sorted(categories.items())),
            "parts_total": part_count,
            "parts_meshful": meshful_count,
            "parts_meshless": meshless_count,
        },
        "comparison": {
            "placement_exact": ratio(placement_exact, valid_assets),
            "placement_any_overlap": ratio(placement_overlap, valid_assets),
            "material_overlap": ratio(material_hits, material_total),
            "refined_force_inside_predicted_range": ratio(force_hits, force_total),
            "refined_time_inside_predicted_range": ratio(time_hits, time_total),
            "predicted_damping_ratio_parts": ratio(damping_ratio_parts, movable_parts),
            "whole_dimension_relative_error": describe(whole_dim_errors),
            "scale_c_relative_error": describe(scale_errors),
            "volume_relative_error": describe(volume_errors),
            "part_dimension_relative_error": describe(part_dim_errors),
            "mass_relative_error": describe(mass_errors),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if not missing and not invalid else 1


if __name__ == "__main__":
    raise SystemExit(main())
