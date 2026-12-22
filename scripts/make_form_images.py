#!/usr/bin/env python3
"""Render form-ready question images from the blind-survey outputs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import run_all as core


def _load_notes(metadata_path: Path) -> dict[str, str]:
    if not metadata_path.exists():
        return {}
    rows = core.load_metadata(metadata_path)
    return {Path(row.get("filename", "")).stem: (row.get("notes") or "").strip() for row in rows}


def _white_masked_input(image: Any, mask: Any) -> Any:
    """Show the hole as white, matching the reference Google Form layout."""
    out = np.asarray(image, dtype=np.uint8).copy()
    out[core.binarize_mask(mask) == core.MASK_HOLE_VALUE] = 255
    return out


def build_form_images(
    root: Path | str = ROOT_DIR, output_dir: Path | str | None = None
) -> list[dict[str, Any]]:
    root = Path(root)
    survey_dir = root / "outputs" / "survey"
    blind_key_path = survey_dir / "blind_key.json"
    if not blind_key_path.exists():
        raise FileNotFoundError(
            f"Blind survey key not found: {blind_key_path}. Generate the survey kit with "
            "survey.ipynb after predictions from Telea, LaMa, and SD Inpainting exist."
        )
    key = json.loads(blind_key_path.read_text(encoding="utf-8"))
    cases = key.get("cases", {})
    if not cases:
        raise ValueError(f"No cases found in {blind_key_path}.")

    output_dir = Path(output_dir) if output_dir else survey_dir / "google_form"
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("question_*.png"):
        old.unlink()

    notes = _load_notes(root / "data" / "metadata.csv")
    processed_dir = root / "data" / "processed"
    masks_dir = root / "data" / "masks"
    predictions_dir = root / "outputs" / "predictions"
    labels = ("A", "B", "C")
    manifest: list[dict[str, Any]] = []

    for number, (case_id, info) in enumerate(sorted(cases.items()), start=1):
        stem = str(info.get("stem", "")).strip()
        pct = int(info.get("mask_pct", 0))
        mapping = info.get("mapping", {})
        missing = [label for label in labels if label not in mapping]
        if not stem or missing:
            raise ValueError(f"Invalid blind_key case {case_id}: stem={stem!r}, mapping={mapping!r}.")

        gt_path = processed_dir / f"{stem}.png"
        mask_path = masks_dir / f"{stem}_mask_{pct}.png"
        if not gt_path.exists():
            raise FileNotFoundError(f"Processed image not found: {gt_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        gt = core.load_rgb(gt_path)
        mask = core.load_mask(mask_path)
        if mask.shape[:2] != gt.shape[:2]:
            mask = core.resize_mask_nearest(mask, gt.shape[1], gt.shape[0])

        panels: list[tuple[str, Any]] = [
            ("Masked Input\n(Hole = Mask)", _white_masked_input(gt, mask))
        ]
        for label in labels:
            method = mapping[label]
            pred_path = predictions_dir / str(method) / f"{stem}_r{pct}.png"
            if not pred_path.exists():
                raise FileNotFoundError(f"Prediction not found for option {label}: {pred_path}")
            pred = core.load_rgb(pred_path)
            if pred.shape != gt.shape:
                raise ValueError(f"Prediction size {pred.shape} != image size {gt.shape}: {pred_path}")
            panels.append((f"Option {label}\n(Inpainted Result)", pred))

        label_text = notes.get(stem) or stem
        caption = (
            f"Question {number} ({label_text}, Mask {pct}%) — "
            "Choose the most realistic result (Option A / B / C)"
        )
        image_path = output_dir / f"question_{number:02d}.png"
        core.save_comparison_grid(panels, image_path, title=caption)
        manifest.append({
            "question_no": number,
            "case_id": case_id,
            "stem": stem,
            "mask_pct": pct,
            "caption_label": label_text,
            "image_path": str(image_path),
        })

    manifest_path = output_dir / "form_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question_no", "case_id", "stem", "mask_pct", "caption_label", "image_path"],
        )
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Created {len(manifest)} form images in {output_dir}")
    print(f"Manifest: {manifest_path}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render form-ready survey images from blind_key.json and predictions."
    )
    parser.add_argument("--root", default=str(ROOT_DIR), help="Project root containing data/ and outputs/.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output folder (default: <root>/outputs/survey/google_form).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        build_form_images(root=args.root, output_dir=args.output_dir)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
