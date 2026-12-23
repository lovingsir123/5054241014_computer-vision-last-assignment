#!/usr/bin/env python3
"""Self-contained image inpainting experiment pipeline."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:
    pass

ROOT_DIR = Path(__file__).resolve().parent
logger = logging.getLogger("inpainting")

# Reproducibility and experimental variation.
SEED = 42

# Square masks covering 10%, 25%, and 40% of the total image area.
MASK_RATIOS: tuple[float, ...] = (0.10, 0.25, 0.40)
MASK_PERCENTAGES: tuple[int, ...] = (10, 25, 40)

# Project paths.
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MASKS_DIR = DATA_DIR / "masks"
METADATA_PATH = DATA_DIR / "metadata.csv"
METADATA_TEMPLATE_PATH = DATA_DIR / "metadata_template.csv"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
GRIDS_DIR = FIGURES_DIR / "grids"
ZOOMS_DIR = FIGURES_DIR / "zooms"
FAILURE_DIR = FIGURES_DIR / "failure_candidates"
ABLATION_DIR = OUTPUTS_DIR / "ablation"
WEIGHTS_DIR = ROOT_DIR / "weights"
LAMA_WEIGHTS_PATH = WEIGHTS_DIR / "big-lama.pt"
SD_LOCAL_DIR = WEIGHTS_DIR / "sd-inpainting"

# Data, mask, and inpainting defaults.
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic"}
MAX_SIDE = 768
ROUND_MULTIPLE = 8
MASK_HOLE_VALUE = 255
MASK_KEEP_VALUE = 0
DEFAULT_TELEA_RADIUS = 5
LAMA_PAD_MULTIPLE = 8
DEFAULT_SD_PROMPT = (
    "photograph of a natural seamless background scene, consistent lighting "
    "and texture, high quality"
)
DEFAULT_SD_NEGATIVE_PROMPT = (
    "blurry, distorted, artifacts, watermark, text, oversaturated, low quality"
)
SD_MODEL_ID = os.environ.get(
    "SD_INPAINT_MODEL_ID", "stable-diffusion-v1-5/stable-diffusion-inpainting"
)
SD_RESOLUTION = 512
SD_DEFAULT_STEPS = 25
SD_DEFAULT_GUIDANCE = 7.5
SD_DEFAULT_STRENGTH = 1.0
LPIPS_BACKBONE = "alex"

METHODS: tuple[str, ...] = ("telea", "lama", "sd")
METHOD_LABELS: dict[str, str] = {
    "telea": "Telea",
    "lama": "LaMa",
    "sd": "SD Inpainting",
}
METRIC_COLUMNS: tuple[str, ...] = (
    "psnr_full",
    "psnr_mask",
    "ssim_full",
    "ssim_mask",
    "lpips_full",
    "lpips_mask",
)

METADATA_COLUMNS: tuple[str, ...] = (
    "filename",
    "is_external",
    "exif_present",
    "camera_model",
    "date_taken",
    "width",
    "height",
    "tag_textured",
    "tag_cuts_structure",
    "mask_anchor",
    "mask_cx_norm",
    "mask_cy_norm",
    "sd_prompt",
    "notes",
)
DEFAULT_MASK_ANCHOR = "center"
DEFAULT_SD_PROMPT_METADATA = DEFAULT_SD_PROMPT
DEFAULT_ANCHOR_CHOICES = (
    "center",
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
    "random_seeded",
    "custom",
)

def ensure_dirs() -> None:
    """Create working directories without touching data/raw/."""
    for path in (
        RAW_DIR, PROCESSED_DIR, MASKS_DIR,
        PREDICTIONS_DIR, TABLES_DIR, GRIDS_DIR, ZOOMS_DIR, FAILURE_DIR,
        ABLATION_DIR, WEIGHTS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)

def set_global_seed(seed: int = SEED) -> None:
    """Fix random, NumPy, and PyTorch seeds."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

def make_torch_generator(device: Any = "cpu", seed: int = SEED) -> Any:
    """Create a deterministic torch.Generator for diffusion sampling."""
    import torch

    device_type = getattr(device, "type", str(device))
    generator = torch.Generator(device="cuda" if device_type == "cuda" else "cpu")
    generator.manual_seed(int(seed))
    return generator

def detect_device() -> str:
    """Select cuda -> mps -> cpu."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"

def _select_device(device: Any | None = None) -> Any:
    import torch

    return torch.device(detect_device() if device is None else device)

def is_supported_image(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS

def is_external(path: Path) -> bool:
    return path.stem.lower().startswith("ext_")

def _list_image_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    files = (
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and is_supported_image(p)
    )
    return sorted(files, key=lambda p: p.name.lower())

def discover_raw_files(raw_dir: Path | str = RAW_DIR) -> dict[str, Any]:
    """List supported photos in data/raw/."""
    all_files = _list_image_files(Path(raw_dir))
    return {"all_files": all_files, "primary_files": all_files}

def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore").strip("\x00 ").strip()
    if isinstance(value, (tuple, list)):
        return " ".join(_to_text(v) for v in value).strip()
    return str(value).strip("\x00 ").strip()

def inspect_image(path: Path | str) -> dict[str, Any]:
    """Read EXIF metadata and orientation-aware dimensions without modifying the file."""
    path = Path(path)
    info: dict[str, Any] = {
        "filename": path.name, "width": 0, "height": 0, "exif_present": False,
        "camera_make": "", "camera_model": "", "date_taken": "",
        "orientation": 1, "file_size_bytes": path.stat().st_size if path.exists() else 0,
    }
    if not path.exists():
        return info
    try:
        with Image.open(path) as im:
            width, height = im.size
            exif = im.getexif()
            make = _to_text(exif.get(271))
            model = _to_text(exif.get(272))
            orientation = int(exif.get(274, 1) or 1)
            date_taken = _to_text(exif.get(36867) or exif.get(306))
            if not date_taken:
                try:
                    date_taken = _to_text(exif.get_ifd(0x8769).get(36867))
                except Exception:
                    pass
            if orientation in (5, 6, 7, 8):
                width, height = height, width
            camera_model = " ".join(part for part in (make, model) if part).strip()
            info.update({
                "width": int(width), "height": int(height),
                "exif_present": bool(camera_model or date_taken or orientation != 1),
                "camera_make": make, "camera_model": camera_model,
                "date_taken": date_taken, "orientation": orientation,
            })
    except Exception as exc:
        logger.warning("Failed to read EXIF for %s: %s", path.name, exc)
    return info

def parse_bool(value: Any) -> bool:
    return value if isinstance(value, bool) else str(value).strip().lower() in {"1", "true", "yes", "y"}

def write_metadata_template(path: Path | str = METADATA_TEMPLATE_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(METADATA_COLUMNS))
        writer.writeheader()

def load_metadata(path: Path | str = METADATA_PATH) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return [
            {col: (raw.get(col) or "").strip() for col in METADATA_COLUMNS}
            for raw in csv.DictReader(f)
        ]

def save_metadata(rows: Iterable[dict[str, Any]], path: Path | str = METADATA_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(METADATA_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in METADATA_COLUMNS})

def build_metadata_row(path: Path, raw_dir: Path | str = RAW_DIR) -> dict[str, Any]:
    info = inspect_image(path)
    return {
        "filename": path.name, "is_external": is_external(path),
        "exif_present": bool(info["exif_present"]),
        "camera_model": info["camera_model"], "date_taken": info["date_taken"],
        "width": info["width"], "height": info["height"],
        "tag_textured": False, "tag_cuts_structure": False,
        "mask_anchor": DEFAULT_MASK_ANCHOR, "mask_cx_norm": "", "mask_cy_norm": "",
        "sd_prompt": DEFAULT_SD_PROMPT_METADATA, "notes": "",
    }

def sync_metadata(
    raw_dir: Path | str = RAW_DIR, metadata_path: Path | str = METADATA_PATH
) -> list[dict[str, str]]:
    """Add new files and refresh automatic columns without overwriting manual annotations."""
    write_metadata_template()
    discovered = discover_raw_files(raw_dir)
    primary_files = discovered["primary_files"]
    existing_rows = load_metadata(metadata_path)
    if not primary_files and existing_rows:
        logger.warning("data/raw/ is empty; the existing metadata.csv is kept unchanged.")
        return existing_rows
    existing_by_name = {row["filename"]: row for row in existing_rows}
    auto_columns = {
        "is_external", "exif_present", "camera_model",
        "date_taken", "width", "height",
    }
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in primary_files:
        fresh = build_metadata_row(path, raw_dir=raw_dir)
        old = existing_by_name.get(path.name)
        if old is None:
            rows.append(fresh)
        else:
            merged = dict(old)
            for col in auto_columns:
                merged[col] = fresh[col]
            merged["mask_anchor"] = merged.get("mask_anchor") or DEFAULT_MASK_ANCHOR
            merged["sd_prompt"] = merged.get("sd_prompt") or DEFAULT_SD_PROMPT_METADATA
            rows.append(merged)
        seen.add(path.name)
    rows.extend(old for old in existing_rows if old["filename"] not in seen)
    save_metadata(rows, metadata_path)
    return [{k: str(v) for k, v in row.items()} for row in rows]

def audit_raw_folder(raw_dir: Path | str = RAW_DIR) -> dict[str, Any]:
    """Audit counts, EXIF metadata, and warnings in data/raw/."""
    discovered = discover_raw_files(raw_dir)
    primary = discovered["primary_files"]
    personal = [p for p in primary if not is_external(p)]
    external = [p for p in primary if is_external(p)]
    missing_exif: list[str] = []
    records: list[dict[str, Any]] = []
    for path in primary:
        info = inspect_image(path)
        info.update(is_external=is_external(path))
        records.append(info)
        if not info["exif_present"]:
            missing_exif.append(path.name)
    warnings: list[str] = []
    if not primary:
        warnings.append(
            "data/raw/ is empty. Place original photos (JPG/PNG/HEIC) in data/raw/; "
            "see README.md for filename conventions."
        )
    if missing_exif:
        warnings.append("Photos without EXIF (possibly stripped by a messaging application): " + ", ".join(missing_exif))
    return {
        "raw_dir": str(Path(raw_dir)),
        "total_primary": len(primary), "personal_count": len(personal),
        "external_count": len(external),
        "missing_exif": missing_exif,
        "warnings": warnings, "records": records,
    }

def validate_hard_case_tags(rows: list[dict[str, Any]]) -> list[str]:
    textured = sum(parse_bool(r.get("tag_textured")) for r in rows)
    cuts = sum(parse_bool(r.get("tag_cuts_structure")) for r in rows)
    warnings: list[str] = []
    if textured < 2:
        warnings.append(f"tag_textured currently has {textured}; at least 2 textured photos are recommended.")
    if cuts < 1:
        warnings.append(
            f"tag_cuts_structure currently has {cuts}; at least 1 photo whose mask "
            "cuts across a structure is recommended."
        )
    return warnings

def load_image_rgb(path: Path | str) -> Any:
    """Load an EXIF-oriented uint8 RGB image."""
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8).copy()

def round_to_multiple(value: int, multiple: int = ROUND_MULTIPLE) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)

def target_size(
    width: int, height: int, max_side: int = MAX_SIDE, multiple: int = ROUND_MULTIPLE
) -> tuple[int, int]:
    scale = min(1.0, float(max_side) / float(max(width, height)))
    return (
        round_to_multiple(int(round(width * scale)), multiple),
        round_to_multiple(int(round(height * scale)), multiple),
    )

def preprocess_image(
    src_path: Path | str, processed_dir: Path | str = PROCESSED_DIR, max_side: int = MAX_SIDE
) -> dict[str, Any]:
    """Create an EXIF-transposed lossless PNG whose dimensions are multiples of 8."""
    src_path = Path(src_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / f"{src_path.stem}.png"
    with Image.open(src_path) as im:
        oriented = ImageOps.exif_transpose(im).convert("RGB")
        original_size = oriented.size
        new_w, new_h = target_size(oriented.width, oriented.height, max_side=max_side)
        oriented.resize((new_w, new_h), Image.Resampling.LANCZOS).save(out_path, format="PNG")
    return {
        "filename": src_path.name, "stem": src_path.stem,
        "processed_path": str(out_path),
        "original_width": int(original_size[0]), "original_height": int(original_size[1]),
        "processed_width": int(new_w), "processed_height": int(new_h),
        "resized": (new_w, new_h) != original_size,
    }

def prepare_dataset(
    raw_dir: Path | str = RAW_DIR,
    metadata_path: Path | str = METADATA_PATH,
    processed_dir: Path | str = PROCESSED_DIR,
    max_side: int = MAX_SIDE,
) -> dict[str, Any]:
    """Audit raw data, synchronise metadata, and preprocess all primary photos."""
    ensure_dirs()
    audit = audit_raw_folder(raw_dir)
    rows = sync_metadata(raw_dir, metadata_path)
    tag_warnings = validate_hard_case_tags(rows)
    processed: list[dict[str, Any]] = []
    if audit["total_primary"] > 0:
        for path in discover_raw_files(raw_dir)["primary_files"]:
            processed.append(preprocess_image(path, processed_dir, max_side=max_side))
    else:
        logger.warning(
            "No photos found in %s. Preprocessing is skipped; populate the folder and rerun Section 1.",
            raw_dir,
        )
    return {
        "audit": audit, "metadata": rows, "tag_warnings": tag_warnings,
        "processed": processed, "warnings": audit["warnings"] + tag_warnings,
    }

def get_processed_path(stem: str, processed_dir: Path | str = PROCESSED_DIR) -> Path:
    return Path(processed_dir) / f"{stem}.png"

def square_side_for_ratio(height: int, width: int, ratio: float) -> int:
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive.")
    if not (0.0 < ratio <= 1.0):
        raise ValueError("The mask ratio must lie in the interval (0, 1].")
    side = int(round(math.sqrt(float(ratio) * float(height) * float(width))))
    return max(1, min(side, int(height), int(width)))

def _top_left_from_anchor(
    height: int, width: int, side: int, anchor: str,
    cx_norm: float | None = None, cy_norm: float | None = None,
    rng: Any | None = None,
) -> tuple[int, int]:
    max_x, max_y = width - side, height - side
    anchor = (anchor or DEFAULT_MASK_ANCHOR).lower()
    corners = {
        "top_left": (0, 0), "top_right": (max_x, 0),
        "bottom_left": (0, max_y), "bottom_right": (max_x, max_y),
        "center": (max_x // 2, max_y // 2),
    }
    if anchor in corners:
        return corners[anchor]
    if anchor == "random_seeded":
        rng = rng if rng is not None else np.random.default_rng(SEED)
        return (
            int(rng.integers(0, max_x + 1)) if max_x > 0 else 0,
            int(rng.integers(0, max_y + 1)) if max_y > 0 else 0,
        )
    if anchor == "custom":
        if cx_norm is None or cy_norm is None:
            raise ValueError("anchor='custom' requires mask_cx_norm and mask_cy_norm.")
        x0 = int(round(float(cx_norm) * width - side / 2.0))
        y0 = int(round(float(cy_norm) * height - side / 2.0))
        return (max(0, min(x0, max_x)), max(0, min(y0, max_y)))
    raise ValueError(f"Unknown anchor: {anchor!r}")

def make_square_mask(
    height: int, width: int, ratio: float, anchor: str = DEFAULT_MASK_ANCHOR,
    cx_norm: float | None = None, cy_norm: float | None = None, seed: int = SEED,
) -> Any:
    """Create a uint8 square mask (H, W); 255 = hole, 0 = preserved."""
    side = square_side_for_ratio(height, width, ratio)
    x0, y0 = _top_left_from_anchor(
        height, width, side, anchor, cx_norm=cx_norm, cy_norm=cy_norm,
        rng=np.random.default_rng(int(seed)),
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y0 + side, x0:x0 + side] = MASK_HOLE_VALUE
    return mask

def mask_actual_ratio(mask: Any) -> float:
    arr = np.asarray(mask)
    return float(np.count_nonzero(arr == MASK_HOLE_VALUE)) / float(arr.size) if arr.size else 0.0

def generate_mask_bundle(
    height: int, width: int, stem: str, ratios: Iterable[float] = MASK_RATIOS,
    anchor: str = DEFAULT_MASK_ANCHOR, cx_norm: float | None = None,
    cy_norm: float | None = None, seed: int = SEED,
    mask_dir: Path | str = MASKS_DIR, save: bool = True,
) -> list[dict[str, Any]]:
    """Create and optionally save masks named <stem>_mask_<pct>.png."""
    mask_dir = Path(mask_dir)
    if save:
        mask_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for idx, ratio in enumerate(ratios):
        pct = int(round(float(ratio) * 100))
        mask = make_square_mask(
            height, width, float(ratio), anchor=anchor, cx_norm=cx_norm,
            cy_norm=cy_norm, seed=int(seed) + idx * 101,
        )
        ys, xs = np.where(mask == MASK_HOLE_VALUE)
        x0, y0 = (int(xs.min()), int(ys.min())) if xs.size else (0, 0)
        x1, y1 = (int(xs.max()) + 1, int(ys.max()) + 1) if xs.size else (0, 0)
        path = mask_dir / f"{stem}_mask_{pct}.png"
        if save:
            Image.fromarray(mask, mode="L").save(path)
        actual = mask_actual_ratio(mask)
        records.append({
            "stem": stem, "mask_ratio_target": float(ratio), "mask_pct": pct,
            "actual_ratio": actual, "actual_ratio_pct": actual * 100.0,
            "side_px": int(x1 - x0), "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "anchor": anchor, "mask_path": str(path),
        })
    return records

def invert_mask(mask: Any) -> Any:
    return (255 - np.asarray(mask, dtype=np.uint8)).astype(np.uint8)

def binarize_mask(mask: Any, threshold: int = 127) -> Any:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return np.where(arr > threshold, MASK_HOLE_VALUE, MASK_KEEP_VALUE).astype(np.uint8)

def load_mask(path: Path | str, invert: bool = False) -> Any:
    with Image.open(path) as im:
        mask = binarize_mask(np.asarray(im.convert("L"), dtype=np.uint8))
    return invert_mask(mask) if invert else mask

def resize_mask_nearest(mask: Any, width: int, height: int) -> Any:
    binary = binarize_mask(mask)
    if (width, height) == (binary.shape[1], binary.shape[0]):
        return binary
    resized = Image.fromarray(binary, mode="L").resize((width, height), Image.Resampling.NEAREST)
    return binarize_mask(np.asarray(resized, dtype=np.uint8))

def mask_bbox(
    mask: Any, margin: int = 0, shape_hw: tuple[int, int] | None = None
) -> tuple[int, int, int, int]:
    mask_arr = binarize_mask(mask)
    h, w = shape_hw if shape_hw is not None else mask_arr.shape[:2]
    ys, xs = np.where(mask_arr == MASK_HOLE_VALUE)
    if not xs.size:
        return (0, 0, w, h)
    return (
        max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
        min(w, int(xs.max()) + 1 + margin), min(h, int(ys.max()) + 1 + margin),
    )

def critical_crop_bbox(
    mask: Any, context: int = 48, min_size: int = 32
) -> tuple[int, int, int, int]:
    """Crop around the top-left mask corner to inspect seams and artefacts."""
    mask_arr = binarize_mask(mask)
    h, w = mask_arr.shape[:2]
    ys, xs = np.where(mask_arr == MASK_HOLE_VALUE)
    if not xs.size:
        return (0, 0, min(w, 2 * context), min(h, 2 * context))
    cx, cy = int(xs.min()), int(ys.min())
    x0, y0 = max(0, cx - context), max(0, cy - context)
    x1, y1 = min(w, cx + context), min(h, cy + context)
    if x1 - x0 < min_size:
        x1 = min(w, x0 + min_size)
        x0 = max(0, x1 - min_size)
    if y1 - y0 < min_size:
        y1 = min(h, y0 + min_size)
        y0 = max(0, y1 - min_size)
    return (x0, y0, x1, y1)

def crop_array(image: Any, bbox: tuple[int, int, int, int]) -> Any:
    x0, y0, x1, y1 = bbox
    return image[y0:y1, x0:x1]

def overlay_mask(
    image_rgb: Any, mask: Any, color: tuple[int, int, int] = (255, 40, 40), alpha: float = 0.45
) -> Any:
    img = np.asarray(image_rgb, dtype=np.float32)
    hole = binarize_mask(mask) == MASK_HOLE_VALUE
    color_arr = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    out = img.copy()
    out[hole] = (1.0 - alpha) * img[hole] + alpha * color_arr
    return np.clip(out, 0, 255).astype(np.uint8)

def masked_input_image(image_rgb: Any, mask: Any) -> Any:
    out = np.asarray(image_rgb, dtype=np.uint8).copy()
    out[binarize_mask(mask) == MASK_HOLE_VALUE] = 0
    return out

def mask_metadata_for_file(
    row: dict[str, Any], default_anchor: str = DEFAULT_MASK_ANCHOR
) -> dict[str, Any]:
    def to_float(value: Any) -> float | None:
        try:
            return float(value) if value not in (None, "") else None
        except (TypeError, ValueError):
            return None

    return {
        "anchor": str(row.get("mask_anchor") or default_anchor).strip() or default_anchor,
        "cx_norm": to_float(row.get("mask_cx_norm")),
        "cy_norm": to_float(row.get("mask_cy_norm")),
    }
def _validate_pair(pred: Any, gt: Any) -> tuple[Any, Any]:
    pred_arr = np.asarray(pred, dtype=np.float64)
    gt_arr = np.asarray(gt, dtype=np.float64)
    if pred_arr.shape != gt_arr.shape:
        raise ValueError(f"Prediction shape {pred_arr.shape} != ground truth shape {gt_arr.shape}.")
    return pred_arr, gt_arr

def _hole_mask(mask: Any, shape_hw: tuple[int, int], message: str) -> Any:
    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3:
        mask_arr = mask_arr[..., 0]
    if mask_arr.shape != shape_hw:
        raise ValueError(message)
    return mask_arr > 127

def psnr_full(pred: Any, gt: Any) -> float:
    """Full-image PSNR in dB."""
    pred_arr, gt_arr = _validate_pair(pred, gt)
    mse = float(np.mean((pred_arr - gt_arr) ** 2))
    return float("inf") if mse <= 0.0 else float(10.0 * np.log10((255.0**2) / mse))

def psnr_masked(pred: Any, gt: Any, mask: Any) -> float:
    """PSNR restricted to hole pixels (mask == 255)."""
    pred_arr, gt_arr = _validate_pair(pred, gt)
    hole = _hole_mask(mask, pred_arr.shape[:2], "Mask shape does not match the image for masked PSNR.")
    if not np.any(hole):
        return float("nan")
    mse = float(np.mean((pred_arr[hole] - gt_arr[hole]) ** 2))
    return float("inf") if mse <= 0.0 else float(10.0 * np.log10((255.0**2) / mse))

def _ssim_map(pred: Any, gt: Any) -> tuple[float, Any]:
    from skimage.metrics import structural_similarity

    pred_arr, gt_arr = _validate_pair(pred, gt)
    score, ssim_map = structural_similarity(
        pred_arr.astype(np.uint8), gt_arr.astype(np.uint8),
        channel_axis=-1, data_range=255, full=True,
    )
    return float(score), ssim_map

def np_uint8() -> Any:
    return np.uint8

def ssim_full(pred: Any, gt: Any) -> float:
    """Full-image mean SSIM."""
    return _ssim_map(pred, gt)[0]

def ssim_masked(pred: Any, gt: Any, mask: Any) -> float:
    """Mean SSIM map over hole pixels; channel values are averaged per pixel."""
    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3:
        mask_arr = mask_arr[..., 0]
    _, ssim_map = _ssim_map(pred, gt)
    if ssim_map.ndim == 3:
        ssim_map = np.mean(ssim_map, axis=-1)
    if ssim_map.shape != mask_arr.shape[:2]:
        raise ValueError("Mask shape does not match the SSIM map.")
    hole = mask_arr > 127
    return float(np.mean(ssim_map[hole])) if np.any(hole) else float("nan")

class LPIPSMetric:
    """LPIPS wrapper using the AlexNet backbone."""

    def __init__(self, backbone: str = LPIPS_BACKBONE, device: Any | None = None) -> None:
        self.backbone, self.device, self.model = backbone, device, None

    def load(self) -> "LPIPSMetric":
        if self.model is not None:
            return self
        import lpips
        import torch

        self.device = torch.device(detect_device()) if self.device is None else torch.device(self.device)
        original_load = torch.load

        def compat_load(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        torch.load = compat_load
        try:
            self.model = lpips.LPIPS(net=self.backbone, verbose=False)
        finally:
            torch.load = original_load
        self.model = self.model.to(self.device).eval()
        return self

    def _to_tensor(self, image: Any) -> Any:
        import torch

        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("LPIPS input must be an RGB image with shape (H, W, 3).")
        return torch.from_numpy(arr / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _distance(self, a: Any, b: Any) -> float:
        import torch

        if min(a.shape[-2:]) < 32:
            size = (max(32, a.shape[-2]), max(32, a.shape[-1]))
            a = torch.nn.functional.interpolate(a, size=size, mode="bilinear", align_corners=False)
            b = torch.nn.functional.interpolate(b, size=size, mode="bilinear", align_corners=False)
        with torch.inference_mode():
            value = self.model(a, b)
        return float(value.detach().mean().cpu().item())

    def full(self, pred: Any, gt: Any) -> float:
        self.load()
        return self._distance(self._to_tensor(pred), self._to_tensor(gt))

    def masked(self, pred: Any, gt: Any, mask: Any) -> float:
        self.load()
        pred_arr, gt_arr = np.asarray(pred), np.asarray(gt)
        x0, y0, x1, y1 = mask_bbox(mask, shape_hw=pred_arr.shape[:2])
        pred_crop, gt_crop = pred_arr[y0:y1, x0:x1], gt_arr[y0:y1, x0:x1]
        if not pred_crop.size or not gt_crop.size:
            return float("nan")
        return self._distance(self._to_tensor(pred_crop), self._to_tensor(gt_crop))

def compute_all_metrics(
    pred: Any, gt: Any, mask: Any, lpips_model: LPIPSMetric | None = None
) -> dict[str, float]:
    """Compute full and masked PSNR/SSIM/LPIPS for one triplet."""
    model = lpips_model or LPIPSMetric()
    return {
        "psnr_full": psnr_full(pred, gt),
        "psnr_mask": psnr_masked(pred, gt, mask),
        "ssim_full": ssim_full(pred, gt),
        "ssim_mask": ssim_masked(pred, gt, mask),
        "lpips_full": model.full(pred, gt),
        "lpips_mask": model.masked(pred, gt, mask),
    }

class Timer:
    def __init__(self) -> None:
        self.elapsed, self._start = 0.0, 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.elapsed = time.perf_counter() - self._start

def _safe_version(package: str) -> str:
    try:
        from importlib.metadata import version

        return version(package)
    except Exception:
        return "not installed"

def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"

def _ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(float(line.split()[1]) / (1024**2), 2)
    except Exception:
        pass
    return None

def _gpu_info() -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    try:
        import torch

        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpus.append({
                    "name": props.name,
                    "vram_gb": round(props.total_memory / (1024**3), 2),
                    "cuda_capability": f"{props.major}.{props.minor}",
                })
            return gpus
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True, timeout=10,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    gpus.append({"name": parts[0], "vram_gb": round(float(parts[1]) / 1024, 2)})
        except Exception:
            pass
    return gpus

def get_hardware_info() -> dict[str, Any]:
    """Collect OS, CPU, RAM, GPU, and library versions."""
    try:
        import torch

        torch_version, cuda_version = torch.__version__, torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        torch_version, cuda_version, cuda_available = "not installed", None, False
    opencv = _safe_version("opencv-python-headless")
    if opencv == "not installed":
        opencv = _safe_version("opencv-python")
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.platform()})",
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_model": _cpu_model(),
        "cpu_count_logical": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "gpus": _gpu_info(),
        "cuda_available": cuda_available,
        "versions": {
            "torch": torch_version, "cuda_runtime": cuda_version, "opencv": opencv,
            "diffusers": _safe_version("diffusers"),
            "transformers": _safe_version("transformers"),
            "lpips": _safe_version("lpips"),
            "scikit-image": _safe_version("scikit-image"),
            "numpy": _safe_version("numpy"),
            "pillow": _safe_version("pillow"),
            "simple-lama-inpainting": _safe_version("simple-lama-inpainting"),
            "huggingface-hub": _safe_version("huggingface-hub"),
        },
    }

def save_hardware_info(path: Path | str = TABLES_DIR / "hardware_info.json") -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = get_hardware_info()
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info

def _prepare_pair(image_rgb: Any, mask_u8: Any) -> tuple[Any, Any]:
    if image_rgb is None or mask_u8 is None:
        raise ValueError("image_rgb and mask_u8 must not be None.")
    img, mask = np.asarray(image_rgb), np.asarray(mask_u8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("image_rgb must have shape (H, W, 3).")
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape[:2] != img.shape[:2]:
        raise ValueError(f"Mask size {mask.shape[:2]} does not match image size {img.shape[:2]}.")
    return np.clip(img, 0, 255).astype(np.uint8), np.where(mask > 127, 255, 0).astype(np.uint8)

def inpaint_telea(
    image_rgb: Any, mask_u8: Any, radius: int = DEFAULT_TELEA_RADIUS,
    composite_unmasked: bool = True, **kwargs: Any,
) -> tuple[Any, float]:
    """OpenCV Telea (Fast Marching Method) inpainting baseline."""
    import cv2

    if int(radius) < 1:
        raise ValueError("The Telea radius must be >= 1.")
    img_u8, mask_bin = _prepare_pair(image_rgb, mask_u8)
    start = time.perf_counter()
    result_bgr = cv2.inpaint(
        cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR), mask_bin,
        inpaintRadius=int(radius), flags=cv2.INPAINT_TELEA,
    )
    elapsed = time.perf_counter() - start
    result = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    if composite_unmasked:
        result = result.copy()
        result[mask_bin == 0] = img_u8[mask_bin == 0]
    return result.astype(np.uint8), float(elapsed)

def _pad_to_multiple(arr: Any, multiple: int = LAMA_PAD_MULTIPLE) -> tuple[Any, tuple[int, int]]:
    h, w = arr.shape[:2]
    pad_h, pad_w = (multiple - h % multiple) % multiple, (multiple - w % multiple) % multiple
    if not pad_h and not pad_w:
        return arr, (0, 0)
    pads = ((0, pad_h), (0, pad_w)) if arr.ndim == 2 else ((0, pad_h), (0, pad_w), (0, 0))
    return np.pad(arr, pads, mode="edge"), (pad_h, pad_w)

class LaMaInpainter:
    """LaMa with simple-lama-inpainting primary loader and TorchScript fallback."""

    def __init__(
        self, device: Any | None = None, prefer_simple: bool = True,
        weights_path: Path | str | None = None,
    ) -> None:
        self.device = _select_device(device)
        self.prefer_simple = bool(prefer_simple)
        self.weights_path = Path(weights_path) if weights_path else LAMA_WEIGHTS_PATH
        self.backend: str | None = None
        self.model: Any = None
        self.load_time_seconds = 0.0

    def load(self) -> "LaMaInpainter":
        if self.model is not None:
            return self
        start = time.perf_counter()
        errors: list[str] = []
        if self.prefer_simple:
            try:
                from simple_lama_inpainting import SimpleLama

                try:
                    model = SimpleLama(device=self.device)
                except TypeError:
                    model = SimpleLama()
                    if self.device.type != "cpu":
                        try:
                            model.to(self.device)
                        except Exception:
                            pass
                self.model, self.backend = model, "simple_lama_inpainting"
                self.load_time_seconds = time.perf_counter() - start
                logger.info("LaMa loaded via simple-lama-inpainting (device=%s) in %.2f s.", self.device, self.load_time_seconds)
                return self
            except Exception as exc:
                errors.append(f"simple-lama-inpainting: {type(exc).__name__}: {exc}")
                logger.warning("simple-lama-inpainting failed (%s); trying TorchScript %s.", exc, self.weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                "LaMa weights were not found. Run `python run_all.py --download-models --lama-only` "
                "or install `simple-lama-inpainting`. Details: " + " | ".join(errors)
            )
        try:
            import torch

            jit_load = getattr(torch.jit, "load", None)
            if jit_load is None:
                from torch.jit._serialization import load as jit_load
            model = jit_load(str(self.weights_path), map_location=self.device)
            model.eval()
            self.model, self.backend = model, "torchscript"
            self.load_time_seconds = time.perf_counter() - start
            logger.info("LaMa TorchScript loaded from %s (device=%s) in %.2f s.", self.weights_path, self.device, self.load_time_seconds)
            return self
        except Exception as exc:
            errors.append(f"TorchScript: {type(exc).__name__}: {exc}")
            raise RuntimeError("Failed to load LaMa from all backends. " + " | ".join(errors)) from exc

    def _inpaint_simple_lama(self, image_rgb: Any, mask_u8: Any) -> Any:
        h, w = image_rgb.shape[:2]
        padded_img, _ = _pad_to_multiple(image_rgb)
        padded_mask, _ = _pad_to_multiple(mask_u8)
        out = self.model(
            Image.fromarray(padded_img.astype(np.uint8), mode="RGB"),
            Image.fromarray(padded_mask.astype(np.uint8), mode="L"),
        )
        if not isinstance(out, Image.Image):
            out = Image.fromarray(np.asarray(out, dtype=np.uint8))
        return np.asarray(out.convert("RGB"), dtype=np.uint8)[:h, :w].copy()

    def _inpaint_torchscript(self, image_rgb: Any, mask_u8: Any) -> Any:
        import torch

        h, w = image_rgb.shape[:2]
        padded_img, _ = _pad_to_multiple(image_rgb)
        padded_mask, _ = _pad_to_multiple(mask_u8)
        img_t = torch.from_numpy(padded_img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        mask_t = torch.from_numpy((padded_mask > 127).astype(np.float32)).unsqueeze(0).unsqueeze(0)
        with torch.inference_mode():
            out = self.model(img_t.to(self.device), mask_t.to(self.device))
        if isinstance(out, dict):
            out = out.get("inpainted", out.get("output", next(iter(out.values()))))
        elif isinstance(out, (tuple, list)):
            out = out[0]
        if not torch.is_tensor(out):
            out = torch.as_tensor(out)
        out = out.detach().float().cpu()
        if out.ndim == 4:
            out = out[0]
        if out.shape[0] == 3:
            out = out.permute(1, 2, 0)
        arr = out.numpy()
        if arr.max() <= 2.0:
            arr = arr * 255.0
        return np.clip(arr, 0, 255).astype(np.uint8)[:h, :w].copy()

    def inpaint(
        self, image_rgb: Any, mask_u8: Any, composite_unmasked: bool = True, **kwargs: Any
    ) -> tuple[Any, float]:
        self.load()
        img_u8, mask_bin = _prepare_pair(image_rgb, mask_u8)
        start = time.perf_counter()
        if self.backend == "simple_lama_inpainting":
            result = self._inpaint_simple_lama(img_u8, mask_bin)
        else:
            result = self._inpaint_torchscript(img_u8, mask_bin)
        elapsed = time.perf_counter() - start
        if composite_unmasked:
            result = result.copy()
            result[mask_bin == 0] = img_u8[mask_bin == 0]
        return result.astype(np.uint8), float(elapsed)

    def warmup(self) -> float:
        dummy_img = np.full((256, 256, 3), 127, dtype=np.uint8)
        dummy_mask = np.zeros((256, 256), dtype=np.uint8)
        dummy_mask[96:160, 96:160] = 255
        return float(self.inpaint(dummy_img, dummy_mask)[1])

_DEFAULT_LAMA: LaMaInpainter | None = None

def get_default_lama() -> LaMaInpainter:
    global _DEFAULT_LAMA
    if _DEFAULT_LAMA is None:
        _DEFAULT_LAMA = LaMaInpainter()
        _DEFAULT_LAMA.load()
    return _DEFAULT_LAMA

def inpaint_lama(
    image_rgb: Any, mask_u8: Any, composite_unmasked: bool = True,
    inpainter: LaMaInpainter | None = None, **kwargs: Any,
) -> tuple[Any, float]:
    return (inpainter or get_default_lama()).inpaint(
        image_rgb, mask_u8, composite_unmasked=composite_unmasked, **kwargs
    )

def _resolve_model_source(model_id: str | None = None) -> str:
    if model_id:
        return model_id
    return str(SD_LOCAL_DIR) if (SD_LOCAL_DIR / "model_index.json").exists() else SD_MODEL_ID

class StableDiffusionInpainter:
    """Stable Diffusion Inpainting with lazy loading and diffusers compatibility."""

    def __init__(
        self, model_id: str | None = None, device: Any | None = None,
        resolution: int = SD_RESOLUTION,
    ) -> None:
        self.device = _select_device(device)
        self.model_id = _resolve_model_source(model_id)
        self.resolution = int(resolution)
        self.pipe: Any = None
        self.load_time_seconds = 0.0
        self.dtype: Any = None
        self.used_variant: str | None = None

    def _from_pretrained_compat(self, dtype: Any) -> Any:
        from diffusers import AutoPipelineForInpainting

        base = {"safety_checker": None, "requires_safety_checker": False}
        if self.device.type == "cuda":
            attempts = [
                {"dtype": dtype, "variant": "fp16"}, {"dtype": dtype},
                {"torch_dtype": dtype, "variant": "fp16"}, {"torch_dtype": dtype},
            ]
        else:
            attempts = [{"dtype": dtype}, {"torch_dtype": dtype}]
        errors: list[str] = []
        for extra in attempts:
            try:
                logger.info("Loading SD Inpainting from %s with options %s ...", self.model_id, extra)
                pipe = AutoPipelineForInpainting.from_pretrained(self.model_id, **base, **extra)
                self.used_variant = extra.get("variant")
                return pipe
            except Exception as exc:
                errors.append(f"{extra}: {type(exc).__name__}: {exc}")
        raise RuntimeError(
            "Failed to load Stable Diffusion Inpainting. Ensure diffusers, transformers, "
            "accelerate, and safetensors are installed and the model is downloaded "
            "(`python run_all.py --download-models --sd-only`). Details: " + " || ".join(errors)
        )

    def load(self) -> "StableDiffusionInpainter":
        if self.pipe is not None:
            return self
        import torch

        start = time.perf_counter()
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        if self.device.type in {"cpu", "mps"}:
            logger.warning(
                "SD Inpainting is running on %s with float32; inference will be slow. "
                "Use a small num_inference_steps (e.g. 5-15) for quick tests.", self.device,
            )
        pipe = self._from_pretrained_compat(self.dtype)
        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass
        if self.device.type == "cuda":
            try:
                vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            except Exception:
                vram = 0.0
            offload = False
            if vram and vram < 6.5:
                try:
                    pipe.enable_model_cpu_offload()
                    offload = True
                    logger.info("Limited VRAM %.1f GB: enable_model_cpu_offload() is active.", vram)
                except Exception as exc:
                    logger.warning("CPU offload failed (%s); using .to('cuda').", exc)
            if not offload:
                pipe = pipe.to("cuda")
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
        elif self.device.type == "mps":
            pipe = pipe.to("mps")
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
        else:
            pipe = pipe.to("cpu")
        self.pipe = pipe
        self.load_time_seconds = time.perf_counter() - start
        logger.info(
            "SD Inpainting ready (device=%s, dtype=%s, variant=%s) in %.2f s.",
            self.device, self.dtype, self.used_variant, self.load_time_seconds,
        )
        return self

    def inpaint(
        self, image_rgb: Any, mask_u8: Any, prompt: str = DEFAULT_SD_PROMPT,
        negative_prompt: str | None = DEFAULT_SD_NEGATIVE_PROMPT,
        num_inference_steps: int = SD_DEFAULT_STEPS,
        guidance_scale: float = SD_DEFAULT_GUIDANCE,
        strength: float = SD_DEFAULT_STRENGTH, seed: int = SEED,
        composite_unmasked: bool = True, **kwargs: Any,
    ) -> tuple[Any, float]:
        """Run latent diffusion inpainting; 512x512 LANCZOS image, NEAREST mask."""
        import torch

        self.load()
        img_u8, mask_bin = _prepare_pair(image_rgb, mask_u8)
        h, w = img_u8.shape[:2]
        res = max(64, int(round(self.resolution / 8.0)) * 8)
        pil_image = Image.fromarray(img_u8, mode="RGB").resize((res, res), Image.Resampling.LANCZOS)
        pil_mask = Image.fromarray(mask_bin, mode="L").resize((res, res), Image.Resampling.NEAREST)
        call_kwargs: dict[str, Any] = {
            "prompt": prompt, "image": pil_image, "mask_image": pil_mask,
            "num_inference_steps": int(num_inference_steps),
            "guidance_scale": float(guidance_scale),
            "generator": torch.Generator(device="cpu").manual_seed(int(seed)),
        }
        if negative_prompt:
            call_kwargs["negative_prompt"] = negative_prompt
        start = time.perf_counter()
        with torch.inference_mode():
            try:
                output = self.pipe(strength=float(strength), **call_kwargs)
            except TypeError as exc:
                if "strength" not in str(exc):
                    raise
                output = self.pipe(**call_kwargs)
        elapsed = time.perf_counter() - start
        out_image = output.images[0].convert("RGB")
        if out_image.size != (w, h):
            out_image = out_image.resize((w, h), Image.Resampling.LANCZOS)
        result = np.asarray(out_image, dtype=np.uint8).copy()
        if composite_unmasked:
            result[mask_bin == 0] = img_u8[mask_bin == 0]
        return result.astype(np.uint8), float(elapsed)

    def warmup(self) -> float:
        dummy_img = np.full((256, 256, 3), 127, dtype=np.uint8)
        dummy_mask = np.zeros((256, 256), dtype=np.uint8)
        dummy_mask[96:160, 96:160] = 255
        return float(self.inpaint(
            dummy_img, dummy_mask, num_inference_steps=2, guidance_scale=1.0, seed=SEED
        )[1])

    def unload(self) -> None:
        self.pipe = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

_DEFAULT_SD: StableDiffusionInpainter | None = None

def get_default_sd() -> StableDiffusionInpainter:
    global _DEFAULT_SD
    if _DEFAULT_SD is None:
        _DEFAULT_SD = StableDiffusionInpainter()
        _DEFAULT_SD.load()
    return _DEFAULT_SD

def inpaint_sd(
    image_rgb: Any, mask_u8: Any, inpainter: StableDiffusionInpainter | None = None,
    **kwargs: Any,
) -> tuple[Any, float]:
    return (inpainter or get_default_sd()).inpaint(image_rgb, mask_u8, **kwargs)
def _pyplot() -> Any:
    import matplotlib.pyplot as plt

    return plt

def load_rgb(path: Path | str) -> Any:
    return load_image_rgb(path)

def save_rgb(image: Any, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8), mode="RGB").save(path, format="PNG")

def _show_grid(
    panels: Sequence[tuple[str, Any]], output_path: Path | str,
    title: str | None = None, ncols: int | None = None,
    panel_size: tuple[float, float] = (3.4, 3.2), dpi: int = 120,
    image_kwargs: dict[str, Any] | None = None,
) -> None:
    plt = _pyplot()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not panels:
        raise ValueError("There are no panels to visualise.")
    n = len(panels)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows + (0.35 if title else 0.0)),
        squeeze=False,
    )
    image_kwargs = image_kwargs or {}
    for ax in axes.flat:
        ax.axis("off")
    for idx, (label, image) in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        ax.imshow(np.asarray(image), **image_kwargs)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def save_comparison_grid(
    panels: Sequence[tuple[str, Any]], output_path: Path | str, title: str | None = None
) -> None:
    _show_grid(panels, output_path, title=title, ncols=len(panels))

def save_boundary_zoom(
    panels: Sequence[tuple[str, Any]], mask: Any, output_path: Path | str,
    context: int = 48, title: str | None = None,
) -> None:
    bbox = critical_crop_bbox(mask, context=context)
    cropped = [(label, crop_array(image, bbox)) for label, image in panels]
    _show_grid(cropped, output_path, title=title, ncols=len(cropped))

def save_mask_overlay(
    image_rgb: Any, mask: Any, output_path: Path | str, title: str | None = None
) -> None:
    _show_grid([("Mask overlay", overlay_mask(image_rgb, mask))], output_path, title=title, ncols=1)

def save_failure_case(
    input_image: Any, method_image: Any, gt_image: Any, mask: Any,
    output_path: Path | str, method_label: str,
    title: str | None = None, context: int = 48,
) -> None:
    bbox = critical_crop_bbox(mask, context=context)
    panels = [
        ("Input (masked)", input_image), (method_label, method_image), ("Ground Truth", gt_image),
        ("Zoom Input", crop_array(input_image, bbox)),
        (f"Zoom {method_label}", crop_array(method_image, bbox)),
        ("Zoom GT", crop_array(gt_image, bbox)),
    ]
    _show_grid(panels, output_path, title=title, ncols=3)

def plot_metrics_vs_ratio(summary_df: Any, output_path: Path | str) -> None:
    plt = _pyplot()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = summary_df
    if "subset" in df.columns and (df["subset"] == "all").any():
        df = df[df["subset"] == "all"]
    specs = [
        ("psnr_mask_mean", "Masked PSNR (dB) — higher is better"),
        ("ssim_mask_mean", "Masked SSIM — higher is better"),
        ("lpips_mask_mean", "Masked LPIPS — lower is better"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, ylabel) in zip(axes, specs):
        for method in METHODS:
            sub = df[df["method"] == method].sort_values("mask_pct")
            if sub.empty or col not in sub.columns:
                continue
            ax.plot(sub["mask_pct"], sub[col], marker="o", label=METHOD_LABELS.get(method, method))
            std_col = col.replace("_mean", "_std")
            if std_col in sub.columns:
                std = sub[std_col].fillna(0)
                ax.fill_between(sub["mask_pct"], sub[col] - std, sub[col] + std, alpha=0.15)
        ax.set_xlabel("Mask area (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(list(MASK_PERCENTAGES))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)

def plot_ablation(
    df: Any, param_col: str, output_path: Path | str, title: str | None = None
) -> None:
    plt = _pyplot()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = df.sort_values(param_col)
    specs = [
        ("psnr_mask", "Masked PSNR (dB)"), ("ssim_mask", "Masked SSIM"),
        ("lpips_mask", "Masked LPIPS"), ("runtime_seconds", "Runtime per image (seconds)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (col, ylabel) in zip(axes.flat, specs):
        mean_col = f"{col}_mean" if f"{col}_mean" in data.columns else col
        if mean_col in data.columns:
            x = data[param_col].astype(float)
            y = data[mean_col].astype(float)
            std_col = f"{col}_std"
            if std_col in data.columns:
                ax.errorbar(
                    x, y, yerr=data[std_col].astype(float), marker="o", capsize=3
                )
            else:
                ax.plot(x, y, marker="o")
        ax.set_xlabel(param_col)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)

LAMA_URLS = (
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
    "https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.pt",
)

def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {url}\n  -> {destination}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            with tmp_path.open("wb") as f:
                while chunk := response.read(1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        print(f"\r  progress: {100.0 * downloaded / total:5.1f}% ({downloaded / 1e6:.1f} MB)", end="")
            print()
        tmp_path.replace(destination)
    finally:
        tmp_path.unlink(missing_ok=True)

def download_lama(force: bool = False) -> Path:
    destination = LAMA_WEIGHTS_PATH
    if destination.exists() and not force:
        print(f"[OK] LaMa weights already exist: {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
        return destination
    errors: list[str] = []
    for url in LAMA_URLS:
        try:
            _download_file(url, destination)
            if destination.exists() and destination.stat().st_size > 10_000_000:
                print(f"[OK] LaMa weights saved: {destination}")
                return destination
            errors.append(f"{url}: file size is too small")
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            print(f"[FAILED] {url}: {exc}")
    raise RuntimeError("Failed to download LaMa weights. Details: " + " | ".join(errors))

def download_sd(force: bool = False, model_id: str | None = None) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "The `huggingface_hub` package is not installed. Run `pip install -r requirements.txt`."
        ) from exc
    model_id, local_dir = model_id or SD_MODEL_ID, SD_LOCAL_DIR
    if (local_dir / "model_index.json").exists() and not force:
        print(f"[OK] SD Inpainting model already exists: {local_dir}")
        return local_dir
    if force and local_dir.exists():
        print(f"Removing the previous copy {local_dir} because --force was given ...")
        shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Downloading snapshot '{model_id}' to {local_dir}.\n"
        "If the repository requires a licence or token, run `huggingface-cli login` and retry."
    )
    try:
        snapshot_download(repo_id=model_id, local_dir=str(local_dir))
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download '{model_id}': {type(exc).__name__}: {exc}\n"
            "Check internet access, model licence acceptance, and the login token."
        ) from exc
    print(f"[OK] SD Inpainting model saved in {local_dir}")
    return local_dir
MASKS_MANIFEST_PATH = TABLES_DIR / "masks.csv"
RUNTIME_LOG_PATH = TABLES_DIR / "runtime_log.csv"
MODEL_LOAD_TIMES_PATH = TABLES_DIR / "model_load_times.json"
METRICS_PER_IMAGE_PATH = TABLES_DIR / "quantitative_per_image.csv"
METRICS_SUMMARY_PATH = TABLES_DIR / "quantitative_summary.csv"
METRICS_SUMMARY_MD_PATH = TABLES_DIR / "quantitative_summary.md"
HARDWARE_INFO_PATH = TABLES_DIR / "hardware_info.json"
FAILURE_CSV_PATH = FAILURE_DIR / "failure_candidates.csv"
SUMMARY_METRICS = METRIC_COLUMNS + ("runtime_seconds",)
PER_IMAGE_FIELDS = (
    "stem", "filename", "is_external", "tag_textured", "tag_cuts_structure",
    "mask_pct", "actual_ratio_pct", "method", *METRIC_COLUMNS, "runtime_seconds",
    "prediction_path",
)
MASK_MANIFEST_FIELDS = (
    "filename", "stem", "is_external", "tag_textured", "tag_cuts_structure",
    "mask_ratio_target", "mask_pct", "actual_ratio", "actual_ratio_pct",
    "side_px", "x0", "y0", "x1", "y1", "anchor", "height", "width", "mask_path",
)
RUNTIME_FIELDS = (
    "method", "stem", "mask_pct", "elapsed_seconds", "cached",
    "model_load_seconds", "device",
)
ABLATION_FIELDS = (
    "stem", "filename", "mask_pct", "ablation_param", "param_value",
    "psnr_mask", "ssim_mask", "lpips_mask", "runtime_seconds",
)
FAILURE_FIELDS = (
    "rank", "criterion", "stem", "filename", "mask_pct", "method",
    "psnr_mask", "ssim_mask", "lpips_mask", "runtime_seconds",
    "theoretical_cause", "proposed_fix", "figure_path",
)

def _write_csv(
    path: Path | str, rows: Iterable[dict[str, Any]], fieldnames: Sequence[str] | None = None
) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def _read_csv(path: Path | str) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def _write_json(path: Path | str, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0

def prediction_path(method: str, stem: str, mask_pct: int) -> Path:
    return PREDICTIONS_DIR / method / f"{stem}_r{int(mask_pct)}.png"

def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}
    except Exception:
        return {}

def prepare_and_generate_masks(
    raw_dir: Path | str = RAW_DIR, max_images: int | None = None
) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Audit/preprocess raw photos and create 10/25/40% masks."""
    ensure_dirs()
    prep = prepare_dataset(raw_dir=raw_dir)
    for warning in prep["warnings"]:
        logger.warning(warning)
    if not prep["processed"]:
        logger.warning("data/raw/ is empty or contains no images. No masks were generated.")
        return [], [], []
    available = {item["stem"] for item in prep["processed"]}
    rows = [r for r in prep["metadata"] if Path(r["filename"]).stem in available]
    if max_images is not None:
        rows = rows[:max(0, int(max_images))]
    mask_records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        stem = Path(row["filename"]).stem
        path = PROCESSED_DIR / f"{stem}.png"
        if not path.exists():
            continue
        img = load_rgb(path)
        h, w = img.shape[:2]
        info = mask_metadata_for_file(row)
        for rec in generate_mask_bundle(
            h, w, stem, ratios=MASK_RATIOS, anchor=info["anchor"],
            cx_norm=info["cx_norm"], cy_norm=info["cy_norm"],
            seed=SEED + idx * 1000, mask_dir=MASKS_DIR, save=True,
        ):
            rec.update({
                "filename": row["filename"],
                "is_external": parse_bool(row.get("is_external")),
                "tag_textured": parse_bool(row.get("tag_textured")),
                "tag_cuts_structure": parse_bool(row.get("tag_cuts_structure")),
                "height": h, "width": w,
            })
            mask_records.append(rec)
    _write_csv(MASKS_MANIFEST_PATH, mask_records, MASK_MANIFEST_FIELDS)
    logger.info("Prepared %d photos and %d masks. Manifest: %s", len(rows), len(mask_records), MASKS_MANIFEST_PATH)
    return rows, mask_records, prep["processed"]

def load_existing_mask_records() -> list[dict[str, Any]]:
    """Load the mask manifest created by Section 2."""
    out: list[dict[str, Any]] = []
    for r in _read_csv(MASKS_MANIFEST_PATH):
        try:
            out.append({
                "filename": r.get("filename", ""), "stem": r.get("stem", ""),
                "is_external": parse_bool(r.get("is_external")),
                "tag_textured": parse_bool(r.get("tag_textured")),
                "tag_cuts_structure": parse_bool(r.get("tag_cuts_structure")),
                "mask_ratio_target": float(r.get("mask_ratio_target", 0)),
                "mask_pct": int(float(r.get("mask_pct", 0))),
                "actual_ratio": float(r.get("actual_ratio", 0)),
                "actual_ratio_pct": float(r.get("actual_ratio_pct", 0)),
                "side_px": int(float(r.get("side_px", 0))),
                "x0": int(float(r.get("x0", 0))), "y0": int(float(r.get("y0", 0))),
                "x1": int(float(r.get("x1", 0))), "y1": int(float(r.get("y1", 0))),
                "anchor": r.get("anchor", ""),
                "height": int(float(r.get("height", 0) or 0)),
                "width": int(float(r.get("width", 0) or 0)),
                "mask_path": r.get("mask_path", ""),
            })
        except Exception:
            continue
    return out

def run_inpainting(
    rows: list[dict[str, str]], mask_records: list[dict[str, Any]],
    methods: Sequence[str] = METHODS, force_rerun: bool = False,
    telea_radius: int = DEFAULT_TELEA_RADIUS, sd_prompt: str | None = None,
    sd_negative_prompt: str | None = DEFAULT_SD_NEGATIVE_PROMPT,
    sd_steps: int = SD_DEFAULT_STEPS, sd_guidance: float = SD_DEFAULT_GUIDANCE,
    sd_strength: float = SD_DEFAULT_STRENGTH, sd_resolution: int = SD_RESOLUTION,
    seed: int = SEED, warmup: bool = False,
) -> list[dict[str, Any]]:
    """Run selected methods for all (photo, mask) cases with prediction caching."""
    rows_by_stem = {Path(r["filename"]).stem: r for r in rows}
    methods = [m for m in methods if m in METHODS]
    runtime_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in _read_csv(RUNTIME_LOG_PATH):
        try:
            runtime_map[(r["method"], r["stem"], int(float(r["mask_pct"])))] = dict(r)
        except Exception:
            continue
    load_times = _load_json(MODEL_LOAD_TIMES_PATH)
    cases: list[dict[str, Any]] = []
    for rec in mask_records:
        stem = rec["stem"]
        if stem not in rows_by_stem:
            continue
        img_path, mask_path = PROCESSED_DIR / f"{stem}.png", Path(rec["mask_path"])
        if not img_path.exists() or not mask_path.exists():
            logger.warning("Skipping %s r%s: image/mask not found.", stem, rec["mask_pct"])
            continue
        cases.append({
            "stem": stem, "mask_pct": int(rec["mask_pct"]),
            "image_path": img_path, "mask_path": mask_path, "row": rows_by_stem[stem],
        })
    if not cases:
        logger.warning("There are no cases to run inference on.")
        return list(runtime_map.values())
    for method in methods:
        def _needs_run(case: dict[str, Any], method: str = method) -> bool:
            if force_rerun:
                return True
            if not prediction_path(method, case["stem"], case["mask_pct"]).exists():
                return True
            row = runtime_map.get((method, case["stem"], case["mask_pct"]))
            if not row:
                return True
            try:
                return not math.isfinite(float(row.get("elapsed_seconds", "nan")))
            except (TypeError, ValueError):
                return True
        todo = [c for c in cases if _needs_run(c)]
        logger.info("Method %s: %d cases to run, %d using cache.", method, len(todo), len(cases) - len(todo))
        if not todo:
            continue
        inpainter = None
        cleanup = None
        if method == "telea":
            load_time, device = 0.0, "cpu"

            def predict(case: dict[str, Any]) -> tuple[Any, float]:
                return inpaint_telea(
                    load_rgb(case["image_path"]), load_mask(case["mask_path"]), radius=telea_radius
                )
        else:
            inpainter = LaMaInpainter() if method == "lama" else StableDiffusionInpainter(resolution=sd_resolution)
            inpainter.load()
            warm = inpainter.warmup() if warmup else 0.0
            entry = {
                "load_seconds": float(inpainter.load_time_seconds),
                "device": str(inpainter.device),
                "warmup_seconds": float(warm), "warmup_performed": bool(warmup),
            }
            if method == "lama":
                entry["backend"] = inpainter.backend
            else:
                entry.update({"dtype": str(inpainter.dtype), "variant": inpainter.used_variant})
            load_times[method] = entry
            load_time, device = float(inpainter.load_time_seconds), str(inpainter.device)
            if method == "lama":
                def predict(case: dict[str, Any], model: LaMaInpainter = inpainter) -> tuple[Any, float]:
                    return model.inpaint(
                        load_rgb(case["image_path"]), load_mask(case["mask_path"]), composite_unmasked=True
                    )
            else:
                def predict(case: dict[str, Any], model: StableDiffusionInpainter = inpainter) -> tuple[Any, float]:
                    prompt = sd_prompt or (case["row"].get("sd_prompt") or DEFAULT_SD_PROMPT)
                    return model.inpaint(
                        load_rgb(case["image_path"]), load_mask(case["mask_path"]),
                        prompt=prompt, negative_prompt=sd_negative_prompt,
                        num_inference_steps=sd_steps, guidance_scale=sd_guidance,
                        strength=sd_strength, seed=seed, composite_unmasked=True,
                    )
                cleanup = inpainter.unload
        try:
            for case in todo:
                result, elapsed = predict(case)
                out_path = prediction_path(method, case["stem"], case["mask_pct"])
                save_rgb(result, out_path)
                runtime_map[(method, case["stem"], case["mask_pct"])] = {
                    "method": method, "stem": case["stem"], "mask_pct": case["mask_pct"],
                    "elapsed_seconds": elapsed, "cached": False,
                    "model_load_seconds": load_time, "device": device,
                }
                logger.info(
                    "  %s %s r%d%%: %.3f s",
                    METHOD_LABELS.get(method, method), case["stem"], case["mask_pct"], elapsed,
                )
        finally:
            if cleanup:
                cleanup()
    out_rows = sorted(
        runtime_map.values(), key=lambda r: (str(r["method"]), str(r["stem"]), int(r["mask_pct"]))
    )
    _write_csv(RUNTIME_LOG_PATH, out_rows, RUNTIME_FIELDS)
    _write_json(MODEL_LOAD_TIMES_PATH, load_times)
    return out_rows

def _runtime_lookup() -> dict[tuple[str, str, int], float]:
    lookup: dict[tuple[str, str, int], float] = {}
    for r in _read_csv(RUNTIME_LOG_PATH):
        try:
            lookup[(r["method"], r["stem"], int(float(r["mask_pct"])))] = float(
                r.get("elapsed_seconds", "nan")
            )
        except Exception:
            continue
    return lookup

def evaluate_dataset(
    rows: list[dict[str, str]], mask_records: list[dict[str, Any]],
    methods: Sequence[str] | None = None, save: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute full/masked PSNR, SSIM, LPIPS, and runtime for all predictions."""
    rows_by_stem = {Path(r["filename"]).stem: r for r in rows}
    runtime_lookup = _runtime_lookup()
    lpips_model = LPIPSMetric()
    per_image: list[dict[str, Any]] = []
    method_order = [m for m in (methods or METHODS) if m in METHODS]
    for rec in mask_records:
        stem = rec["stem"]
        if stem not in rows_by_stem:
            continue
        pct = int(rec["mask_pct"])
        gt_path, mask_path = PROCESSED_DIR / f"{stem}.png", Path(rec["mask_path"])
        if not gt_path.exists() or not mask_path.exists():
            continue
        gt, mask = load_rgb(gt_path), load_mask(mask_path)
        meta = rows_by_stem[stem]
        for method in method_order:
            pred_path = prediction_path(method, stem, pct)
            if not pred_path.exists():
                logger.warning("Prediction %s is missing: %s", method, pred_path)
                continue
            values = compute_all_metrics(load_rgb(pred_path), gt, mask, lpips_model=lpips_model)
            row = {
                "stem": stem, "filename": meta["filename"],
                "is_external": parse_bool(meta.get("is_external")),
                "tag_textured": parse_bool(meta.get("tag_textured")),
                "tag_cuts_structure": parse_bool(meta.get("tag_cuts_structure")),
                "mask_pct": pct, "actual_ratio_pct": float(rec.get("actual_ratio_pct", pct)),
                "method": method, **values,
                "runtime_seconds": runtime_lookup.get((method, stem, pct), float("nan")),
                "prediction_path": str(pred_path),
            }
            per_image.append(row)
            logger.info(
                "  Metrics %s %s r%d%%: PSNR_mask=%.2f SSIM_mask=%.3f LPIPS_mask=%.3f",
                method, stem, pct, values["psnr_mask"], values["ssim_mask"], values["lpips_mask"],
            )
    if save:
        _write_csv(METRICS_PER_IMAGE_PATH, per_image, PER_IMAGE_FIELDS)
    summary = _summarize_metrics(per_image)
    if save:
        _write_summary_outputs(summary, per_image)
    return per_image, summary

def _summarize_metrics(per_image: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for subset in ("all", "personal", "external"):
        subset_rows = (
            per_image if subset == "all"
            else [r for r in per_image if bool(r["is_external"]) == (subset == "external")]
        )
        for method in METHODS:
            for pct in MASK_PERCENTAGES:
                group = [
                    r for r in subset_rows
                    if r["method"] == method and int(r["mask_pct"]) == pct
                ]
                if not group:
                    continue
                row: dict[str, Any] = {
                    "subset": subset, "method": method, "mask_pct": pct, "n": len(group)
                }
                for name in SUMMARY_METRICS:
                    mean, std = _mean_std([float(r[name]) for r in group])
                    row[f"{name}_mean"], row[f"{name}_std"] = mean, std
                summary.append(row)
    return summary

def _format_mean_std(mean: float, std: float, digits: int = 3) -> str:
    if not math.isfinite(mean):
        return "NaN"
    std = std if math.isfinite(std) else 0.0
    return f"{mean:.{digits}f} ± {std:.{digits}f}"

def _write_summary_outputs(summary: list[dict[str, Any]], per_image: list[dict[str, Any]]) -> None:
    fields = ["subset", "method", "mask_pct", "n"] + [
        f"{name}_{suffix}" for name in SUMMARY_METRICS for suffix in ("mean", "std")
    ]
    _write_csv(METRICS_SUMMARY_PATH, summary, fields)
    save_hardware_info(HARDWARE_INFO_PATH)
    lines = [
        "# Quantitative Inpainting Summary", "",
        "All masked metrics are computed on the hole region; runtime is in seconds per image.", "",
        "| Method | Mask % | n | Masked PSNR (dB) | Masked SSIM | Masked LPIPS | Runtime (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["subset"] != "all":
            continue
        lines.append(
            f"| {METHOD_LABELS.get(r['method'], r['method'])} | {r['mask_pct']} | {r['n']} | "
            f"{_format_mean_std(r['psnr_mask_mean'], r['psnr_mask_std'], 2)} | "
            f"{_format_mean_std(r['ssim_mask_mean'], r['ssim_mask_std'], 3)} | "
            f"{_format_mean_std(r['lpips_mask_mean'], r['lpips_mask_std'], 3)} | "
            f"{_format_mean_std(r['runtime_seconds_mean'], r['runtime_seconds_std'], 2)} |"
        )
    METRICS_SUMMARY_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if per_image:
        try:
            import pandas as pd

            plot_metrics_vs_ratio(pd.DataFrame(summary), FIGURES_DIR / "metrics_vs_ratio.png")
        except Exception as exc:
            logger.warning("Failed to create the metric-versus-ratio plot: %s", exc)
    _write_statistical_outputs(summary, per_image)

def _median_iqr(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return float("nan"), float("nan")
    q1, q3 = np.percentile(arr, [25, 75])
    return float(np.median(arr)), float(q3 - q1)

def _write_statistical_outputs(
    summary: list[dict[str, Any]], per_image: list[dict[str, Any]]
) -> None:
    """Write robust summaries and paired non-parametric tests."""
    if not per_image:
        return
    robust_fields = ["subset", "method", "mask_pct", "n"]
    for name in SUMMARY_METRICS:
        robust_fields += [f"{name}_median", f"{name}_iqr"]
    robust_rows: list[dict[str, Any]] = []
    for subset in ("all", "personal", "external"):
        subset_rows = (
            per_image if subset == "all"
            else [r for r in per_image if bool(r["is_external"]) == (subset == "external")]
        )
        for method in METHODS:
            for pct in MASK_PERCENTAGES:
                group = [
                    r for r in subset_rows
                    if r["method"] == method and int(r["mask_pct"]) == pct
                ]
                if not group:
                    continue
                row: dict[str, Any] = {
                    "subset": subset, "method": method, "mask_pct": pct, "n": len(group)
                }
                for name in SUMMARY_METRICS:
                    med, iqr = _median_iqr([float(r[name]) for r in group])
                    row[f"{name}_median"], row[f"{name}_iqr"] = med, iqr
                robust_rows.append(row)
    _write_csv(TABLES_DIR / "robust_summary.csv", robust_rows, robust_fields)

    test_rows: list[dict[str, Any]] = []
    try:
        from itertools import combinations

        from scipy import stats as sp_stats
    except Exception as exc:
        logger.warning("SciPy is unavailable; statistical tests were skipped (%s).", exc)
        _write_csv(TABLES_DIR / "statistical_tests.csv", test_rows, [
            "mask_pct", "metric", "test", "group_a", "group_b", "n",
            "statistic", "p_value", "p_value_holm", "significant_0_05",
        ])
        return
    for pct in MASK_PERCENTAGES:
        sub = [r for r in per_image if int(r["mask_pct"]) == pct]
        for metric in ("psnr_mask", "ssim_mask", "lpips_mask"):
            piv: dict[str, dict[str, float]] = {}
            for r in sub:
                try:
                    piv.setdefault(str(r["stem"]), {})[str(r["method"])] = float(r[metric])
                except (TypeError, ValueError):
                    continue
            methods_present = [
                m for m in METHODS
                if sum(1 for vals in piv.values() if m in vals and np.isfinite(vals[m])) >= 3
            ]
            if len(methods_present) < 2:
                continue
            stems = sorted(
                s for s, vals in piv.items()
                if all(m in vals and np.isfinite(vals[m]) for m in methods_present)
            )
            arrays = [np.asarray([piv[s][m] for s in stems], dtype=np.float64) for m in methods_present]
            n = len(stems)
            if n < 3:
                continue
            if len(methods_present) >= 3:
                try:
                    stat, pv = sp_stats.friedmanchisquare(*arrays)
                    test_rows.append({
                        "mask_pct": pct, "metric": metric, "test": "friedman",
                        "group_a": ",".join(methods_present), "group_b": "-", "n": n,
                        "statistic": float(stat), "p_value": float(pv),
                        "p_value_holm": float(pv), "significant_0_05": bool(pv < 0.05),
                    })
                except Exception as exc:
                    logger.warning("Friedman test failed for %s at %d%%: %s", metric, pct, exc)
            pairs = list(combinations(range(len(methods_present)), 2))
            raw_pairs: list[dict[str, Any]] = []
            pvals: list[float] = []
            for i, j in pairs:
                diffs = arrays[i] - arrays[j]
                if np.allclose(diffs, 0.0):
                    stat, pv = 0.0, 1.0
                else:
                    try:
                        res = sp_stats.wilcoxon(arrays[i], arrays[j], alternative="two-sided")
                        stat, pv = float(res.statistic), float(res.pvalue)
                    except Exception as exc:
                        logger.warning(
                            "Wilcoxon test failed for %s %s vs %s at %d%%: %s",
                            metric, methods_present[i], methods_present[j], pct, exc,
                        )
                        continue
                pvals.append(float(pv))
                raw_pairs.append({
                    "mask_pct": pct, "metric": metric, "test": "wilcoxon_signed_rank",
                    "group_a": methods_present[i], "group_b": methods_present[j], "n": n,
                    "statistic": stat, "p_value": float(pv),
                })
            adjusted: list[float] = [1.0] * len(pvals)
            running = 0.0
            order = np.argsort(pvals)
            m = len(pvals)
            for rank, idx in enumerate(order):
                running = max(running, min(1.0, (m - rank) * pvals[idx]))
                adjusted[idx] = running
            for row, pv_holm in zip(raw_pairs, adjusted):
                row["p_value_holm"] = float(pv_holm)
                row["significant_0_05"] = bool(pv_holm < 0.05)
                test_rows.append(row)
    test_fields = [
        "mask_pct", "metric", "test", "group_a", "group_b", "n",
        "statistic", "p_value", "p_value_holm", "significant_0_05",
    ]
    _write_csv(TABLES_DIR / "statistical_tests.csv", test_rows, test_fields)

def generate_qualitative_outputs(
    rows: list[dict[str, str]], mask_records: list[dict[str, Any]],
    per_image: list[dict[str, Any]], methods: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Create comparison grids and critical boundary zooms."""
    rows_by_stem = {Path(r["filename"]).stem: r for r in rows}
    metric_lookup = {(r["stem"], int(r["mask_pct"]), r["method"]): r for r in per_image}
    method_order = [m for m in (methods or METHODS) if m in METHODS]
    grids: list[str] = []
    zooms: list[str] = []
    for rec in mask_records:
        stem = rec["stem"]
        if stem not in rows_by_stem:
            continue
        pct = int(rec["mask_pct"])
        gt_path, mask_path = PROCESSED_DIR / f"{stem}.png", Path(rec["mask_path"])
        if not gt_path.exists() or not mask_path.exists():
            continue
        gt, mask = load_rgb(gt_path), load_mask(mask_path)
        masked_input = masked_input_image(gt, mask)
        panels: list[tuple[str, Any]] = [("Input (masked)", masked_input)]
        for method in method_order:
            pred_path = prediction_path(method, stem, pct)
            if not pred_path.exists():
                continue
            pred = load_rgb(pred_path)
            metric = metric_lookup.get((stem, pct, method))
            label = METHOD_LABELS.get(method, method)
            if metric:
                label += (
                    f"\nPSNR {float(metric['psnr_mask']):.2f} | "
                    f"SSIM {float(metric['ssim_mask']):.3f} | "
                    f"LPIPS {float(metric['lpips_mask']):.3f}"
                )
            panels.append((label, pred))
        panels.append(("Ground Truth", gt))
        grid_path = GRIDS_DIR / f"{stem}_r{pct}_grid.png"
        save_comparison_grid(panels, grid_path, title=f"{stem} — mask {pct}% (masked metrics)")
        grids.append(str(grid_path))
        zoom_path = ZOOMS_DIR / f"{stem}_r{pct}_zoom.png"
        save_boundary_zoom(
            panels, mask, zoom_path, context=48,
            title=f"Critical boundary zoom {stem} — mask {pct}%",
        )
        zooms.append(str(zoom_path))
    logger.info("Grids: %d files, zooms: %d files", len(grids), len(zooms))
    return {"grids": grids, "zooms": zooms}

def _select_representative_cases(
    rows: list[dict[str, str]], mask_records: list[dict[str, Any]],
    max_images: int = 3, mask_pct: int = 25,
) -> list[dict[str, Any]]:
    rows_by_stem = {Path(r["filename"]).stem: r for r in rows}
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for rec in mask_records:
        if int(rec["mask_pct"]) == mask_pct and rec["stem"] in rows_by_stem and rec["stem"] not in seen:
            seen.add(rec["stem"])
            unique.append(rec)

    def score(rec: dict[str, Any]) -> tuple[float, str]:
        meta = rows_by_stem[rec["stem"]]
        value = 2.0 * parse_bool(meta.get("tag_textured")) + 2.0 * parse_bool(meta.get("tag_cuts_structure"))
        return (-value, rec["stem"])

    out: list[dict[str, Any]] = []
    for rec in sorted(unique, key=score)[:max(1, int(max_images))]:
        img_path, mask_path = PROCESSED_DIR / f"{rec['stem']}.png", Path(rec["mask_path"])
        if img_path.exists() and mask_path.exists():
            out.append({
                "stem": rec["stem"], "filename": rows_by_stem[rec["stem"]]["filename"],
                "mask_pct": mask_pct, "image_path": img_path, "mask_path": mask_path,
                "meta": rows_by_stem[rec["stem"]],
            })
    return out

def _ablation_summary(case_rows: list[dict[str, Any]], ablation_param: str) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for value in sorted({float(r["param_value"]) for r in case_rows}):
        group = [r for r in case_rows if float(r["param_value"]) == value]
        row: dict[str, Any] = {
            "ablation_param": ablation_param, "param_value": value, "n": len(group)
        }
        for metric in ("psnr_mask", "ssim_mask", "lpips_mask", "runtime_seconds"):
            mean, std = _mean_std([float(r[metric]) for r in group])
            row[f"{metric}_mean"], row[f"{metric}_std"] = mean, std
        summary.append(row)
    return summary

def _save_ablation(
    prefix: str, per_case: list[dict[str, Any]],
    summary: list[dict[str, Any]], title: str,
) -> None:
    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(ABLATION_DIR / f"ablation_{prefix}.csv", per_case, ABLATION_FIELDS)
    sum_fields = ["ablation_param", "param_value", "n"] + [
        f"{m}_{s}" for m in ("psnr_mask", "ssim_mask", "lpips_mask", "runtime_seconds")
        for s in ("mean", "std")
    ]
    _write_csv(ABLATION_DIR / f"ablation_{prefix}_summary.csv", summary, sum_fields)
    try:
        import pandas as pd

        plot_ablation(
            pd.DataFrame(summary), "param_value",
            ABLATION_DIR / f"ablation_{prefix}.png", title=title,
        )
    except Exception as exc:
        logger.warning("Failed to create the ablation plot: %s", exc)

def sd_ablation_visual_path(
    ablation_param: str, stem: str, value: float, mask_pct: int = 25
) -> Path:
    """Deterministic path for a cached SD ablation result image."""
    token = f"{float(value):g}".replace(".", "p").replace("-", "m")
    return ABLATION_DIR / "visuals" / f"sd_{ablation_param}_{stem}_r{int(mask_pct)}_{token}.png"

def run_telea_ablation(
    rows: list[dict[str, str]], mask_records: list[dict[str, Any]],
    radii: Sequence[int] = (1, 3, 7, 15, 25), max_images: int = 3, save: bool = True,
) -> list[dict[str, Any]]:
    """Telea radius ablation on 25% masks."""
    cases = _select_representative_cases(rows, mask_records, max_images=max_images, mask_pct=25)
    if not cases:
        logger.warning("Telea ablation skipped: there are no 25%% mask cases.")
        return []
    lpips_model = LPIPSMetric()
    per_case: list[dict[str, Any]] = []
    for case in cases:
        gt, mask = load_rgb(case["image_path"]), load_mask(case["mask_path"])
        for radius in radii:
            result, elapsed = inpaint_telea(gt, mask, radius=int(radius))
            values = compute_all_metrics(result, gt, mask, lpips_model=lpips_model)
            per_case.append({
                "stem": case["stem"], "filename": case["filename"], "mask_pct": 25,
                "ablation_param": "inpaint_radius", "param_value": int(radius),
                "psnr_mask": values["psnr_mask"], "ssim_mask": values["ssim_mask"],
                "lpips_mask": values["lpips_mask"], "runtime_seconds": elapsed,
            })
    summary = _ablation_summary(per_case, "inpaint_radius")
    if save:
        _save_ablation("telea", per_case, summary, "Telea radius ablation (25% mask)")
    logger.info("Telea ablation complete: %d cases x %d radii.", len(cases), len(radii))
    return per_case

def run_sd_ablation(
    rows: list[dict[str, str]], mask_records: list[dict[str, Any]],
    ablation_param: str = "num_inference_steps", values: Sequence[float] | None = None,
    max_images: int = 3, save: bool = True, warmup: bool = False, seed: int = SEED,
) -> list[dict[str, Any]]:
    """SD Inpainting ablation (steps or guidance_scale) on 25% masks."""
    if values is None:
        values = (5, 15, 25, 50) if ablation_param == "num_inference_steps" else (1.0, 3.5, 7.5, 12.0)
    cases = _select_representative_cases(rows, mask_records, max_images=max_images, mask_pct=25)
    if not cases:
        logger.warning("SD ablation skipped: there are no 25%% mask cases.")
        return []
    lpips_model = LPIPSMetric()
    inpainter = StableDiffusionInpainter()
    inpainter.load()
    if warmup:
        inpainter.warmup()
    per_case: list[dict[str, Any]] = []
    try:
        for case in cases:
            gt, mask = load_rgb(case["image_path"]), load_mask(case["mask_path"])
            prompt = case["meta"].get("sd_prompt") or DEFAULT_SD_PROMPT
            for value in values:
                kwargs: dict[str, Any] = {
                    "prompt": prompt, "negative_prompt": DEFAULT_SD_NEGATIVE_PROMPT, "seed": seed,
                }
                if ablation_param == "guidance_scale":
                    kwargs.update(guidance_scale=float(value), num_inference_steps=SD_DEFAULT_STEPS)
                else:
                    kwargs.update(num_inference_steps=int(value), guidance_scale=SD_DEFAULT_GUIDANCE)
                result, elapsed = inpainter.inpaint(gt, mask, **kwargs)
                save_rgb(result, sd_ablation_visual_path(ablation_param, case["stem"], float(value)))
                values_m = compute_all_metrics(result, gt, mask, lpips_model=lpips_model)
                per_case.append({
                    "stem": case["stem"], "filename": case["filename"], "mask_pct": 25,
                    "ablation_param": ablation_param, "param_value": float(value),
                    "psnr_mask": values_m["psnr_mask"], "ssim_mask": values_m["ssim_mask"],
                    "lpips_mask": values_m["lpips_mask"], "runtime_seconds": elapsed,
                })
                logger.info(
                    "  SD ablation %s=%s %s: PSNR_mask=%.2f (%.2f s)",
                    ablation_param, value, case["stem"], values_m["psnr_mask"], elapsed,
                )
    finally:
        inpainter.unload()
    summary = _ablation_summary(per_case, ablation_param)
    if save:
        _save_ablation(
            "sd", per_case, summary,
            f"SD Inpainting ablation — {ablation_param} (25% mask)",
        )
    return per_case

def generate_failure_candidates(
    rows: list[dict[str, str]], mask_records: list[dict[str, Any]],
    per_image: list[dict[str, Any]], top_n: int = 6,
) -> list[dict[str, Any]]:
    """Select worst cases and save panels/zooms; narrative columns remain empty."""
    if not per_image:
        logger.warning("Failure candidates skipped: there are no metric results yet.")
        return []
    rec_lookup = {(rec["stem"], int(rec["mask_pct"])): rec for rec in mask_records}
    valid = [r for r in per_image if math.isfinite(float(r.get("psnr_mask", float("nan"))))]
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()

    def add(row: dict[str, Any], criterion: str) -> None:
        key = (row["stem"], int(row["mask_pct"]), row["method"])
        if key not in seen and len(candidates) < top_n:
            seen.add(key)
            candidates.append({"row": row, "criterion": criterion})

    for row in sorted(valid, key=lambda r: float(r["psnr_mask"]))[:2]:
        add(row, "lowest_mask_psnr")
    for row in sorted(valid, key=lambda r: float(r["lpips_mask"]), reverse=True)[:2]:
        add(row, "highest_mask_lpips")
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in valid:
        grouped.setdefault((row["stem"], int(row["mask_pct"])), []).append(row)
    gaps: list[tuple[float, dict[str, Any]]] = []
    for group in grouped.values():
        psnrs = [float(r["psnr_mask"]) for r in group]
        if len(psnrs) >= 2:
            worst = min(group, key=lambda r: float(r["psnr_mask"]))
            gaps.append((max(psnrs) - min(psnrs), worst))
    for _, worst in sorted(gaps, key=lambda item: item[0], reverse=True)[:2]:
        add(worst, "largest_inter_method_gap")
    for row in sorted(valid, key=lambda r: float(r["lpips_mask"]), reverse=True):
        if len(candidates) >= top_n:
            break
        add(row, "additional_candidate")
    output_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates, start=1):
        row = item["row"]
        stem, pct, method = row["stem"], int(row["mask_pct"]), row["method"]
        rec = rec_lookup.get((stem, pct))
        if rec is None:
            continue
        gt_path = PROCESSED_DIR / f"{stem}.png"
        pred_path, mask_path = prediction_path(method, stem, pct), Path(rec["mask_path"])
        if not (gt_path.exists() and pred_path.exists() and mask_path.exists()):
            continue
        gt, pred, mask = load_rgb(gt_path), load_rgb(pred_path), load_mask(mask_path)
        fig_path = FAILURE_DIR / f"failure_{idx:02d}_{stem}_r{pct}_{method}.png"
        save_failure_case(
            masked_input_image(gt, mask), pred, gt, mask, fig_path,
            method_label=METHOD_LABELS.get(method, method),
            title=(
                f"Failure candidate #{idx}: {stem} r{pct}% — "
                f"{METHOD_LABELS.get(method, method)} ({item['criterion']})"
            ),
        )
        output_rows.append({
            "rank": idx, "criterion": item["criterion"], "stem": stem,
            "filename": row["filename"], "mask_pct": pct, "method": method,
            "psnr_mask": row["psnr_mask"], "ssim_mask": row["ssim_mask"],
            "lpips_mask": row["lpips_mask"], "runtime_seconds": row["runtime_seconds"],
            "theoretical_cause": "", "proposed_fix": "", "figure_path": str(fig_path),
        })
    _write_csv(FAILURE_CSV_PATH, output_rows, FAILURE_FIELDS)
    logger.info("Failure candidates saved: %d (see %s).", len(output_rows), FAILURE_CSV_PATH)
    return output_rows

def run_reproduce(args: argparse.Namespace) -> int:
    """Run the full deterministic reproduction pipeline."""
    set_global_seed(SEED)
    ensure_dirs()
    methods = list(METHODS)
    if getattr(args, "skip_lama", False):
        methods = [m for m in methods if m != "lama"]
    if getattr(args, "skip_sd", False):
        methods = [m for m in methods if m != "sd"]
    rows, mask_records, _ = prepare_and_generate_masks(max_images=args.max_images)
    if not rows or not mask_records:
        print(
            "data/raw/ contains no photos yet. Place original photos in data/raw/ and "
            "run `python run_all.py` again. See README.md for filename conventions."
        )
        return 0
    run_inpainting(
        rows, mask_records, methods=methods,
        force_rerun=bool(args.force_rerun), warmup=bool(args.warmup),
    )
    per_image, _ = evaluate_dataset(rows, mask_records, methods=methods)
    if not per_image:
        logger.error("No predictions were successfully evaluated.")
        return 1
    generate_qualitative_outputs(rows, mask_records, per_image, methods=methods)
    if not args.skip_ablation:
        run_telea_ablation(rows, mask_records, radii=(1, 3, 7, 15, 25), max_images=args.ablation_images)
        if "sd" in methods:
            run_sd_ablation(
                rows, mask_records, ablation_param="num_inference_steps",
                values=(5, 15, 25, 50), max_images=args.ablation_images,
                warmup=bool(args.warmup),
            )
        else:
            logger.info("SD ablation skipped because --skip-sd is active.")
    generate_failure_candidates(rows, mask_records, per_image, top_n=6)
    print("\n=== Reproduction Summary ===")
    print(f"Photos processed : {len(rows)}")
    print(f"Methods          : {', '.join(methods)}")
    print(f"Metrics table    : {METRICS_PER_IMAGE_PATH}")
    print(f"Summary CSV      : {METRICS_SUMMARY_PATH}")
    print(f"Summary MD       : {METRICS_SUMMARY_MD_PATH}")
    print(f"Grids & zooms    : {GRIDS_DIR} | {ZOOMS_DIR}")
    print(f"Ablation         : {ABLATION_DIR}")
    print(f"Failure cases    : {FAILURE_CSV_PATH}")
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Self-contained image inpainting experiment pipeline: Telea, LaMa, and "
            "Stable Diffusion Inpainting with 10/25/40% square masks."
        )
    )
    parser.add_argument("--warmup", action="store_true", help="Perform one warm-up before inference.")
    parser.add_argument("--reproduce", action="store_true", help="Full reproduction mode (default).")
    parser.add_argument("--skip-sd", action="store_true", help="Skip SD Inpainting (smoke tests only).")
    parser.add_argument("--skip-lama", action="store_true", help="Skip LaMa (smoke tests only).")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip ablation (smoke tests only).")
    parser.add_argument("--max-images", type=int, default=None, help="Limit the number of photos (smoke tests only).")
    parser.add_argument("--ablation-images", type=int, default=3, help="Number of photos used for ablation.")
    parser.add_argument("--force-rerun", action="store_true", help="Ignore the prediction cache and rerun.")
    parser.add_argument("--download-models", action="store_true", help="Download and cache LaMa and Stable Diffusion Inpainting weights in weights/.")
    parser.add_argument("--lama-only", action="store_true", help="With --download-models: download LaMa only.")
    parser.add_argument("--sd-only", action="store_true", help="With --download-models: download SD Inpainting only.")
    parser.add_argument("--force", action="store_true", help="With --download-models: re-download existing files.")
    parser.add_argument(
        "--sd-model-id", default=None,
        help=f"Alternative Hugging Face repository with --download-models (default: {SD_MODEL_ID}).",
    )
    return parser

def _run_download_mode(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.lama_only and args.sd_only:
        parser.error("--lama-only and --sd-only cannot be used together.")
    ensure_dirs()
    ok = True
    if not args.sd_only:
        try:
            download_lama(force=args.force)
        except Exception as exc:
            ok = False
            print(f"[ERROR] LaMa: {exc}", file=sys.stderr)
            print(
                "Alternative: install the `simple-lama-inpainting` package (primary loader) "
                "or place big-lama.pt manually in weights/.",
                file=sys.stderr,
            )
    if not args.lama_only:
        try:
            download_sd(force=args.force, model_id=args.sd_model_id)
        except Exception as exc:
            ok = False
            print(f"[ERROR] SD Inpainting: {exc}", file=sys.stderr)
    return 0 if ok else 1

def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
    )
    if args.download_models:
        return _run_download_mode(args, parser)
    return run_reproduce(args)

if __name__ == "__main__":
    sys.exit(main())
