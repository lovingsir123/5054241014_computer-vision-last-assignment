#!/usr/bin/env python3
"""CLI entry point and self-contained pipeline for CPMK 4 Image Inpainting.

Two primary modes:
1. Full reproduction mode (default):
   python run_all.py
   Runs audit -> preprocessing -> 10/25/40% masks -> Telea/LaMa/SD ->
   quantitative evaluation -> grids/zooms -> blind survey -> ablation -> failure cases.
2. Live-demo mode for unseen input from the lecturer:
   python run_all.py --demo --image ... --mask ... [--gt ...]

Model weights can be downloaded with:
   python run_all.py --download-models [--lama-only | --sd-only] [--force]

This module is self-contained and mirrors the pipeline embedded in the root
notebook 5054241014_computer-vision-last-assignment.ipynb one-to-one.
"""

from __future__ import annotations

import argparse
import csv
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

try:  # pragma: no cover - depends on an optional package
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:  # pragma: no cover
    pass

ROOT_DIR = Path(__file__).resolve().parent
logger = logging.getLogger("cpmk4")


# ---------------------------------------------------------------------------
# Assignment identity
# ---------------------------------------------------------------------------
NRP = "5054241014"
D3 = int(NRP[-1])          # 0 -> square mask variation
D2 = int(NRP[-2])          # 1 -> 1 mod 3 = 1 -> Stable Diffusion Inpainting
D1 = int(NRP[-3])          # 4 -> even -> Track I: Image Inpainting
TRACK = "Track I — Image Inpainting"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Mandatory experimental variation (D3 = 0): square masks of 10%, 25%, 40%
# ---------------------------------------------------------------------------
MASK_RATIOS: tuple[float, ...] = (0.10, 0.25, 0.40)
MASK_PERCENTAGES: tuple[int, ...] = (10, 25, 40)

# ---------------------------------------------------------------------------
# Project paths (relative to the repository root)
# ---------------------------------------------------------------------------
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MASKS_DIR = DATA_DIR / "masks"
UNSEEN_DEMO_DIR = DATA_DIR / "unseen_demo"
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
SURVEY_DIR = OUTPUTS_DIR / "survey"
SURVEY_IMAGES_DIR = SURVEY_DIR / "images"

WEIGHTS_DIR = ROOT_DIR / "weights"
LAMA_WEIGHTS_PATH = WEIGHTS_DIR / "big-lama.pt"
SD_LOCAL_DIR = WEIGHTS_DIR / "sd-inpainting"

# ---------------------------------------------------------------------------
# Data and mask constants
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic"}
MAX_SIDE = 768                 # longest side of the working image (512–1024)
ROUND_MULTIPLE = 8             # LaMa and the Stable Diffusion VAE require multiples of 8
MASK_HOLE_VALUE = 255          # white = hole to be inpainted
MASK_KEEP_VALUE = 0            # black = original pixel to be preserved

# ---------------------------------------------------------------------------
# Inpainting hyperparameters
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Method names and display order
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Metadata manifest columns
# ---------------------------------------------------------------------------
METADATA_COLUMNS: tuple[str, ...] = (
    "filename",
    "is_external",
    "has_nrp_frame",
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
    """Create all working directories when absent, without modifying data/raw/."""
    for path in (
        RAW_DIR,
        PROCESSED_DIR,
        MASKS_DIR,
        UNSEEN_DEMO_DIR,
        PREDICTIONS_DIR,
        TABLES_DIR,
        GRIDS_DIR,
        ZOOMS_DIR,
        FAILURE_DIR,
        ABLATION_DIR,
        SURVEY_IMAGES_DIR,
        WEIGHTS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int = SEED) -> None:
    """Fix the global seed for random, NumPy, and PyTorch, when installed.

    This call is performed at the start of each script or notebook session so
    that masks, diffusion sampling, and augmentations are reproducible.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def make_torch_generator(device: Any = "cpu", seed: int = SEED) -> Any:
    """Create a deterministic torch.Generator for the diffusion pipeline."""
    import torch

    device_type = getattr(device, "type", str(device))
    generator_device = "cuda" if device_type == "cuda" else "cpu"
    generator = torch.Generator(device=generator_device)
    generator.manual_seed(int(seed))
    return generator


def detect_device() -> str:
    """Select the best available device in the order cuda -> mps -> cpu."""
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
    """Resolve an explicit device or fall back to the automatic detection order."""
    import torch

    if device is None:
        return torch.device(detect_device())
    return torch.device(device)


# ---------------------------------------------------------------------------
# Raw data audit, metadata, and non-destructive preprocessing
#
# Important rules:
# - data/raw/ is READ-ONLY. Original files and their EXIF metadata are never
#   modified or overwritten.
# - Lossless working copies (PNG) are stored in data/processed/.
# - Filename conventions:
#   * prefix "ext_"  -> external comparison data;
#   * suffix "_nrp"  -> NRP + date verification frame for its parent photo;
#   * all other files -> primary personal photos.
# ---------------------------------------------------------------------------

# Register HEIC support when the optional package is available.
try:  # pragma: no cover - depends on an optional package
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:  # pragma: no cover
    pass


# ---------------------------------------------------------------------------
# Filename conventions
# ---------------------------------------------------------------------------
def is_supported_image(path: Path) -> bool:
    """Return True when the file extension is supported (case-insensitive)."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def is_nrp_frame(path: Path) -> bool:
    """Return True when the filename ends with "_nrp" before the extension."""
    return path.stem.lower().endswith("_nrp")


def is_external(path: Path) -> bool:
    """Return True when the filename starts with "ext_" (external data)."""
    return path.stem.lower().startswith("ext_")


def parent_stem_for_nrp(path: Path) -> str:
    """Return the parent photo stem for a "_nrp" frame."""
    stem = path.stem
    return stem[:-4] if stem.lower().endswith("_nrp") else stem


def _list_image_files(folder: Path) -> list[Path]:
    """List image files (non-recursive), sorted, excluding hidden files."""
    if not folder.exists():
        return []
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and is_supported_image(p)
    ]
    return sorted(files, key=lambda p: p.name.lower())


def discover_raw_files(raw_dir: Path | str = RAW_DIR) -> dict[str, Any]:
    """Scan data/raw/ and group primary photos, external data, and NRP frames."""
    raw_dir = Path(raw_dir)
    all_files = _list_image_files(raw_dir)
    nrp_frames = [p for p in all_files if is_nrp_frame(p)]
    primary_files = [p for p in all_files if not is_nrp_frame(p)]
    nrp_base_map: dict[str, list[Path]] = {}
    for frame in nrp_frames:
        nrp_base_map.setdefault(parent_stem_for_nrp(frame).lower(), []).append(frame)
    primary_by_stem = {p.stem.lower(): p for p in primary_files}

    # Pair each _nrp frame with a parent photo that actually exists.
    paired: dict[str, list[Path]] = {}
    unmatched_nrp: list[Path] = []
    for base, frames in nrp_base_map.items():
        if base in primary_by_stem:
            paired[base] = frames
        else:
            unmatched_nrp.extend(frames)

    return {
        "all_files": all_files,
        "primary_files": primary_files,
        "nrp_frames": nrp_frames,
        "paired_nrp": paired,
        "unmatched_nrp": sorted(unmatched_nrp, key=lambda p: p.name.lower()),
    }


# ---------------------------------------------------------------------------
# Non-destructive EXIF audit
# ---------------------------------------------------------------------------
def _to_text(value: Any) -> str:
    """Convert an EXIF value (bytes/str/tuple) into CSV-safe text."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore").strip("\x00 ").strip()
    if isinstance(value, (tuple, list)):
        return " ".join(_to_text(v) for v in value).strip()
    return str(value).strip("\x00 ").strip()


def inspect_image(path: Path | str) -> dict[str, Any]:
    """Read EXIF metadata and image dimensions without modifying the original.

    The returned width and height already account for Orientation tags (5–8)
    so that they match the orientation displayed by a phone gallery.
    """
    from PIL import Image

    path = Path(path)
    info: dict[str, Any] = {
        "filename": path.name,
        "width": 0,
        "height": 0,
        "exif_present": False,
        "camera_make": "",
        "camera_model": "",
        "date_taken": "",
        "orientation": 1,
        "file_size_bytes": path.stat().st_size if path.exists() else 0,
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
            # DateTimeOriginal may be located in the Exif sub-IFD.
            if not date_taken:
                try:
                    exif_ifd = exif.get_ifd(0x8769)
                    date_taken = _to_text(exif_ifd.get(36867))
                except Exception:
                    pass
            if orientation in (5, 6, 7, 8):
                width, height = height, width
            camera_model = " ".join(part for part in (make, model) if part).strip()
            info.update(
                {
                    "width": int(width),
                    "height": int(height),
                    "exif_present": bool(camera_model or date_taken or orientation != 1),
                    "camera_make": make,
                    "camera_model": camera_model,
                    "date_taken": date_taken,
                    "orientation": orientation,
                }
            )
    except Exception as exc:
        logger.warning("Failed to read EXIF for %s: %s", path.name, exc)
    return info


# ---------------------------------------------------------------------------
# Metadata manifest (data/metadata.csv)
# ---------------------------------------------------------------------------
def parse_bool(value: Any) -> bool:
    """Convert a CSV or boolean value into a Python bool."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def write_metadata_template(path: Path | str = METADATA_TEMPLATE_PATH) -> None:
    """Write the CSV template (header only) when it does not exist yet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(METADATA_COLUMNS))
        writer.writeheader()


def load_metadata(path: Path | str = METADATA_PATH) -> list[dict[str, str]]:
    """Read data/metadata.csv as a list of string dictionaries."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for raw in reader:
            row = {col: (raw.get(col) or "").strip() for col in METADATA_COLUMNS}
            rows.append(row)
    return rows


def save_metadata(
    rows: Iterable[dict[str, Any]], path: Path | str = METADATA_PATH
) -> None:
    """Save the metadata manifest deterministically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(METADATA_COLUMNS))
        writer.writeheader()
        for row in rows:
            clean = {col: row.get(col, "") for col in METADATA_COLUMNS}
            writer.writerow(clean)


def build_metadata_row(
    path: Path,
    has_nrp_frame: bool,
    raw_dir: Path | str = RAW_DIR,
) -> dict[str, Any]:
    """Build an initial metadata row for one primary photo."""
    info = inspect_image(path)
    return {
        "filename": path.name,
        "is_external": is_external(path),
        "has_nrp_frame": bool(has_nrp_frame),
        "exif_present": bool(info["exif_present"]),
        "camera_model": info["camera_model"],
        "date_taken": info["date_taken"],
        "width": info["width"],
        "height": info["height"],
        "tag_textured": False,
        "tag_cuts_structure": False,
        "mask_anchor": DEFAULT_MASK_ANCHOR,
        "mask_cx_norm": "",
        "mask_cy_norm": "",
        "sd_prompt": DEFAULT_SD_PROMPT_METADATA,
        "notes": "",
    }


def sync_metadata(
    raw_dir: Path | str = RAW_DIR,
    metadata_path: Path | str = METADATA_PATH,
) -> list[dict[str, str]]:
    """Synchronise new files into the metadata without overwriting manual annotations.

    Manual columns (tag_textured, tag_cuts_structure, mask_anchor,
    mask_cx_norm, mask_cy_norm, sd_prompt, notes) are preserved for existing
    files. Automatic columns (EXIF, dimensions, NRP status) are refreshed from
    the latest file state.
    """
    write_metadata_template()
    discovered = discover_raw_files(raw_dir)
    primary_files = discovered["primary_files"]
    existing_rows = load_metadata(metadata_path)
    existing_by_name = {row["filename"]: row for row in existing_rows}

    if not primary_files and existing_rows:
        # Do not delete the manifest when data/raw/ is temporarily empty.
        logger.warning(
            "data/raw/ is empty; the existing metadata.csv is kept unchanged."
        )
        return existing_rows

    auto_columns = {
        "is_external",
        "has_nrp_frame",
        "exif_present",
        "camera_model",
        "date_taken",
        "width",
        "height",
    }
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in primary_files:
        fresh = build_metadata_row(
            path, has_nrp_frame=path.stem.lower() in discovered["paired_nrp"], raw_dir=raw_dir
        )
        old = existing_by_name.get(path.name)
        if old is None:
            rows.append(fresh)
        else:
            merged = dict(old)
            for col in auto_columns:
                merged[col] = fresh[col]
            # Give empty manual columns safe default values.
            if not merged.get("mask_anchor"):
                merged["mask_anchor"] = DEFAULT_MASK_ANCHOR
            if not merged.get("sd_prompt"):
                merged["sd_prompt"] = DEFAULT_SD_PROMPT_METADATA
            rows.append(merged)
        seen.add(path.name)

    # Preserve previous entries whose files are temporarily absent.
    for old in existing_rows:
        if old["filename"] not in seen:
            rows.append(old)

    save_metadata(rows, metadata_path)
    return [{k: str(v) for k, v in row.items()} for row in rows]


# ---------------------------------------------------------------------------
# Raw folder audit
# ---------------------------------------------------------------------------
def audit_raw_folder(raw_dir: Path | str = RAW_DIR) -> dict[str, Any]:
    """Perform a complete audit of data/raw/: counts, EXIF, NRP pairs, warnings."""
    discovered = discover_raw_files(raw_dir)
    primary = discovered["primary_files"]
    personal = [p for p in primary if not is_external(p)]
    external = [p for p in primary if is_external(p)]
    nrp_frames = discovered["nrp_frames"]

    missing_exif: list[str] = []
    missing_nrp: list[str] = []
    records: list[dict[str, Any]] = []
    for path in primary:
        info = inspect_image(path)
        has_nrp = path.stem.lower() in discovered["paired_nrp"]
        info["is_external"] = is_external(path)
        info["has_nrp_frame"] = has_nrp
        records.append(info)
        if not info["exif_present"]:
            missing_exif.append(path.name)
        if not has_nrp:
            missing_nrp.append(path.name)

    warnings: list[str] = []
    if not primary:
        warnings.append(
            "data/raw/ is empty. Place original photos (JPG/PNG/HEIC) in data/raw/; "
            "see README.md for filename conventions."
        )
    if len(personal) < 10:
        warnings.append(
            f"Only {len(personal)} personal photos found; the minimum target is 10."
        )
    if missing_exif:
        warnings.append(
            "Photos without EXIF (possibly stripped by a messaging application): "
            + ", ".join(missing_exif)
        )
    if missing_nrp:
        warnings.append(
            "Photos without an _nrp verification frame: " + ", ".join(missing_nrp)
        )
    if discovered["unmatched_nrp"]:
        warnings.append(
            "_nrp frames without a parent photo: "
            + ", ".join(p.name for p in discovered["unmatched_nrp"])
        )

    return {
        "raw_dir": str(Path(raw_dir)),
        "total_primary": len(primary),
        "personal_count": len(personal),
        "external_count": len(external),
        "nrp_frame_count": len(nrp_frames),
        "paired_nrp_count": len(discovered["paired_nrp"]),
        "unmatched_nrp": [p.name for p in discovered["unmatched_nrp"]],
        "missing_exif": missing_exif,
        "missing_nrp": missing_nrp,
        "warnings": warnings,
        "records": records,
    }


def validate_hard_case_tags(rows: list[dict[str, Any]]) -> list[str]:
    """Return warnings when the hard-case annotations are insufficient."""
    warnings: list[str] = []
    textured = sum(parse_bool(r.get("tag_textured")) for r in rows)
    cuts = sum(parse_bool(r.get("tag_cuts_structure")) for r in rows)
    if textured < 2:
        warnings.append(
            f"tag_textured currently has {textured}; at least 2 textured photos are recommended."
        )
    if cuts < 1:
        warnings.append(
            f"tag_cuts_structure currently has {cuts}; at least 1 photo whose mask "
            "cuts across a structure is recommended."
        )
    return warnings


# ---------------------------------------------------------------------------
# Non-destructive preprocessing
# ---------------------------------------------------------------------------
def load_image_rgb(path: Path | str) -> Any:
    """Load an image as a uint8 RGB array with EXIF orientation applied."""
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8).copy()


def round_to_multiple(value: int, multiple: int = ROUND_MULTIPLE) -> int:
    """Round a dimension to the nearest multiple (at least one multiple)."""
    return max(multiple, int(round(value / multiple)) * multiple)


def target_size(
    width: int, height: int, max_side: int = MAX_SIDE, multiple: int = ROUND_MULTIPLE
) -> tuple[int, int]:
    """Compute the working size (W, H) with the longest side <= max_side."""
    scale = min(1.0, float(max_side) / float(max(width, height)))
    new_w = round_to_multiple(int(round(width * scale)), multiple)
    new_h = round_to_multiple(int(round(height * scale)), multiple)
    return new_w, new_h


def preprocess_image(
    src_path: Path | str,
    processed_dir: Path | str = PROCESSED_DIR,
    max_side: int = MAX_SIDE,
) -> dict[str, Any]:
    """Create a lossless PNG working copy (EXIF-transposed, multiple of 8).

    The original file in data/raw/ is only read. The function returns a
    summary of the original and processed sizes so it can be logged in the
    notebook.
    """
    import numpy as np
    from PIL import Image, ImageOps

    src_path = Path(src_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / f"{src_path.stem}.png"

    with Image.open(src_path) as im:
        oriented = ImageOps.exif_transpose(im).convert("RGB")
        original_size = oriented.size
        new_w, new_h = target_size(oriented.width, oriented.height, max_side=max_side)
        resized = oriented.resize((new_w, new_h), Image.Resampling.LANCZOS)
        resized.save(out_path, format="PNG")

    return {
        "filename": src_path.name,
        "stem": src_path.stem,
        "processed_path": str(out_path),
        "original_width": int(original_size[0]),
        "original_height": int(original_size[1]),
        "processed_width": int(new_w),
        "processed_height": int(new_h),
        "resized": (new_w, new_h) != original_size,
    }


def prepare_dataset(
    raw_dir: Path | str = RAW_DIR,
    metadata_path: Path | str = METADATA_PATH,
    processed_dir: Path | str = PROCESSED_DIR,
    max_side: int = MAX_SIDE,
) -> dict[str, Any]:
    """Audit the raw data, synchronise metadata, and preprocess all primary photos."""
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
            "No photos found in %s. Preprocessing is skipped; populate the folder "
            "and rerun Section 1.",
            raw_dir,
        )
    return {
        "audit": audit,
        "metadata": rows,
        "tag_warnings": tag_warnings,
        "processed": processed,
        "warnings": audit["warnings"] + tag_warnings,
    }


def get_processed_path(stem: str, processed_dir: Path | str = PROCESSED_DIR) -> Path:
    """Return the PNG working copy path for a photo stem."""
    return Path(processed_dir) / f"{stem}.png"
# ---------------------------------------------------------------------------
# Accurate square mask generator (10%, 25%, 40%) and mask visual utilities
#
# Project-wide binary convention:
# - 255 (white) = hole / region to be inpainted;
# - 0   (black) = known pixel to be preserved.
#
# Target area: A_mask = r * H * W, so the square side length is
# s = round(sqrt(r * H * W)). The actual ratio is always recorded because of
# pixel rounding and clamping on highly elongated images.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Mask generation
# ---------------------------------------------------------------------------
def square_side_for_ratio(height: int, width: int, ratio: float) -> int:
    """Compute the target square side length and apply a safe clamp."""
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive.")
    if not (0.0 < ratio <= 1.0):
        raise ValueError("The mask ratio must lie in the interval (0, 1].")
    side = int(round(math.sqrt(float(ratio) * float(height) * float(width))))
    side = max(1, min(side, int(height), int(width)))
    return side


def _top_left_from_anchor(
    height: int,
    width: int,
    side: int,
    anchor: str,
    cx_norm: float | None = None,
    cy_norm: float | None = None,
    rng: Any | None = None,
) -> tuple[int, int]:
    """Determine the top-left coordinate of the square from the anchor type."""
    max_x = width - side
    max_y = height - side
    anchor = (anchor or "center").lower()
    if anchor == "center":
        return (max_x // 2, max_y // 2)
    if anchor == "top_left":
        return (0, 0)
    if anchor == "top_right":
        return (max_x, 0)
    if anchor == "bottom_left":
        return (0, max_y)
    if anchor == "bottom_right":
        return (max_x, max_y)
    if anchor == "random_seeded":
        if rng is None:
            rng = __import__("numpy").random.default_rng(SEED)
        x0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
        y0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        return (x0, y0)
    if anchor == "custom":
        if cx_norm is None or cy_norm is None:
            raise ValueError("anchor='custom' requires mask_cx_norm and mask_cy_norm.")
        cx = float(cx_norm) * width
        cy = float(cy_norm) * height
        x0 = int(round(cx - side / 2.0))
        y0 = int(round(cy - side / 2.0))
        return (max(0, min(x0, max_x)), max(0, min(y0, max_y)))
    raise ValueError(f"Unknown anchor: {anchor!r}")


def make_square_mask(
    height: int,
    width: int,
    ratio: float,
    anchor: str = DEFAULT_MASK_ANCHOR,
    cx_norm: float | None = None,
    cy_norm: float | None = None,
    seed: int = SEED,
) -> Any:
    """Create a uint8 square mask (H, W) with value 255 inside the hole.

    Parameters
    ----------
    height, width : image dimensions.
    ratio : target area fraction relative to the total image area (e.g. 0.10).
    anchor : center / top_left / top_right / bottom_left / bottom_right /
             random_seeded / custom.
    cx_norm, cy_norm : normalised centre coordinates in [0, 1] for custom.
    seed : seed for the ``random_seeded`` anchor.
    """
    import numpy as np

    side = square_side_for_ratio(height, width, ratio)
    rng = np.random.default_rng(int(seed))
    x0, y0 = _top_left_from_anchor(
        height, width, side, anchor, cx_norm=cx_norm, cy_norm=cy_norm, rng=rng
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0 : y0 + side, x0 : x0 + side] = MASK_HOLE_VALUE
    return mask


def mask_actual_ratio(mask: Any) -> float:
    """Compute the actual mask area fraction (0..1) from pixels equal to 255."""
    import numpy as np

    mask_arr = np.asarray(mask)
    if mask_arr.size == 0:
        return 0.0
    return float(np.count_nonzero(mask_arr == MASK_HOLE_VALUE)) / float(mask_arr.size)


def generate_mask_bundle(
    height: int,
    width: int,
    stem: str,
    ratios: Iterable[float] = MASK_RATIOS,
    anchor: str = DEFAULT_MASK_ANCHOR,
    cx_norm: float | None = None,
    cy_norm: float | None = None,
    seed: int = SEED,
    mask_dir: Path | str = MASKS_DIR,
    save: bool = True,
) -> list[dict[str, Any]]:
    """Create and optionally save masks for all target ratios.

    Filenames follow ``<stem>_mask_<pct>.png``. Each record contains the
    actual ratio, square side length, and bounding box for verification.
    """
    import numpy as np
    from PIL import Image

    mask_dir = Path(mask_dir)
    if save:
        mask_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for idx, ratio in enumerate(ratios):
        pct = int(round(float(ratio) * 100))
        # The seed is derived deterministically per image and ratio for random anchors.
        derived_seed = int(seed) + idx * 101
        mask = make_square_mask(
            height,
            width,
            float(ratio),
            anchor=anchor,
            cx_norm=cx_norm,
            cy_norm=cy_norm,
            seed=derived_seed,
        )
        ys, xs = np.where(mask == MASK_HOLE_VALUE)
        x0, y0 = (int(xs.min()), int(ys.min())) if xs.size else (0, 0)
        x1, y1 = (int(xs.max()) + 1, int(ys.max()) + 1) if xs.size else (0, 0)
        path = mask_dir / f"{stem}_mask_{pct}.png"
        if save:
            Image.fromarray(mask, mode="L").save(path)
        records.append(
            {
                "stem": stem,
                "mask_ratio_target": float(ratio),
                "mask_pct": pct,
                "actual_ratio": mask_actual_ratio(mask),
                "actual_ratio_pct": mask_actual_ratio(mask) * 100.0,
                "side_px": int(x1 - x0),
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "anchor": anchor,
                "mask_path": str(path),
            }
        )
    return records


# ---------------------------------------------------------------------------
# Mask and crop utilities
# ---------------------------------------------------------------------------
def invert_mask(mask: Any) -> Any:
    """Invert the mask convention (255 <-> 0) for --mask-invert mode."""
    import numpy as np

    return (255 - np.asarray(mask, dtype=np.uint8)).astype(np.uint8)


def binarize_mask(mask: Any, threshold: int = 127) -> Any:
    """Ensure that the mask contains only values 0 and 255."""
    import numpy as np

    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return np.where(arr > threshold, MASK_HOLE_VALUE, MASK_KEEP_VALUE).astype(
        np.uint8
    )


def load_mask(path: Path | str, invert: bool = False) -> Any:
    """Load a grayscale mask, binarize it, and optionally invert it."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.uint8)
    mask = binarize_mask(arr)
    return invert_mask(mask) if invert else mask


def resize_mask_nearest(mask: Any, width: int, height: int) -> Any:
    """Resize a mask with nearest-neighbour interpolation to keep it binary."""
    from PIL import Image

    im = Image.fromarray(binarize_mask(mask), mode="L")
    if im.size == (width, height):
        return binarize_mask(mask)
    return binarize_mask(im.resize((width, height), Image.Resampling.NEAREST))


def mask_bbox(mask: Any, margin: int = 0, shape_hw: tuple[int, int] | None = None) -> tuple[int, int, int, int]:
    """Return the hole bounding box (x0, y0, x1, y1), optionally expanded by a margin."""
    import numpy as np

    mask_arr = binarize_mask(mask)
    h, w = shape_hw if shape_hw is not None else mask_arr.shape[:2]
    ys, xs = np.where(mask_arr == MASK_HOLE_VALUE)
    if xs.size == 0:
        return (0, 0, w, h)
    x0 = max(0, int(xs.min()) - margin)
    y0 = max(0, int(ys.min()) - margin)
    x1 = min(w, int(xs.max()) + 1 + margin)
    y1 = min(h, int(ys.max()) + 1 + margin)
    return (x0, y0, x1, y1)


def critical_crop_bbox(
    mask: Any, context: int = 48, min_size: int = 32
) -> tuple[int, int, int, int]:
    """Return a crop bounding box at the top-left mask corner with surrounding context.

    This is suitable for magnifying seam artefacts, colour bleeding, blur, or
    structural discontinuities near the mask boundary.
    """
    import numpy as np

    mask_arr = binarize_mask(mask)
    h, w = mask_arr.shape[:2]
    ys, xs = np.where(mask_arr == MASK_HOLE_VALUE)
    if xs.size == 0:
        return (0, 0, min(w, 2 * context), min(h, 2 * context))
    cx = int(xs.min())
    cy = int(ys.min())
    x0 = max(0, cx - context)
    y0 = max(0, cy - context)
    x1 = min(w, cx + context)
    y1 = min(h, cy + context)
    # Ensure the crop is large enough for visualisation and LPIPS.
    if x1 - x0 < min_size:
        x1 = min(w, x0 + min_size)
        x0 = max(0, x1 - min_size)
    if y1 - y0 < min_size:
        y1 = min(h, y0 + min_size)
        y0 = max(0, y1 - min_size)
    return (x0, y0, x1, y1)


def crop_array(image: Any, bbox: tuple[int, int, int, int]) -> Any:
    """Crop an HxWxC or HxW array according to a bounding box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = bbox
    return image[y0:y1, x0:x1]


def overlay_mask(
    image_rgb: Any, mask: Any, color: tuple[int, int, int] = (255, 40, 40), alpha: float = 0.45
) -> Any:
    """Blend a semi-transparent colour over the hole region for visualisation."""
    import numpy as np

    img = np.asarray(image_rgb, dtype=np.float32)
    m = binarize_mask(mask) == MASK_HOLE_VALUE
    color_arr = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    out = img.copy()
    out[m] = (1.0 - alpha) * img[m] + alpha * color_arr
    return np.clip(out, 0, 255).astype(np.uint8)


def masked_input_image(image_rgb: Any, mask: Any) -> Any:
    """Black out the hole region for the Input panel in qualitative evaluation."""
    import numpy as np

    out = np.asarray(image_rgb, dtype=np.uint8).copy()
    out[binarize_mask(mask) == MASK_HOLE_VALUE] = 0
    return out


def mask_metadata_for_file(
    row: dict[str, Any], default_anchor: str = DEFAULT_MASK_ANCHOR
) -> dict[str, Any]:
    """Safely read the anchor and custom coordinates from a metadata row."""
    anchor = str(row.get("mask_anchor") or default_anchor).strip() or default_anchor
    cx_norm = row.get("mask_cx_norm") or None
    cy_norm = row.get("mask_cy_norm") or None
    try:
        cx = float(cx_norm) if cx_norm not in (None, "") else None
    except (TypeError, ValueError):
        cx = None
    try:
        cy = float(cy_norm) if cy_norm not in (None, "") else None
    except (TypeError, ValueError):
        cy = None
    return {"anchor": anchor, "cx_norm": cx, "cy_norm": cy}
# ---------------------------------------------------------------------------
# Quantitative metrics: PSNR, SSIM, and LPIPS (full image and masked region)
#
# Design notes:
# - Masked PSNR is computed from the MSE restricted strictly to mask == 255.
# - Masked SSIM averages ssim_map over the mask pixels (not SSIM on the mask
#   bounding box), so the area outside the hole cannot influence the score.
# - LPIPS requires a 2D spatial patch; for the masked region, the mask
#   bounding box is cropped. The default backbone "alex" is faster than VGG.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------
def _validate_pair(pred: Any, gt: Any) -> tuple[Any, Any]:
    import numpy as np

    pred_arr = np.asarray(pred, dtype=np.float64)
    gt_arr = np.asarray(gt, dtype=np.float64)
    if pred_arr.shape != gt_arr.shape:
        raise ValueError(f"Prediction shape {pred_arr.shape} != ground truth shape {gt_arr.shape}.")
    return pred_arr, gt_arr


def psnr_full(pred: Any, gt: Any) -> float:
    """Full-image PSNR (dB): 10*log10(255^2 / MSE)."""
    import numpy as np

    pred_arr, gt_arr = _validate_pair(pred, gt)
    mse = float(np.mean((pred_arr - gt_arr) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0**2) / mse))


def psnr_masked(pred: Any, gt: Any, mask: Any) -> float:
    """PSNR (dB) computed only on hole pixels (mask == 255)."""
    import numpy as np

    pred_arr, gt_arr = _validate_pair(pred, gt)
    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3:
        mask_arr = mask_arr[..., 0]
    hole = mask_arr > 127
    if hole.shape != pred_arr.shape[:2]:
        raise ValueError("Mask shape does not match the image for masked PSNR.")
    if not np.any(hole):
        return float("nan")
    diff = pred_arr[hole] - gt_arr[hole]
    mse = float(np.mean(diff**2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0**2) / mse))


# ---------------------------------------------------------------------------
# SSIM
# ---------------------------------------------------------------------------
def _ssim_map(pred: Any, gt: Any) -> tuple[float, Any]:
    from skimage.metrics import structural_similarity

    pred_arr, gt_arr = _validate_pair(pred, gt)
    pred_u8 = pred_arr.astype(np_uint8())
    gt_u8 = gt_arr.astype(np_uint8())
    score, ssim_map = structural_similarity(
        pred_u8,
        gt_u8,
        channel_axis=-1,
        data_range=255,
        full=True,
    )
    return float(score), ssim_map


def np_uint8() -> Any:
    """Small helper that keeps NumPy imports lazy."""
    import numpy as np

    return np.uint8


def ssim_full(pred: Any, gt: Any) -> float:
    """Mean SSIM over the full image (RGB channels, data_range=255)."""
    score, _ = _ssim_map(pred, gt)
    return score


def ssim_masked(pred: Any, gt: Any, mask: Any) -> float:
    """Mean of ssim_map over hole pixels (mask == 255).

    In newer scikit-image versions, ssim_map may have an extra channel axis
    (H, W, 3); channel values are averaged per pixel before selecting by the
    mask so that the definition is consistent with full-image SSIM.
    """
    import numpy as np

    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3:
        mask_arr = mask_arr[..., 0]
    _, ssim_map = _ssim_map(pred, gt)
    if ssim_map.ndim == 3:
        ssim_map = np.mean(ssim_map, axis=-1)
    if ssim_map.shape != mask_arr.shape[:2]:
        raise ValueError("Mask shape does not match the SSIM map.")
    hole = mask_arr > 127
    if not np.any(hole):
        return float("nan")
    return float(np.mean(ssim_map[hole]))


# ---------------------------------------------------------------------------
# LPIPS
# ---------------------------------------------------------------------------
class LPIPSMetric:
    """LPIPS wrapper using the AlexNet backbone (project default)."""

    def __init__(self, backbone: str = LPIPS_BACKBONE, device: Any | None = None) -> None:
        self.backbone = backbone
        self.device = device
        self.model: Any = None

    def load(self) -> "LPIPSMetric":
        """Load the LPIPS model once."""
        if self.model is not None:
            return self
        import lpips
        import torch

        if self.device is None:
            self.device = torch.device(detect_device())
        elif isinstance(self.device, str):
            self.device = torch.device(self.device)

        # PyTorch >= 2.6 compatibility: the AlexNet weights bundled with the
        # lpips package use the legacy serialisation format and require
        # weights_only=False. The weights come from the installed Python
        # package (a trusted local source), not from an arbitrary download.
        original_load = torch.load

        def _compat_load(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        torch.load = _compat_load
        try:
            self.model = lpips.LPIPS(net=self.backbone, verbose=False)
        finally:
            torch.load = original_load
        self.model = self.model.to(self.device).eval()
        return self

    def _to_tensor(self, image: Any) -> Any:
        """Convert an HxWx3 uint8 RGB array to a [1,3,H,W] tensor in [-1,1]."""
        import numpy as np
        import torch

        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("LPIPS input must be an RGB image with shape (H, W, 3).")
        tensor = torch.from_numpy(arr / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device)

    def _distance(self, tensor_a: Any, tensor_b: Any) -> float:
        """Compute the LPIPS distance between two [1,3,H,W] tensors."""
        import torch

        min_side = min(tensor_a.shape[-2], tensor_a.shape[-1])
        if min_side < 32:
            target_h = max(32, tensor_a.shape[-2])
            target_w = max(32, tensor_a.shape[-1])
            tensor_a = torch.nn.functional.interpolate(
                tensor_a, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
            tensor_b = torch.nn.functional.interpolate(
                tensor_b, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
        with torch.inference_mode():
            value = self.model(tensor_a, tensor_b)
        return float(value.detach().mean().cpu().item())

    def full(self, pred: Any, gt: Any) -> float:
        """LPIPS over the full image (lower is better)."""
        self.load()
        return self._distance(self._to_tensor(pred), self._to_tensor(gt))

    def masked(self, pred: Any, gt: Any, mask: Any) -> float:
        """LPIPS on the mask bounding-box crop (lower is better)."""
        import numpy as np

        self.load()
        bbox = mask_bbox(mask, shape_hw=np.asarray(pred).shape[:2])
        x0, y0, x1, y1 = bbox
        pred_crop = np.asarray(pred)[y0:y1, x0:x1]
        gt_crop = np.asarray(gt)[y0:y1, x0:x1]
        if pred_crop.size == 0 or gt_crop.size == 0:
            return float("nan")
        return self._distance(self._to_tensor(pred_crop), self._to_tensor(gt_crop))


# ---------------------------------------------------------------------------
# Combined metrics
# ---------------------------------------------------------------------------
def compute_all_metrics(
    pred: Any,
    gt: Any,
    mask: Any,
    lpips_model: LPIPSMetric | None = None,
) -> dict[str, float]:
    """Compute all six metrics for one (prediction, GT, mask) triplet."""
    metric = lpips_model or LPIPSMetric()
    return {
        "psnr_full": psnr_full(pred, gt),
        "psnr_mask": psnr_masked(pred, gt, mask),
        "ssim_full": ssim_full(pred, gt),
        "ssim_mask": ssim_masked(pred, gt, mask),
        "lpips_full": metric.full(pred, gt),
        "lpips_mask": metric.masked(pred, gt, mask),
    }


class Timer:
    """Simple context manager for measuring elapsed time in seconds."""

    def __init__(self) -> None:
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.elapsed = time.perf_counter() - self._start


# ---------------------------------------------------------------------------
# Hardware and software information
# ---------------------------------------------------------------------------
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
                    kb = float(line.split()[1])
                    return round(kb / (1024**2), 2)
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
                gpus.append(
                    {
                        "name": props.name,
                        "vram_gb": round(props.total_memory / (1024**3), 2),
                        "cuda_capability": f"{props.major}.{props.minor}",
                    }
                )
            return gpus
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    gpus.append({"name": parts[0], "vram_gb": round(float(parts[1]) / 1024, 2)})
        except Exception:
            pass
    return gpus


def get_hardware_info() -> dict[str, Any]:
    """Collect OS, CPU, RAM, GPU, and library version specifications."""
    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        torch_version = "not installed"
        cuda_version = None
        cuda_available = False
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
            "torch": torch_version,
            "cuda_runtime": cuda_version,
            "opencv": _safe_version("opencv-python-headless")
            if _safe_version("opencv-python-headless") != "not installed"
            else _safe_version("opencv-python"),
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
    """Save hardware and software information to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = get_hardware_info()
    with path.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return info
# ---------------------------------------------------------------------------
# Inpainting wrapper 1 — Classical baseline: OpenCV Telea (Fast Marching Method)
#
# The Telea algorithm (2004) fills holes from the outer boundary inward using
# the Fast Marching Method (FMM). Each unknown pixel is updated as a weighted
# combination of known neighbours, where the weights depend on distance,
# gradient direction, and the distance level set. Because only local
# information around the hole is used, large textures and long structures are
# easily lost or blurred when the hole grows (for example, 40% of the image).
# ---------------------------------------------------------------------------
def inpaint_telea(
    image_rgb: Any,
    mask_u8: Any,
    radius: int = DEFAULT_TELEA_RADIUS,
    composite_unmasked: bool = True,
    **kwargs: Any,
) -> tuple[Any, float]:
    """Run cv2.inpaint with the cv2.INPAINT_TELEA flag.

    Parameters
    ----------
    image_rgb : uint8 array (H, W, 3) in RGB channel order.
    mask_u8 : uint8 array (H, W); 255 = hole, 0 = preserved.
    radius : neighbourhood radius for the FMM (default 5).
    composite_unmasked : when True, mask == 0 pixels are copied exactly from
        the original image so that evaluation is fair and unaffected by small
        OpenCV rounding changes.

    Returns (result_rgb_uint8, elapsed_seconds).
    """
    import cv2
    import numpy as np

    if image_rgb is None or mask_u8 is None:
        raise ValueError("image_rgb and mask_u8 must not be None.")
    img = np.asarray(image_rgb)
    mask = np.asarray(mask_u8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("image_rgb must have shape (H, W, 3).")
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape[:2] != img.shape[:2]:
        raise ValueError(
            f"Mask size {mask.shape[:2]} does not match image size {img.shape[:2]}."
        )
    if int(radius) < 1:
        raise ValueError("The Telea radius must be >= 1.")

    # Binary mask: values > 127 are treated as hole (255).
    mask_bin = np.where(mask > 127, 255, 0).astype(np.uint8)
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

    start = time.perf_counter()
    inpainted_bgr = cv2.inpaint(
        img_bgr,
        mask_bin,
        inpaintRadius=int(radius),
        flags=cv2.INPAINT_TELEA,
    )
    elapsed = time.perf_counter() - start

    result = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
    if composite_unmasked:
        result = result.copy()
        result[mask_bin == 0] = img_u8[mask_bin == 0]
    return result.astype(np.uint8), float(elapsed)


# ---------------------------------------------------------------------------
# Inpainting wrapper 2 — Pretrained LaMa (big-lama) with TorchScript fallback
#
# LaMa (Large Mask Inpainting, Suvorov et al., 2022) uses a Fast Fourier
# Convolution (FFC) architecture that combines local convolutions with
# operations in the frequency domain, producing a global receptive field even
# for large holes. Its training objective combines:
# 1. A high receptive field perceptual loss (based on image segments, not VGG);
# 2. An adversarial loss (PatchGAN) that encourages sharp, realistic texture;
# 3. A feature matching loss from the discriminator.
#
# Primary loader: the simple-lama-inpainting package. If that package has a
# Python/PyTorch version conflict, the wrapper automatically uses the
# TorchScript weights/big-lama.pt file instead.
# ---------------------------------------------------------------------------
def _pad_to_multiple(arr: Any, multiple: int = LAMA_PAD_MULTIPLE) -> tuple[Any, tuple[int, int]]:
    """Pad the bottom/right edges so H and W become multiples of multiple."""
    import numpy as np

    h, w = arr.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return arr, (0, 0)
    if arr.ndim == 2:
        padded = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="edge")
    else:
        padded = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return padded, (pad_h, pad_w)


class LaMaInpainter:
    """Stateful class so that model loading time and inference time are separated."""

    def __init__(
        self,
        device: Any | None = None,
        prefer_simple: bool = True,
        weights_path: Path | str | None = None,
    ) -> None:
        self.device = _select_device(device)
        self.prefer_simple = bool(prefer_simple)
        self.weights_path = Path(weights_path) if weights_path else LAMA_WEIGHTS_PATH
        self.backend: str | None = None
        self.model: Any = None
        self.load_time_seconds: float = 0.0

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def load(self) -> "LaMaInpainter":
        """Load the model once and return self for chaining."""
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
                    # SimpleLama without arguments uses CPU by default.
                    if self.device.type != "cpu":
                        try:
                            model.to(self.device)
                        except Exception:
                            pass
                self.model = model
                self.backend = "simple_lama_inpainting"
                self.load_time_seconds = time.perf_counter() - start
                logger.info(
                    "LaMa loaded via simple-lama-inpainting (device=%s) in %.2f seconds.",
                    self.device,
                    self.load_time_seconds,
                )
                return self
            except Exception as exc:  # fall back to TorchScript
                errors.append(f"simple-lama-inpainting: {type(exc).__name__}: {exc}")
                logger.warning(
                    "The simple-lama-inpainting loader failed (%s); trying TorchScript %s.",
                    exc,
                    self.weights_path,
                )

        if not self.weights_path.exists():
            raise FileNotFoundError(
                "LaMa weights were not found. Run "
                "`python run_all.py --download-models --lama-only` or install "
                "`simple-lama-inpainting`. Details: " + " | ".join(errors)
            )
        try:
            import torch

            model = torch.jit.load(str(self.weights_path), map_location=self.device)
            model.eval()
            self.model = model
            self.backend = "torchscript"
            self.load_time_seconds = time.perf_counter() - start
            logger.info(
                "LaMa TorchScript loaded from %s (device=%s) in %.2f seconds.",
                self.weights_path,
                self.device,
                self.load_time_seconds,
            )
            return self
        except Exception as exc:
            errors.append(f"TorchScript: {type(exc).__name__}: {exc}")
            raise RuntimeError(
                "Failed to load LaMa from all backends. " + " | ".join(errors)
            ) from exc

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _inpaint_simple_lama(self, image_rgb: Any, mask_u8: Any) -> Any:
        """Run inference through SimpleLama (PIL input, PIL output)."""
        import numpy as np
        from PIL import Image

        h, w = image_rgb.shape[:2]
        padded_img, _ = _pad_to_multiple(image_rgb)
        padded_mask, _ = _pad_to_multiple(mask_u8)
        pil_image = Image.fromarray(padded_img.astype(np.uint8), mode="RGB")
        pil_mask = Image.fromarray(padded_mask.astype(np.uint8), mode="L")
        out = self.model(pil_image, pil_mask)
        if not isinstance(out, Image.Image):
            out = Image.fromarray(np.asarray(out, dtype=np.uint8))
        out = out.convert("RGB")
        arr = np.asarray(out, dtype=np.uint8)
        return arr[:h, :w].copy()

    def _inpaint_torchscript(self, image_rgb: Any, mask_u8: Any) -> Any:
        """Run inference through TorchScript big-lama.pt (mask 1 = hole)."""
        import numpy as np
        import torch

        h, w = image_rgb.shape[:2]
        padded_img, _ = _pad_to_multiple(image_rgb)
        padded_mask, _ = _pad_to_multiple(mask_u8)
        img_t = torch.from_numpy(padded_img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        mask_t = (
            torch.from_numpy((padded_mask > 127).astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
        )
        img_t = img_t.to(self.device)
        mask_t = mask_t.to(self.device)
        with torch.inference_mode():
            out = self.model(img_t, mask_t)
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
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr[:h, :w].copy()

    def inpaint(
        self,
        image_rgb: Any,
        mask_u8: Any,
        composite_unmasked: bool = True,
        **kwargs: Any,
    ) -> tuple[Any, float]:
        """Run LaMa and return (result_rgb, elapsed_seconds)."""
        import numpy as np

        self.load()
        img = np.asarray(image_rgb)
        mask = np.asarray(mask_u8)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("image_rgb must have shape (H, W, 3).")
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape[:2] != img.shape[:2]:
            raise ValueError(
                f"Mask size {mask.shape[:2]} does not match image size {img.shape[:2]}."
            )
        img_u8 = np.clip(img, 0, 255).astype(np.uint8)
        mask_bin = np.where(mask > 127, 255, 0).astype(np.uint8)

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
        """Perform one warm-up inference (optional, logged transparently)."""
        import numpy as np

        dummy_img = np.full((256, 256, 3), 127, dtype=np.uint8)
        dummy_mask = np.zeros((256, 256), dtype=np.uint8)
        dummy_mask[96:160, 96:160] = 255
        _, elapsed = self.inpaint(dummy_img, dummy_mask, composite_unmasked=True)
        return float(elapsed)


_DEFAULT_LAMA: LaMaInpainter | None = None


def get_default_lama() -> LaMaInpainter:
    """Singleton LaMa so the notebook and CLI do not reload the model repeatedly."""
    global _DEFAULT_LAMA
    if _DEFAULT_LAMA is None:
        _DEFAULT_LAMA = LaMaInpainter()
        _DEFAULT_LAMA.load()
    return _DEFAULT_LAMA


def inpaint_lama(
    image_rgb: Any,
    mask_u8: Any,
    composite_unmasked: bool = True,
    inpainter: LaMaInpainter | None = None,
    **kwargs: Any,
) -> tuple[Any, float]:
    """Uniform interface (image_rgb, mask_u8) -> (result_rgb, elapsed)."""
    model = inpainter or get_default_lama()
    return model.inpaint(image_rgb, mask_u8, composite_unmasked=composite_unmasked, **kwargs)


# ---------------------------------------------------------------------------
# Inpainting wrapper 3 — Stable Diffusion Inpainting (latent diffusion, 9-channel UNet)
#
# Architecture summary:
# - A VAE autoencoder with an 8x downsampling factor maps a 512x512 image
#   into a 64x64 latent representation with 4 channels.
# - A CLIP ViT-L/14 text encoder maps the prompt into contextual embeddings.
# - The inpainting UNet receives 9 channels: 4 latent channels of the masked
#   image (x_t), 4 latent channels of the known original image, and 1 binary
#   mask channel (5 extra channels compared with a standard text-to-image UNet).
# - Training objective: predict the noise epsilon in latent space:
#   L = E[||epsilon - epsilon_theta(z_t, t, c, mask)||^2].
# Unlike pixel L2 or perceptual losses, diffusion learns the data distribution
# and can hallucinate new details; the prompt can introduce bias and the result
# is not always consistent with the original pixels outside the context.
# ---------------------------------------------------------------------------
def _resolve_model_source(model_id: str | None = None) -> str:
    """Use the local copy in weights/sd-inpainting when available."""
    if model_id:
        return model_id
    local = SD_LOCAL_DIR
    if (local / "model_index.json").exists():
        return str(local)
    return SD_MODEL_ID


class StableDiffusionInpainter:
    """SD Inpainting pipeline with lazy loading and diffusers compatibility."""

    def __init__(
        self,
        model_id: str | None = None,
        device: Any | None = None,
        resolution: int = SD_RESOLUTION,
    ) -> None:
        self.device = _select_device(device)
        self.model_id = _resolve_model_source(model_id)
        self.resolution = int(resolution)
        self.pipe: Any = None
        self.load_time_seconds: float = 0.0
        self.dtype: Any = None
        self.used_variant: str | None = None

    # ------------------------------------------------------------------
    # Pipeline loading
    # ------------------------------------------------------------------
    def _from_pretrained_compat(self, dtype: Any) -> Any:
        """Try combinations of the dtype/torch_dtype keywords and variant."""
        from diffusers import AutoPipelineForInpainting

        base_kwargs: dict[str, Any] = {
            "safety_checker": None,
            "requires_safety_checker": False,
        }
        attempts: list[dict[str, Any]] = []
        if self.device.type == "cuda":
            attempts = [
                {"torch_dtype": dtype, "variant": "fp16"},
                {"torch_dtype": dtype},
                {"dtype": dtype, "variant": "fp16"},
                {"dtype": dtype},
            ]
        else:
            attempts = [{"torch_dtype": dtype}, {"dtype": dtype}]

        errors: list[str] = []
        for extra in attempts:
            try:
                kwargs = dict(base_kwargs)
                kwargs.update(extra)
                logger.info(
                    "Loading SD Inpainting from %s with options %s ...",
                    self.model_id,
                    {k: (str(v) if k in {"torch_dtype", "dtype"} else v) for k, v in extra.items()},
                )
                pipe = AutoPipelineForInpainting.from_pretrained(self.model_id, **kwargs)
                self.used_variant = extra.get("variant")
                return pipe
            except Exception as exc:
                errors.append(f"{extra}: {type(exc).__name__}: {exc}")
        raise RuntimeError(
            "Failed to load the Stable Diffusion Inpainting pipeline. Ensure that "
            "`diffusers`, `transformers`, `accelerate`, and `safetensors` are installed "
            "and that the model has been downloaded "
            "(`python run_all.py --download-models --sd-only`). If the repository is "
            "gated, run `huggingface-cli login`. Details: " + " || ".join(errors)
        )

    def load(self) -> "StableDiffusionInpainter":
        """Load the pipeline once and place it on the appropriate device."""
        if self.pipe is not None:
            return self
        import torch

        start = time.perf_counter()
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        if self.device.type in {"cpu", "mps"}:
            logger.warning(
                "SD Inpainting is running on %s with float32; inference will be slow. "
                "Use a small num_inference_steps (e.g. 5–15) for quick tests.",
                self.device,
            )
        pipe = self._from_pretrained_compat(self.dtype)
        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass

        if self.device.type == "cuda":
            try:
                total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            except Exception:
                total_vram_gb = 0.0
            offload_ok = False
            if total_vram_gb and total_vram_gb < 6.5:
                try:
                    pipe.enable_model_cpu_offload()
                    offload_ok = True
                    logger.info(
                        "Limited VRAM %.1f GB: enable_model_cpu_offload() is active.",
                        total_vram_gb,
                    )
                except Exception as exc:
                    logger.warning("CPU offload failed (%s); using .to('cuda').", exc)
            if not offload_ok:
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
            "SD Inpainting ready (device=%s, dtype=%s, variant=%s) in %.2f seconds.",
            self.device,
            self.dtype,
            self.used_variant,
            self.load_time_seconds,
        )
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def inpaint(
        self,
        image_rgb: Any,
        mask_u8: Any,
        prompt: str = DEFAULT_SD_PROMPT,
        negative_prompt: str | None = DEFAULT_SD_NEGATIVE_PROMPT,
        num_inference_steps: int = SD_DEFAULT_STEPS,
        guidance_scale: float = SD_DEFAULT_GUIDANCE,
        strength: float = SD_DEFAULT_STRENGTH,
        seed: int = SEED,
        composite_unmasked: bool = True,
        **kwargs: Any,
    ) -> tuple[Any, float]:
        """Run SD Inpainting and return (result_rgb, elapsed).

        The image is resized to resolution x resolution (default 512, a
        multiple of 8) with LANCZOS; the mask uses NEAREST so that it remains
        binary. The output is resized back to the original size, then
        mask == 0 pixels are recomposited when composite_unmasked=True.
        """
        import numpy as np
        import torch
        from PIL import Image

        self.load()
        img = np.asarray(image_rgb)
        mask = np.asarray(mask_u8)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("image_rgb must have shape (H, W, 3).")
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape[:2] != img.shape[:2]:
            raise ValueError(
                f"Mask size {mask.shape[:2]} does not match image size {img.shape[:2]}."
            )
        h, w = img.shape[:2]
        img_u8 = np.clip(img, 0, 255).astype(np.uint8)
        mask_bin = np.where(mask > 127, 255, 0).astype(np.uint8)

        res = max(64, int(round(self.resolution / 8.0)) * 8)
        pil_image = Image.fromarray(img_u8, mode="RGB").resize((res, res), Image.Resampling.LANCZOS)
        pil_mask = Image.fromarray(mask_bin, mode="L").resize((res, res), Image.Resampling.NEAREST)

        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "image": pil_image,
            "mask_image": pil_mask,
            "num_inference_steps": int(num_inference_steps),
            "guidance_scale": float(guidance_scale),
            "generator": generator,
        }
        if negative_prompt:
            call_kwargs["negative_prompt"] = negative_prompt

        start = time.perf_counter()
        with torch.inference_mode():
            try:
                output = self.pipe(strength=float(strength), **call_kwargs)
            except TypeError as exc:
                # Compatibility with pipeline versions that do not accept strength.
                if "strength" in str(exc):
                    output = self.pipe(**call_kwargs)
                else:
                    raise
        elapsed = time.perf_counter() - start

        out_image = output.images[0].convert("RGB")
        if out_image.size != (w, h):
            out_image = out_image.resize((w, h), Image.Resampling.LANCZOS)
        result = np.asarray(out_image, dtype=np.uint8).copy()
        if composite_unmasked:
            result[mask_bin == 0] = img_u8[mask_bin == 0]
        return result.astype(np.uint8), float(elapsed)

    def warmup(self) -> float:
        """Perform one warm-up inference (optional) to populate the GPU cache."""
        import numpy as np

        dummy_img = np.full((256, 256, 3), 127, dtype=np.uint8)
        dummy_mask = np.zeros((256, 256), dtype=np.uint8)
        dummy_mask[96:160, 96:160] = 255
        _, elapsed = self.inpaint(
            dummy_img,
            dummy_mask,
            num_inference_steps=2,
            guidance_scale=1.0,
            seed=SEED,
        )
        return float(elapsed)

    def unload(self) -> None:
        """Release the pipeline from memory (useful before running LaMa again)."""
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
    """Singleton SD Inpainting so the model is not loaded repeatedly."""
    global _DEFAULT_SD
    if _DEFAULT_SD is None:
        _DEFAULT_SD = StableDiffusionInpainter()
        _DEFAULT_SD.load()
    return _DEFAULT_SD


def inpaint_sd(
    image_rgb: Any,
    mask_u8: Any,
    inpainter: StableDiffusionInpainter | None = None,
    **kwargs: Any,
) -> tuple[Any, float]:
    """Uniform interface (image_rgb, mask_u8) -> (result_rgb, elapsed)."""
    model = inpainter or get_default_sd()
    return model.inpaint(image_rgb, mask_u8, **kwargs)
# ---------------------------------------------------------------------------
# Visualisation utilities: comparison grids, mask boundary zooms, blind
# survey kit, ablation plots, and failure-case panels.
#
# All functions save images to disk and close Matplotlib figures so that they
# are safe in both notebook and headless CLI environments.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Image and Matplotlib helpers
# ---------------------------------------------------------------------------
def _pyplot() -> Any:
    import matplotlib.pyplot as plt

    return plt


def load_rgb(path: Path | str) -> Any:
    """Load a uint8 RGB image from disk (EXIF-transposed)."""
    from PIL import Image, ImageOps
    import numpy as np

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8).copy()


def save_rgb(image: Any, path: Path | str) -> None:
    """Save a uint8 RGB array as PNG (parent directories created automatically)."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype("uint8"), mode="RGB").save(path, format="PNG")


def _show_grid(
    panels: Sequence[tuple[str, Any]],
    output_path: Path | str,
    title: str | None = None,
    ncols: int | None = None,
    panel_size: tuple[float, float] = (3.4, 3.2),
    dpi: int = 120,
    image_kwargs: dict[str, Any] | None = None,
) -> None:
    """Save a sequence of (label, image) panels as a single figure."""
    import numpy as np

    plt = _pyplot()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(panels)
    if n == 0:
        raise ValueError("There are no panels to visualise.")
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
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


# ---------------------------------------------------------------------------
# Comparison grids and critical boundary zooms
# ---------------------------------------------------------------------------
def save_comparison_grid(
    panels: Sequence[tuple[str, Any]],
    output_path: Path | str,
    title: str | None = None,
) -> None:
    """Save a side-by-side grid [Input | Telea | LaMa | SD | GT]."""
    _show_grid(panels, output_path, title=title, ncols=len(panels))


def save_boundary_zoom(
    panels: Sequence[tuple[str, Any]],
    mask: Any,
    output_path: Path | str,
    context: int = 48,
    title: str | None = None,
) -> None:
    """Save a zoomed crop at the mask corner/edge to inspect seams and artefacts."""
    bbox = critical_crop_bbox(mask, context=context)
    cropped = [
        (label, crop_array(image, bbox)) for label, image in panels
    ]
    _show_grid(cropped, output_path, title=title, ncols=len(cropped))


def save_mask_overlay(
    image_rgb: Any,
    mask: Any,
    output_path: Path | str,
    title: str | None = None,
) -> None:
    """Save a red overlay visualisation of the mask region on top of the image."""
    overlay = overlay_mask(image_rgb, mask)
    _show_grid([("Mask overlay", overlay)], output_path, title=title, ncols=1)


def save_failure_case(
    input_image: Any,
    method_image: Any,
    gt_image: Any,
    mask: Any,
    output_path: Path | str,
    method_label: str,
    title: str | None = None,
    context: int = 48,
) -> None:
    """Save [Input | Method | GT] panels with artefact zoom crops below them."""
    import numpy as np

    bbox = critical_crop_bbox(mask, context=context)
    top = [
        ("Input (masked)", input_image),
        (method_label, method_image),
        ("Ground Truth", gt_image),
    ]
    bottom = [
        ("Zoom Input", crop_array(input_image, bbox)),
        (f"Zoom {method_label}", crop_array(method_image, bbox)),
        ("Zoom GT", crop_array(gt_image, bbox)),
    ]
    plt = _pyplot()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0), squeeze=False)
    for row, panels in enumerate((top, bottom)):
        for col, (label, image) in enumerate(panels):
            ax = axes[row][col]
            ax.imshow(np.asarray(image))
            ax.set_title(label, fontsize=10)
            ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Metric-vs-mask-ratio plots
# ---------------------------------------------------------------------------
def plot_metrics_vs_ratio(summary_df: Any, output_path: Path | str) -> None:
    """Plot masked PSNR/SSIM/LPIPS versus mask ratio for each method."""
    plt = _pyplot()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = summary_df
    if "subset" in df.columns and (df["subset"] == "all").any():
        df = df[df["subset"] == "all"]
    metrics = [
        ("psnr_mask_mean", "Masked PSNR (dB) — higher is better"),
        ("ssim_mask_mean", "Masked SSIM — higher is better"),
        ("lpips_mask_mean", "Masked LPIPS — lower is better"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, ylabel) in zip(axes, metrics):
        for method in METHODS:
            sub = df[df["method"] == method].sort_values("mask_pct")
            if sub.empty or col not in sub.columns:
                continue
            ax.plot(
                sub["mask_pct"],
                sub[col],
                marker="o",
                label=METHOD_LABELS.get(method, method),
            )
            std_col = col.replace("_mean", "_std")
            if std_col in sub.columns:
                lower = sub[col] - sub[std_col].fillna(0)
                upper = sub[col] + sub[std_col].fillna(0)
                ax.fill_between(sub["mask_pct"], lower, upper, alpha=0.15)
        ax.set_xlabel("Mask area (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(list(MASK_PERCENTAGES))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Blind randomized survey kit
# ---------------------------------------------------------------------------
def _select_survey_cases(cases: list[dict[str, Any]], n_cases: int) -> list[dict[str, Any]]:
    """Select representative cases: balanced ratio coverage, hard cases first."""
    by_pct: dict[int, list[dict[str, Any]]] = {}
    for case in cases:
        by_pct.setdefault(int(case["mask_pct"]), []).append(case)
    for pct in by_pct:
        by_pct[pct].sort(key=lambda c: (-float(c.get("priority", 0)), str(c.get("case_id", ""))))
    selected: list[dict[str, Any]] = []
    pcts = sorted(by_pct.keys())
    round_idx = 0
    while len(selected) < n_cases:
        added = False
        for pct in pcts:
            bucket = by_pct[pct]
            if round_idx < len(bucket) and len(selected) < n_cases:
                selected.append(bucket[round_idx])
                added = True
        round_idx += 1
        if not added:
            break
    return selected


def create_survey_kit(
    cases: list[dict[str, Any]],
    output_dir: Path | str = SURVEY_DIR,
    n_cases: int = 8,
    seed: int = SEED,
    n_respondents_template: int = 5,
) -> dict[str, Any]:
    """Create a blind survey kit: randomised A/B/C images, secret key, CSV template.

    Each element of cases contains: case_id, stem, mask_pct, masked_input,
    methods (dict method -> image), and optionally priority. Method names are
    not shown and the ground truth is not included.
    """
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    selected = _select_survey_cases(cases, n_cases)
    if not selected:
        raise ValueError("There are no cases that can be selected for the blind survey.")

    rng = random.Random(int(seed))
    blind_key: dict[str, Any] = {
        "seed": int(seed),
        "instructions": (
            "Do not show this file to respondents before the survey is complete."
        ),
        "cases": {},
    }
    labels = ["A", "B", "C"]
    for idx, case in enumerate(selected, start=1):
        case_id = f"case_{idx:02d}"
        methods = [m for m in case["methods"].keys() if case["methods"][m] is not None]
        rng.shuffle(methods)
        mapping = {labels[i]: methods[i] for i in range(min(3, len(methods)))}
        blind_key["cases"][case_id] = {
            "stem": case.get("stem", ""),
            "mask_pct": int(case.get("mask_pct", 0)),
            "mapping": mapping,
        }
        panels: list[tuple[str, Any]] = [("Input", case["masked_input"])]
        for label in labels[: len(methods)]:
            panels.append((f"Method {label}", case["methods"][mapping[label]]))
        save_comparison_grid(
            panels,
            images_dir / f"{case_id}.png",
            title="Choose the most natural inpainting result (method names hidden)",
        )

    key_path = output_dir / "blind_key.json"
    with key_path.open("w", encoding="utf-8") as f:
        json.dump(blind_key, f, indent=2, ensure_ascii=False)

    template_path = output_dir / "responses_template.csv"
    with template_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["respondent_id", "case_id", "best_choice", "brief_reason"],
        )
        writer.writeheader()
        for respondent in range(1, n_respondents_template + 1):
            for case_id in blind_key["cases"].keys():
                writer.writerow(
                    {
                        "respondent_id": f"R{respondent:02d}",
                        "case_id": case_id,
                        "best_choice": "",
                        "brief_reason": "",
                    }
                )
    logger.info(
        "Blind survey kit created: %d cases in %s (key: %s, template: %s).",
        len(selected),
        images_dir,
        key_path,
        template_path,
    )
    return {"blind_key_path": str(key_path), "template_path": str(template_path), "n_cases": len(selected)}


def analyze_survey_responses(
    responses_csv: Path | str = SURVEY_DIR / "responses.csv",
    blind_key_json: Path | str = SURVEY_DIR / "blind_key.json",
    output_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Decode A/B/C answers and compute vote counts and win percentages."""
    responses_csv = Path(responses_csv)
    blind_key_json = Path(blind_key_json)
    if not responses_csv.exists():
        print(
            f"The response file {responses_csv} does not exist yet. Copy "
            "responses_template.csv to responses.csv, fill in choices A/B/C from at "
            "least 5 respondents, and rerun this cell."
        )
        return []
    if not blind_key_json.exists():
        print(f"The survey key {blind_key_json} was not found. Run the survey kit creation first.")
        return []
    with blind_key_json.open("r", encoding="utf-8") as f:
        key = json.load(f)
    votes = {method: 0 for method in METHODS}
    valid = 0
    with responses_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            choice = (row.get("best_choice") or "").strip().upper()
            case_id = (row.get("case_id") or "").strip()
            mapping = key.get("cases", {}).get(case_id, {}).get("mapping", {})
            method = mapping.get(choice)
            if method in votes:
                votes[method] += 1
                valid += 1
    rows = [
        {
            "method": method,
            "votes": votes[method],
            "win_pct": (100.0 * votes[method] / valid) if valid else 0.0,
        }
        for method in METHODS
    ]
    output_dir = Path(output_dir) if output_dir else responses_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "survey_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "votes", "win_pct"])
        writer.writeheader()
        writer.writerows(rows)

    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [METHOD_LABELS.get(r["method"], r["method"]) for r in rows]
    values = [r["win_pct"] for r in rows]
    ax.bar(labels, values, color=["#4c72b0", "#55a868", "#c44e52"])
    ax.set_ylabel("Win percentage (%)")
    ax.set_title(f"Blind survey results (total valid votes = {valid})")
    ax.set_ylim(0, max(100, max(values) + 5) if values else 100)
    for i, v in enumerate(values):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "survey_summary.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return rows


# ---------------------------------------------------------------------------
# Ablation plots
# ---------------------------------------------------------------------------
def plot_ablation(
    df: Any,
    param_col: str,
    output_path: Path | str,
    title: str | None = None,
) -> None:
    """Create a 2x2 plot of masked PSNR/SSIM/LPIPS and runtime versus parameter."""
    plt = _pyplot()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = df.sort_values(param_col)
    specs = [
        ("psnr_mask", "Masked PSNR (dB)"),
        ("ssim_mask", "Masked SSIM"),
        ("lpips_mask", "Masked LPIPS"),
        ("runtime_seconds", "Runtime per image (seconds)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (col, ylabel) in zip(axes.flat, specs):
        if col in data.columns:
            ax.plot(data[param_col].astype(float), data[col].astype(float), marker="o")
        ax.set_xlabel(param_col)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
# ---------------------------------------------------------------------------
# Pretrained model downloader (LaMa TorchScript and Stable Diffusion Inpainting)
#
# Weights are stored in the Git-ignored weights/ directory.
# ---------------------------------------------------------------------------
LAMA_URLS = (
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
    "https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.pt",
)


def _download_file(url: str, destination: Path) -> None:
    """Download a file with simple progress reporting to destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {url}\n  -> {destination}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            with tmp_path.open("wb") as f:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = 100.0 * downloaded / total
                        print(f"\r  progress: {pct:5.1f}% ({downloaded / 1e6:.1f} MB)", end="")
            print()
        tmp_path.replace(destination)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def download_lama(force: bool = False) -> Path:
    """Download the TorchScript big-lama.pt to weights/big-lama.pt."""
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
    """Download the Stable Diffusion Inpainting snapshot to weights/sd-inpainting."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "The `huggingface_hub` package is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    model_id = model_id or SD_MODEL_ID
    local_dir = SD_LOCAL_DIR
    if (local_dir / "model_index.json").exists() and not force:
        print(f"[OK] SD Inpainting model already exists: {local_dir}")
        return local_dir
    if force and local_dir.exists():
        print(f"Removing the previous copy {local_dir} because --force was given ...")
        shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Downloading snapshot '{model_id}' to {local_dir}.\n"
        "Note: if the repository requires a licence or token, run `huggingface-cli login` "
        "and then repeat this command."
    )
    try:
        snapshot_download(repo_id=model_id, local_dir=str(local_dir))
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download '{model_id}': {type(exc).__name__}: {exc}\n"
            "Ensure that an internet connection is available, the model licence has "
            "been accepted on Hugging Face, and the login token is configured if needed."
        ) from exc
    print(f"[OK] SD Inpainting model saved in {local_dir}")
    return local_dir
# ---------------------------------------------------------------------------
# Standard output paths
# ---------------------------------------------------------------------------
MASKS_MANIFEST_PATH = TABLES_DIR / "masks.csv"
RUNTIME_LOG_PATH = TABLES_DIR / "runtime_log.csv"
MODEL_LOAD_TIMES_PATH = TABLES_DIR / "model_load_times.json"
METRICS_PER_IMAGE_PATH = TABLES_DIR / "quantitative_per_image.csv"
METRICS_SUMMARY_PATH = TABLES_DIR / "quantitative_summary.csv"
METRICS_SUMMARY_MD_PATH = TABLES_DIR / "quantitative_summary.md"
HARDWARE_INFO_PATH = TABLES_DIR / "hardware_info.json"
FAILURE_CSV_PATH = FAILURE_DIR / "failure_candidates.csv"
SURVEY_CASES_CSV_PATH = SURVEY_DIR / "survey_cases.csv"


# ---------------------------------------------------------------------------
# CSV and JSON helpers
# ---------------------------------------------------------------------------
def _write_csv(path: Path | str, rows: Iterable[dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    """Write a list of dictionaries to CSV deterministically."""
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _read_csv(path: Path | str) -> list[dict[str, str]]:
    """Read a CSV into a list of dictionaries (empty if the file is absent)."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation that safely handle NaN and inf."""
    import numpy as np

    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def prediction_path(method: str, stem: str, mask_pct: int) -> Path:
    """Standard prediction path: outputs/predictions/<method>/<stem>_r<pct>.png."""
    return PREDICTIONS_DIR / method / f"{stem}_r{int(mask_pct)}.png"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Stages 1–2: data, metadata, and masks
# ---------------------------------------------------------------------------
def prepare_and_generate_masks(
    raw_dir: Path | str = RAW_DIR,
    max_images: int | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the audit and preprocessing, then create 10/25/40% masks for each photo."""
    ensure_dirs()
    prep = prepare_dataset(raw_dir=raw_dir)
    for warning in prep["warnings"]:
        logger.warning(warning)
    if not prep["processed"]:
        logger.warning(
            "data/raw/ is empty or contains no images. Place original photos in "
            "data/raw/ and rerun. No masks were generated."
        )
        return [], [], []

    # Only include photos whose PNG working copy is available.
    available_stems = {item["stem"] for item in prep["processed"]}
    rows = [r for r in prep["metadata"] if Path(r["filename"]).stem in available_stems]
    if max_images is not None:
        rows = rows[: max(0, int(max_images))]

    mask_records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        stem = Path(row["filename"]).stem
        processed_path = PROCESSED_DIR / f"{stem}.png"
        if not processed_path.exists():
            continue
        img = load_rgb(processed_path)
        h, w = img.shape[:2]
        anchor_info = mask_metadata_for_file(row)
        records = generate_mask_bundle(
            h,
            w,
            stem,
            ratios=MASK_RATIOS,
            anchor=anchor_info["anchor"],
            cx_norm=anchor_info["cx_norm"],
            cy_norm=anchor_info["cy_norm"],
            seed=SEED + idx * 1000,
            mask_dir=MASKS_DIR,
            save=True,
        )
        for rec in records:
            rec["filename"] = row["filename"]
            rec["is_external"] = parse_bool(row.get("is_external"))
            rec["tag_textured"] = parse_bool(row.get("tag_textured"))
            rec["tag_cuts_structure"] = parse_bool(row.get("tag_cuts_structure"))
            rec["height"] = h
            rec["width"] = w
            mask_records.append(rec)

    manifest_fields = [
        "filename",
        "stem",
        "is_external",
        "tag_textured",
        "tag_cuts_structure",
        "mask_ratio_target",
        "mask_pct",
        "actual_ratio",
        "actual_ratio_pct",
        "side_px",
        "x0",
        "y0",
        "x1",
        "y1",
        "anchor",
        "height",
        "width",
        "mask_path",
    ]
    _write_csv(MASKS_MANIFEST_PATH, mask_records, manifest_fields)
    logger.info(
        "Prepared %d photos and %d masks (targets 10/25/40%%). Manifest: %s",
        len(rows),
        len(mask_records),
        MASKS_MANIFEST_PATH,
    )
    return rows, mask_records, prep["processed"]


def load_existing_mask_records() -> list[dict[str, Any]]:
    """Load the mask manifest previously created by Section 2, when present."""
    rows = _read_csv(MASKS_MANIFEST_PATH)
    out: list[dict[str, Any]] = []
    for r in rows:
        try:
            out.append(
                {
                    "filename": r.get("filename", ""),
                    "stem": r.get("stem", ""),
                    "is_external": parse_bool(r.get("is_external")),
                    "tag_textured": parse_bool(r.get("tag_textured")),
                    "tag_cuts_structure": parse_bool(r.get("tag_cuts_structure")),
                    "mask_ratio_target": float(r.get("mask_ratio_target", 0)),
                    "mask_pct": int(float(r.get("mask_pct", 0))),
                    "actual_ratio": float(r.get("actual_ratio", 0)),
                    "actual_ratio_pct": float(r.get("actual_ratio_pct", 0)),
                    "side_px": int(float(r.get("side_px", 0))),
                    "x0": int(float(r.get("x0", 0))),
                    "y0": int(float(r.get("y0", 0))),
                    "x1": int(float(r.get("x1", 0))),
                    "y1": int(float(r.get("y1", 0))),
                    "anchor": r.get("anchor", ""),
                    "height": int(float(r.get("height", 0) or 0)),
                    "width": int(float(r.get("width", 0) or 0)),
                    "mask_path": r.get("mask_path", ""),
                }
            )
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Stage 3: inference with the three methods
# ---------------------------------------------------------------------------
def run_inpainting(
    rows: list[dict[str, str]],
    mask_records: list[dict[str, Any]],
    methods: Sequence[str] = METHODS,
    force_rerun: bool = False,
    telea_radius: int = DEFAULT_TELEA_RADIUS,
    sd_prompt: str | None = None,
    sd_negative_prompt: str | None = DEFAULT_SD_NEGATIVE_PROMPT,
    sd_steps: int = SD_DEFAULT_STEPS,
    sd_guidance: float = SD_DEFAULT_GUIDANCE,
    sd_strength: float = SD_DEFAULT_STRENGTH,
    sd_resolution: int = SD_RESOLUTION,
    seed: int = SEED,
    warmup: bool = False,
) -> list[dict[str, Any]]:
    """Run the selected methods for all (photo, mask ratio) cases with caching."""
    import numpy as np

    rows_by_stem = {Path(r["filename"]).stem: r for r in rows}
    methods = [m for m in methods if m in METHODS]
    runtime_rows = _read_csv(RUNTIME_LOG_PATH)
    runtime_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in runtime_rows:
        try:
            key = (r["method"], r["stem"], int(float(r["mask_pct"])))
            runtime_map[key] = dict(r)
        except Exception:
            continue
    model_load_times = _load_json(MODEL_LOAD_TIMES_PATH)

    cases: list[dict[str, Any]] = []
    for rec in mask_records:
        stem = rec["stem"]
        if stem not in rows_by_stem:
            continue
        processed_path = PROCESSED_DIR / f"{stem}.png"
        mask_path = Path(rec["mask_path"])
        if not processed_path.exists() or not mask_path.exists():
            logger.warning("Skipping %s r%s: image/mask not found.", stem, rec["mask_pct"])
            continue
        cases.append(
            {
                "stem": stem,
                "mask_pct": int(rec["mask_pct"]),
                "image_path": processed_path,
                "mask_path": mask_path,
                "row": rows_by_stem[stem],
            }
        )
    if not cases:
        logger.warning("There are no cases to run inference on.")
        return list(runtime_map.values())

    def needs_run(method: str, stem: str, pct: int) -> bool:
        return bool(force_rerun or not prediction_path(method, stem, pct).exists())

    for method in methods:
        todo = [c for c in cases if needs_run(method, c["stem"], c["mask_pct"])]
        logger.info(
            "Method %s: %d cases to run, %d using cache.",
            method,
            len(todo),
            len(cases) - len(todo),
        )
        if not todo:
            continue

        if method == "telea":
            for case in todo:
                img = load_rgb(case["image_path"])
                mask = load_mask(case["mask_path"])
                result, elapsed = inpaint_telea(img, mask, radius=telea_radius)
                out_path = prediction_path("telea", case["stem"], case["mask_pct"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                save_rgb(result, out_path)
                key = ("telea", case["stem"], case["mask_pct"])
                runtime_map[key] = {
                    "method": "telea",
                    "stem": case["stem"],
                    "mask_pct": case["mask_pct"],
                    "elapsed_seconds": elapsed,
                    "cached": False,
                    "model_load_seconds": 0.0,
                    "device": "cpu",
                }
                logger.info("  Telea %s r%d%%: %.4f s", case["stem"], case["mask_pct"], elapsed)
            continue

        if method == "lama":
            inpainter = LaMaInpainter()
            inpainter.load()
            warm_elapsed = inpainter.warmup() if warmup else 0.0
            model_load_times["lama"] = {
                "load_seconds": float(inpainter.load_time_seconds),
                "device": str(inpainter.device),
                "backend": inpainter.backend,
                "warmup_seconds": float(warm_elapsed),
                "warmup_performed": bool(warmup),
            }
            for case in todo:
                img = load_rgb(case["image_path"])
                mask = load_mask(case["mask_path"])
                result, elapsed = inpainter.inpaint(img, mask, composite_unmasked=True)
                out_path = prediction_path("lama", case["stem"], case["mask_pct"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                save_rgb(result, out_path)
                key = ("lama", case["stem"], case["mask_pct"])
                runtime_map[key] = {
                    "method": "lama",
                    "stem": case["stem"],
                    "mask_pct": case["mask_pct"],
                    "elapsed_seconds": elapsed,
                    "cached": False,
                    "model_load_seconds": float(inpainter.load_time_seconds),
                    "device": str(inpainter.device),
                }
                logger.info("  LaMa %s r%d%%: %.3f s", case["stem"], case["mask_pct"], elapsed)
            continue

        if method == "sd":
            inpainter = StableDiffusionInpainter(resolution=sd_resolution)
            inpainter.load()
            warm_elapsed = inpainter.warmup() if warmup else 0.0
            model_load_times["sd"] = {
                "load_seconds": float(inpainter.load_time_seconds),
                "device": str(inpainter.device),
                "dtype": str(inpainter.dtype),
                "variant": inpainter.used_variant,
                "warmup_seconds": float(warm_elapsed),
                "warmup_performed": bool(warmup),
            }
            for case in todo:
                row = case["row"]
                prompt = sd_prompt or (row.get("sd_prompt") or DEFAULT_SD_PROMPT)
                img = load_rgb(case["image_path"])
                mask = load_mask(case["mask_path"])
                result, elapsed = inpainter.inpaint(
                    img,
                    mask,
                    prompt=prompt,
                    negative_prompt=sd_negative_prompt,
                    num_inference_steps=sd_steps,
                    guidance_scale=sd_guidance,
                    strength=sd_strength,
                    seed=seed,
                    composite_unmasked=True,
                )
                out_path = prediction_path("sd", case["stem"], case["mask_pct"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                save_rgb(result, out_path)
                key = ("sd", case["stem"], case["mask_pct"])
                runtime_map[key] = {
                    "method": "sd",
                    "stem": case["stem"],
                    "mask_pct": case["mask_pct"],
                    "elapsed_seconds": elapsed,
                    "cached": False,
                    "model_load_seconds": float(inpainter.load_time_seconds),
                    "device": str(inpainter.device),
                }
                logger.info("  SD %s r%d%%: %.2f s", case["stem"], case["mask_pct"], elapsed)
            inpainter.unload()

    out_rows = sorted(
        runtime_map.values(), key=lambda r: (str(r["method"]), str(r["stem"]), int(r["mask_pct"]))
    )
    _write_csv(
        RUNTIME_LOG_PATH,
        out_rows,
        [
            "method",
            "stem",
            "mask_pct",
            "elapsed_seconds",
            "cached",
            "model_load_seconds",
            "device",
        ],
    )
    MODEL_LOAD_TIMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_LOAD_TIMES_PATH.open("w", encoding="utf-8") as f:
        json.dump(model_load_times, f, indent=2, ensure_ascii=False)
    return out_rows


# ---------------------------------------------------------------------------
# Stage 4: quantitative evaluation
# ---------------------------------------------------------------------------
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
    rows: list[dict[str, str]],
    mask_records: list[dict[str, Any]],
    methods: Sequence[str] | None = None,
    save: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute full and masked PSNR/SSIM/LPIPS plus runtime for all predictions."""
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
        gt_path = PROCESSED_DIR / f"{stem}.png"
        mask_path = Path(rec["mask_path"])
        if not gt_path.exists() or not mask_path.exists():
            continue
        gt = load_rgb(gt_path)
        mask = load_mask(mask_path)
        meta = rows_by_stem[stem]
        for method in method_order:
            pred_path = prediction_path(method, stem, pct)
            if not pred_path.exists():
                logger.warning("Prediction %s is missing: %s", method, pred_path)
                continue
            pred = load_rgb(pred_path)
            values = compute_all_metrics(pred, gt, mask, lpips_model=lpips_model)
            row = {
                "stem": stem,
                "filename": meta["filename"],
                "is_external": parse_bool(meta.get("is_external")),
                "tag_textured": parse_bool(meta.get("tag_textured")),
                "tag_cuts_structure": parse_bool(meta.get("tag_cuts_structure")),
                "mask_pct": pct,
                "actual_ratio_pct": float(rec.get("actual_ratio_pct", pct)),
                "method": method,
                "psnr_full": values["psnr_full"],
                "psnr_mask": values["psnr_mask"],
                "ssim_full": values["ssim_full"],
                "ssim_mask": values["ssim_mask"],
                "lpips_full": values["lpips_full"],
                "lpips_mask": values["lpips_mask"],
                "runtime_seconds": runtime_lookup.get((method, stem, pct), float("nan")),
                "prediction_path": str(pred_path),
            }
            per_image.append(row)
            logger.info(
                "  Metrics %s %s r%d%%: PSNR_mask=%.2f SSIM_mask=%.3f LPIPS_mask=%.3f",
                method,
                stem,
                pct,
                values["psnr_mask"],
                values["ssim_mask"],
                values["lpips_mask"],
            )

    per_image_fields = [
        "stem",
        "filename",
        "is_external",
        "tag_textured",
        "tag_cuts_structure",
        "mask_pct",
        "actual_ratio_pct",
        "method",
        "psnr_full",
        "psnr_mask",
        "ssim_full",
        "ssim_mask",
        "lpips_full",
        "lpips_mask",
        "runtime_seconds",
        "prediction_path",
    ]
    if save:
        _write_csv(METRICS_PER_IMAGE_PATH, per_image, per_image_fields)
    summary = _summarize_metrics(per_image)
    if save:
        _write_summary_outputs(summary, per_image)
    return per_image, summary


def _summarize_metrics(per_image: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate mean ± std per subset (all/personal/external), method, and ratio."""
    summary: list[dict[str, Any]] = []
    metric_names = [
        "psnr_full",
        "psnr_mask",
        "ssim_full",
        "ssim_mask",
        "lpips_full",
        "lpips_mask",
        "runtime_seconds",
    ]
    for subset in ("all", "personal", "external"):
        if subset == "all":
            subset_rows = per_image
        elif subset == "personal":
            subset_rows = [r for r in per_image if not r["is_external"]]
        else:
            subset_rows = [r for r in per_image if r["is_external"]]
        for method in METHODS:
            for pct in MASK_PERCENTAGES:
                group = [
                    r
                    for r in subset_rows
                    if r["method"] == method and int(r["mask_pct"]) == pct
                ]
                if not group:
                    continue
                row: dict[str, Any] = {
                    "subset": subset,
                    "method": method,
                    "mask_pct": pct,
                    "n": len(group),
                }
                for name in metric_names:
                    mean, std = _mean_std([float(r[name]) for r in group])
                    row[f"{name}_mean"] = mean
                    row[f"{name}_std"] = std
                summary.append(row)
    return summary


def _format_mean_std(mean: float, std: float, digits: int = 3) -> str:
    if not math.isfinite(mean):
        return "NaN"
    if not math.isfinite(std):
        std = 0.0
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _write_summary_outputs(summary: list[dict[str, Any]], per_image: list[dict[str, Any]]) -> None:
    """Save the summary CSV, Markdown table, plot, and hardware information."""
    fields: list[str] = ["subset", "method", "mask_pct", "n"]
    for name in (
        "psnr_full",
        "psnr_mask",
        "ssim_full",
        "ssim_mask",
        "lpips_full",
        "lpips_mask",
        "runtime_seconds",
    ):
        fields.extend([f"{name}_mean", f"{name}_std"])
    _write_csv(METRICS_SUMMARY_PATH, summary, fields)
    save_hardware_info(HARDWARE_INFO_PATH)

    # Markdown table for the "all" subset.
    lines = [
        "# Quantitative Inpainting Summary",
        "",
        "All masked metrics are computed on the hole region; runtime is in seconds per image.",
        "",
        "| Method | Mask % | n | Masked PSNR (dB) | Masked SSIM | Masked LPIPS | Runtime (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["subset"] != "all":
            continue
        lines.append(
            "| {m} | {pct} | {n} | {psnr} | {ssim} | {lpips} | {rt} |".format(
                m=METHOD_LABELS.get(r["method"], r["method"]),
                pct=r["mask_pct"],
                n=r["n"],
                psnr=_format_mean_std(r["psnr_mask_mean"], r["psnr_mask_std"], 2),
                ssim=_format_mean_std(r["ssim_mask_mean"], r["ssim_mask_std"], 3),
                lpips=_format_mean_std(r["lpips_mask_mean"], r["lpips_mask_std"], 3),
                rt=_format_mean_std(r["runtime_seconds_mean"], r["runtime_seconds_std"], 2),
            )
        )
    METRICS_SUMMARY_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if per_image:
        try:
            import pandas as pd

            df = pd.DataFrame(summary)
            plot_metrics_vs_ratio(df, FIGURES_DIR / "metrics_vs_ratio.png")
        except Exception as exc:
            logger.warning("Failed to create the metric-versus-ratio plot: %s", exc)


# ---------------------------------------------------------------------------
# Stage 5: qualitative grids, zooms, and blind survey kit
# ---------------------------------------------------------------------------
def generate_qualitative_outputs(
    rows: list[dict[str, str]],
    mask_records: list[dict[str, Any]],
    per_image: list[dict[str, Any]],
    methods: Sequence[str] | None = None,
    create_survey: bool = True,
    n_survey_cases: int = 8,
    survey_seed: int = SEED,
) -> dict[str, Any]:
    """Create [Input|Telea|LaMa|SD|GT] grids, boundary zooms, and the blind survey kit."""
    rows_by_stem = {Path(r["filename"]).stem: r for r in rows}
    metric_lookup = {
        (r["stem"], int(r["mask_pct"]), r["method"]): r for r in per_image
    }
    method_order = [m for m in (methods or METHODS) if m in METHODS]
    grids: list[str] = []
    zooms: list[str] = []
    survey_cases: list[dict[str, Any]] = []

    for rec in mask_records:
        stem = rec["stem"]
        if stem not in rows_by_stem:
            continue
        pct = int(rec["mask_pct"])
        gt_path = PROCESSED_DIR / f"{stem}.png"
        mask_path = Path(rec["mask_path"])
        if not gt_path.exists() or not mask_path.exists():
            continue
        gt = load_rgb(gt_path)
        mask = load_mask(mask_path)
        masked_input = masked_input_image(gt, mask)
        panels: list[tuple[str, Any]] = [("Input (masked)", masked_input)]
        survey_methods: dict[str, Any] = {}
        for method in method_order:
            pred_path = prediction_path(method, stem, pct)
            if not pred_path.exists():
                continue
            pred = load_rgb(pred_path)
            survey_methods[method] = pred
            m = metric_lookup.get((stem, pct, method), {})
            if m:
                label = (
                    f"{METHOD_LABELS.get(method, method)}\n"
                    f"PSNR {float(m['psnr_mask']):.2f} | SSIM {float(m['ssim_mask']):.3f} | "
                    f"LPIPS {float(m['lpips_mask']):.3f}"
                )
            else:
                label = METHOD_LABELS.get(method, method)
            panels.append((label, pred))
        panels.append(("Ground Truth", gt))
        grid_path = GRIDS_DIR / f"{stem}_r{pct}_grid.png"
        save_comparison_grid(
            panels,
            grid_path,
            title=f"{stem} — mask {pct}% (masked metrics)",
        )
        grids.append(str(grid_path))

        zoom_path = ZOOMS_DIR / f"{stem}_r{pct}_zoom.png"
        save_boundary_zoom(
            panels,
            mask,
            zoom_path,
            context=48,
            title=f"Critical boundary zoom {stem} — mask {pct}%",
        )
        zooms.append(str(zoom_path))

        if len(survey_methods) >= 2:
            meta = rows_by_stem[stem]
            priority = (
                2.0 * parse_bool(meta.get("tag_textured"))
                + 2.0 * parse_bool(meta.get("tag_cuts_structure"))
            )
            survey_cases.append(
                {
                    "case_id": f"{stem}_r{pct}",
                    "stem": stem,
                    "mask_pct": pct,
                    "masked_input": masked_input,
                    "methods": survey_methods,
                    "priority": priority,
                }
            )

    survey_info: dict[str, Any] = {}
    if create_survey and survey_cases:
        # The blind survey requires all three methods (A/B/C) for a fair comparison.
        complete_cases = [c for c in survey_cases if len(c["methods"]) == 3]
        if complete_cases:
            survey_info = create_survey_kit(
                complete_cases,
                output_dir=SURVEY_DIR,
                n_cases=n_survey_cases,
                seed=survey_seed,
            )
            _write_csv(
                SURVEY_CASES_CSV_PATH,
                [
                    {
                        "case_id": c["case_id"],
                        "stem": c["stem"],
                        "mask_pct": c["mask_pct"],
                        "priority": c["priority"],
                    }
                    for c in complete_cases
                ],
            )
        else:
            logger.warning(
                "Blind survey kit skipped: predictions from all three methods are "
                "required for each case."
            )
    logger.info("Grids: %d files, zooms: %d files, survey: %s", len(grids), len(zooms), bool(survey_info))
    return {"grids": grids, "zooms": zooms, "survey": survey_info}


# ---------------------------------------------------------------------------
# Stage 6: ablation and failure cases
# ---------------------------------------------------------------------------
def _select_representative_cases(
    rows: list[dict[str, str]],
    mask_records: list[dict[str, Any]],
    max_images: int = 3,
    mask_pct: int = 25,
) -> list[dict[str, Any]]:
    """Select representative photos: prioritise textured and structure-cutting cases."""
    rows_by_stem = {Path(r["filename"]).stem: r for r in rows}
    selected_recs = [
        rec
        for rec in mask_records
        if int(rec["mask_pct"]) == mask_pct and rec["stem"] in rows_by_stem
    ]
    # One record per stem, sorted by hard-case score.
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for rec in selected_recs:
        if rec["stem"] in seen:
            continue
        seen.add(rec["stem"])
        unique.append(rec)

    def score(rec: dict[str, Any]) -> tuple[float, str]:
        meta = rows_by_stem[rec["stem"]]
        val = (
            2.0 * parse_bool(meta.get("tag_textured"))
            + 2.0 * parse_bool(meta.get("tag_cuts_structure"))
        )
        return (-val, rec["stem"])

    unique.sort(key=score)
    out: list[dict[str, Any]] = []
    for rec in unique[: max(1, int(max_images))]:
        img_path = PROCESSED_DIR / f"{rec['stem']}.png"
        mask_path = Path(rec["mask_path"])
        if img_path.exists() and mask_path.exists():
            out.append(
                {
                    "stem": rec["stem"],
                    "filename": rows_by_stem[rec["stem"]]["filename"],
                    "mask_pct": mask_pct,
                    "image_path": img_path,
                    "mask_path": mask_path,
                    "meta": rows_by_stem[rec["stem"]],
                }
            )
    return out


def _ablation_summary(case_rows: list[dict[str, Any]], ablation_param: str) -> list[dict[str, Any]]:
    values = sorted({float(r["param_value"]) for r in case_rows})
    summary: list[dict[str, Any]] = []
    for value in values:
        group = [r for r in case_rows if float(r["param_value"]) == value]
        row: dict[str, Any] = {
            "ablation_param": ablation_param,
            "param_value": value,
            "n": len(group),
        }
        for metric in ("psnr_mask", "ssim_mask", "lpips_mask", "runtime_seconds"):
            mean, std = _mean_std([float(r[metric]) for r in group])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        summary.append(row)
    return summary


def run_telea_ablation(
    rows: list[dict[str, str]],
    mask_records: list[dict[str, Any]],
    radii: Sequence[int] = (1, 3, 7, 15, 25),
    max_images: int = 3,
    save: bool = True,
) -> list[dict[str, Any]]:
    """Telea radius ablation on 25% masks for a representative subset of photos."""
    cases = _select_representative_cases(rows, mask_records, max_images=max_images, mask_pct=25)
    if not cases:
        logger.warning("Telea ablation skipped: there are no 25%% mask cases.")
        return []
    lpips_model = LPIPSMetric()
    per_case: list[dict[str, Any]] = []
    for case in cases:
        gt = load_rgb(case["image_path"])
        mask = load_mask(case["mask_path"])
        for radius in radii:
            result, elapsed = inpaint_telea(gt, mask, radius=int(radius))
            vals = compute_all_metrics(result, gt, mask, lpips_model=lpips_model)
            per_case.append(
                {
                    "stem": case["stem"],
                    "filename": case["filename"],
                    "mask_pct": 25,
                    "ablation_param": "inpaint_radius",
                    "param_value": int(radius),
                    "psnr_mask": vals["psnr_mask"],
                    "ssim_mask": vals["ssim_mask"],
                    "lpips_mask": vals["lpips_mask"],
                    "runtime_seconds": elapsed,
                }
            )
    summary = _ablation_summary(per_case, "inpaint_radius")
    if save:
        ABLATION_DIR.mkdir(parents=True, exist_ok=True)
        fields = [
            "stem",
            "filename",
            "mask_pct",
            "ablation_param",
            "param_value",
            "psnr_mask",
            "ssim_mask",
            "lpips_mask",
            "runtime_seconds",
        ]
        _write_csv(ABLATION_DIR / "ablation_telea.csv", per_case, fields)
        sum_fields = ["ablation_param", "param_value", "n"] + [
            f"{m}_{s}" for m in ("psnr_mask", "ssim_mask", "lpips_mask", "runtime_seconds") for s in ("mean", "std")
        ]
        _write_csv(ABLATION_DIR / "ablation_telea_summary.csv", summary, sum_fields)
        try:
            import pandas as pd

            plot_ablation(
                pd.DataFrame(summary),
                "param_value",
                ABLATION_DIR / "ablation_telea.png",
                title="Telea radius ablation (25% mask)",
            )
        except Exception as exc:
            logger.warning("Failed to create the Telea ablation plot: %s", exc)
    logger.info("Telea ablation complete: %d cases x %d radii.", len(cases), len(radii))
    return per_case


def run_sd_ablation(
    rows: list[dict[str, str]],
    mask_records: list[dict[str, Any]],
    ablation_param: str = "num_inference_steps",
    values: Sequence[float] | None = None,
    max_images: int = 3,
    save: bool = True,
    warmup: bool = False,
    seed: int = SEED,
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
            gt = load_rgb(case["image_path"])
            mask = load_mask(case["mask_path"])
            prompt = case["meta"].get("sd_prompt") or DEFAULT_SD_PROMPT
            for value in values:
                kwargs: dict[str, Any] = {
                    "prompt": prompt,
                    "negative_prompt": DEFAULT_SD_NEGATIVE_PROMPT,
                    "seed": seed,
                }
                if ablation_param == "guidance_scale":
                    kwargs["guidance_scale"] = float(value)
                    kwargs["num_inference_steps"] = SD_DEFAULT_STEPS
                else:
                    kwargs["num_inference_steps"] = int(value)
                    kwargs["guidance_scale"] = SD_DEFAULT_GUIDANCE
                result, elapsed = inpainter.inpaint(gt, mask, **kwargs)
                vals = compute_all_metrics(result, gt, mask, lpips_model=lpips_model)
                per_case.append(
                    {
                        "stem": case["stem"],
                        "filename": case["filename"],
                        "mask_pct": 25,
                        "ablation_param": ablation_param,
                        "param_value": float(value),
                        "psnr_mask": vals["psnr_mask"],
                        "ssim_mask": vals["ssim_mask"],
                        "lpips_mask": vals["lpips_mask"],
                        "runtime_seconds": elapsed,
                    }
                )
                logger.info(
                    "  SD ablation %s=%s %s: PSNR_mask=%.2f (%.2f s)",
                    ablation_param,
                    value,
                    case["stem"],
                    vals["psnr_mask"],
                    elapsed,
                )
    finally:
        inpainter.unload()

    summary = _ablation_summary(per_case, ablation_param)
    if save:
        ABLATION_DIR.mkdir(parents=True, exist_ok=True)
        fields = [
            "stem",
            "filename",
            "mask_pct",
            "ablation_param",
            "param_value",
            "psnr_mask",
            "ssim_mask",
            "lpips_mask",
            "runtime_seconds",
        ]
        _write_csv(ABLATION_DIR / "ablation_sd.csv", per_case, fields)
        sum_fields = ["ablation_param", "param_value", "n"] + [
            f"{m}_{s}" for m in ("psnr_mask", "ssim_mask", "lpips_mask", "runtime_seconds") for s in ("mean", "std")
        ]
        _write_csv(ABLATION_DIR / "ablation_sd_summary.csv", summary, sum_fields)
        try:
            import pandas as pd

            plot_ablation(
                pd.DataFrame(summary),
                "param_value",
                ABLATION_DIR / "ablation_sd.png",
                title=f"SD Inpainting ablation — {ablation_param} (25% mask)",
            )
        except Exception as exc:
            logger.warning("Failed to create the SD ablation plot: %s", exc)
    return per_case


def generate_failure_candidates(
    rows: list[dict[str, str]],
    mask_records: list[dict[str, Any]],
    per_image: list[dict[str, Any]],
    top_n: int = 6,
) -> list[dict[str, Any]]:
    """Select the worst failure candidates and save panels and zoom crops.

    Failure narratives are NOT filled automatically; theoretical_cause and
    proposed_fix are left empty for the student to complete.
    """
    if not per_image:
        logger.warning("Failure candidates skipped: there are no metric results yet.")
        return []
    rows_by_stem = {Path(r["filename"]).stem: r for r in rows}
    rec_lookup = {(rec["stem"], int(rec["mask_pct"])): rec for rec in mask_records}
    valid = [r for r in per_image if math.isfinite(float(r.get("psnr_mask", float("nan"))))]

    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()

    def add_candidate(row: dict[str, Any], criterion: str) -> None:
        key = (row["stem"], int(row["mask_pct"]), row["method"])
        if key in seen or len(candidates) >= top_n:
            return
        seen.add(key)
        candidates.append({"row": row, "criterion": criterion})

    # 1) Lowest masked PSNR.
    for row in sorted(valid, key=lambda r: float(r["psnr_mask"]))[:2]:
        add_candidate(row, "lowest_mask_psnr")
    # 2) Highest masked LPIPS.
    for row in sorted(valid, key=lambda r: float(r["lpips_mask"]), reverse=True)[:2]:
        add_candidate(row, "highest_mask_lpips")
    # 3) Largest inter-method gap at the same (photo, ratio).
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in valid:
        grouped.setdefault((row["stem"], int(row["mask_pct"])), []).append(row)
    discrepancies: list[tuple[float, dict[str, Any]]] = []
    for group in grouped.values():
        psnrs = [float(r["psnr_mask"]) for r in group]
        if len(psnrs) >= 2:
            worst = min(group, key=lambda r: float(r["psnr_mask"]))
            discrepancies.append((max(psnrs) - min(psnrs), worst))
    for _, worst in sorted(discrepancies, key=lambda item: item[0], reverse=True)[:2]:
        add_candidate(worst, "largest_inter_method_gap")
    # Fill up to top_n if fewer candidates were collected.
    for row in sorted(valid, key=lambda r: float(r["lpips_mask"]), reverse=True):
        if len(candidates) >= top_n:
            break
        add_candidate(row, "additional_candidate")

    lpips_model = LPIPSMetric()
    output_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates, start=1):
        row = item["row"]
        stem = row["stem"]
        pct = int(row["mask_pct"])
        method = row["method"]
        rec = rec_lookup.get((stem, pct))
        if rec is None:
            continue
        gt_path = PROCESSED_DIR / f"{stem}.png"
        pred_path = prediction_path(method, stem, pct)
        mask_path = Path(rec["mask_path"])
        if not (gt_path.exists() and pred_path.exists() and mask_path.exists()):
            continue
        gt = load_rgb(gt_path)
        pred = load_rgb(pred_path)
        mask = load_mask(mask_path)
        masked_input = masked_input_image(gt, mask)
        fig_path = FAILURE_DIR / f"failure_{idx:02d}_{stem}_r{pct}_{method}.png"
        save_failure_case(
            masked_input,
            pred,
            gt,
            mask,
            fig_path,
            method_label=METHOD_LABELS.get(method, method),
            title=(
                f"Failure candidate #{idx}: {stem} r{pct}% — {METHOD_LABELS.get(method, method)} "
                f"({item['criterion']})"
            ),
        )
        output_rows.append(
            {
                "rank": idx,
                "criterion": item["criterion"],
                "stem": stem,
                "filename": row["filename"],
                "mask_pct": pct,
                "method": method,
                "psnr_mask": row["psnr_mask"],
                "ssim_mask": row["ssim_mask"],
                "lpips_mask": row["lpips_mask"],
                "runtime_seconds": row["runtime_seconds"],
                "theoretical_cause": "",
                "proposed_fix": "",
                "figure_path": str(fig_path),
            }
        )
    _write_csv(
        FAILURE_CSV_PATH,
        output_rows,
        [
            "rank",
            "criterion",
            "stem",
            "filename",
            "mask_pct",
            "method",
            "psnr_mask",
            "ssim_mask",
            "lpips_mask",
            "runtime_seconds",
            "theoretical_cause",
            "proposed_fix",
            "figure_path",
        ],
    )
    logger.info("Failure candidates saved: %d (see %s).", len(output_rows), FAILURE_CSV_PATH)
    return output_rows


# ---------------------------------------------------------------------------
# Full reproduction mode
# ---------------------------------------------------------------------------
def run_reproduce(args: argparse.Namespace) -> int:
    """Run the full reproduction pipeline deterministically."""
    set_global_seed(SEED)
    ensure_dirs()
    methods = list(METHODS)
    if getattr(args, "skip_lama", False):
        methods = [m for m in methods if m != "lama"]
    if getattr(args, "skip_sd", False):
        methods = [m for m in methods if m != "sd"]

    rows, mask_records, processed = prepare_and_generate_masks(max_images=args.max_images)
    if not rows or not mask_records:
        print(
            "data/raw/ contains no photos yet. Place original photos in data/raw/ and "
            "run `python run_all.py` again. See README.md for filename conventions."
        )
        return 0

    runtime_rows = run_inpainting(
        rows,
        mask_records,
        methods=methods,
        force_rerun=bool(args.force_rerun),
        warmup=bool(args.warmup),
    )
    per_image, summary = evaluate_dataset(rows, mask_records, methods=methods)
    if not per_image:
        logger.error("No predictions were successfully evaluated.")
        return 1

    generate_qualitative_outputs(
        rows,
        mask_records,
        per_image,
        methods=methods,
        create_survey=not bool(args.skip_sd),
    )
    if not args.skip_ablation:
        run_telea_ablation(
            rows, mask_records, radii=(1, 3, 7, 15, 25), max_images=args.ablation_images
        )
        if "sd" in methods:
            run_sd_ablation(
                rows,
                mask_records,
                ablation_param="num_inference_steps",
                values=(5, 15, 25, 50),
                max_images=args.ablation_images,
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
    print(f"Blind survey     : {SURVEY_DIR}")
    return 0


# ---------------------------------------------------------------------------
# Live demo mode (unseen input)
# ---------------------------------------------------------------------------
def run_demo(
    image_path: Path | str,
    mask_path: Path | str,
    gt_path: Path | str | None = None,
    output_dir: Path | str = OUTPUTS_DIR / "live_demo",
    methods: Sequence[str] = METHODS,
    telea_radius: int = DEFAULT_TELEA_RADIUS,
    sd_steps: int = SD_DEFAULT_STEPS,
    sd_guidance: float = SD_DEFAULT_GUIDANCE,
    sd_strength: float = SD_DEFAULT_STRENGTH,
    sd_prompt: str = DEFAULT_SD_PROMPT,
    sd_negative_prompt: str = DEFAULT_SD_NEGATIVE_PROMPT,
    sd_resolution: int = SD_RESOLUTION,
    seed: int = SEED,
    mask_invert: bool = False,
    composite_unmasked: bool = True,
    warmup: bool = False,
) -> dict[str, Any]:
    """Run live-demo inpainting for one new image and mask."""
    import numpy as np

    set_global_seed(seed)
    image_path = Path(image_path)
    mask_path = Path(mask_path)
    output_dir = Path(output_dir)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {mask_path}")
    methods = [m for m in methods if m in METHODS]
    if not methods:
        raise ValueError("Select at least one method from: telea, lama, sd.")

    image = load_rgb(image_path)
    h, w = image.shape[:2]
    mask = load_mask(mask_path, invert=mask_invert)
    if mask.shape[:2] != (h, w):
        logger.warning(
            "Mask size %s differs from image size %s; resizing the mask with NEAREST.",
            mask.shape[:2],
            (h, w),
        )
        mask = resize_mask_nearest(mask, w, h)
    if not np.any(mask == MASK_HOLE_VALUE):
        logger.warning("The mask has no hole pixels (value 255). Check --mask-invert.")

    gt = None
    if gt_path:
        gt = load_rgb(gt_path)
        if gt.shape[:2] != (h, w):
            raise ValueError(
                f"Ground truth size {gt.shape[:2]} does not match image size {(h, w)}."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    masked_input = masked_input_image(image, mask)
    save_rgb(masked_input, output_dir / "masked_input.png")
    save_mask_overlay(image, mask, output_dir / "mask_overlay.png", title="Input mask overlay")

    logger.info(
        "Live demo: image %dx%d, hole %.2f%% of pixels, methods=%s, composite=%s.",
        w,
        h,
        100.0 * mask_actual_ratio(mask),
        ",".join(methods),
        composite_unmasked,
    )
    predictions: dict[str, Any] = {}
    runtimes: dict[str, float] = {}
    load_times: dict[str, float] = {}
    panels: list[tuple[str, Any]] = [("Input (masked)", masked_input)]

    for method in methods:
        logger.info("Running %s ...", METHOD_LABELS.get(method, method))
        if method == "telea":
            result, elapsed = inpaint_telea(
                image, mask, radius=int(telea_radius), composite_unmasked=composite_unmasked
            )
            load_times[method] = 0.0
        elif method == "lama":
            inpainter = LaMaInpainter()
            inpainter.load()
            load_times[method] = float(inpainter.load_time_seconds)
            if warmup:
                inpainter.warmup()
            result, elapsed = inpainter.inpaint(
                image, mask, composite_unmasked=composite_unmasked
            )
        else:
            inpainter = StableDiffusionInpainter(resolution=int(sd_resolution))
            inpainter.load()
            load_times[method] = float(inpainter.load_time_seconds)
            if warmup:
                inpainter.warmup()
            result, elapsed = inpainter.inpaint(
                image,
                mask,
                prompt=sd_prompt,
                negative_prompt=sd_negative_prompt,
                num_inference_steps=int(sd_steps),
                guidance_scale=float(sd_guidance),
                strength=float(sd_strength),
                seed=int(seed),
                composite_unmasked=composite_unmasked,
            )
            inpainter.unload()
        predictions[method] = result
        runtimes[method] = float(elapsed)
        save_rgb(result, pred_dir / f"{method}.png")
        panels.append(
            (
                f"{METHOD_LABELS.get(method, method)}\n{elapsed:.2f} s",
                result,
            )
        )
        print(
            f"[{METHOD_LABELS.get(method, method)}] inference {elapsed:.3f} s "
            f"(model load {load_times[method]:.3f} s)"
        )

    if gt is not None:
        panels.append(("Ground Truth", gt))
    save_comparison_grid(
        panels, output_dir / "comparison.png", title="Live Demo Inpainting — per-method results"
    )
    save_boundary_zoom(
        panels, mask, output_dir / "zoom.png", context=48, title="Live Demo — critical mask boundary zoom"
    )

    demo_metrics: list[dict[str, Any]] = []
    if gt is not None:
        lpips_model = LPIPSMetric()
        for method in methods:
            vals = compute_all_metrics(predictions[method], gt, mask, lpips_model=lpips_model)
            row = {"method": method, **vals, "runtime_seconds": runtimes[method]}
            demo_metrics.append(row)
            print(
                f"[{METHOD_LABELS.get(method, method)}] PSNR_mask={vals['psnr_mask']:.2f} dB | "
                f"SSIM_mask={vals['ssim_mask']:.3f} | LPIPS_mask={vals['lpips_mask']:.3f} | "
                f"PSNR_full={vals['psnr_full']:.2f} dB | SSIM_full={vals['ssim_full']:.3f} | "
                f"LPIPS_full={vals['lpips_full']:.3f}"
            )
        _write_csv(
            output_dir / "demo_metrics.csv",
            demo_metrics,
            [
                "method",
                "psnr_full",
                "psnr_mask",
                "ssim_full",
                "ssim_mask",
                "lpips_full",
                "lpips_mask",
                "runtime_seconds",
            ],
        )

    summary = {
        "output_dir": str(output_dir),
        "methods": methods,
        "runtimes_seconds": runtimes,
        "load_times_seconds": load_times,
        "metrics": demo_metrics,
        "comparison_path": str(output_dir / "comparison.png"),
        "zoom_path": str(output_dir / "zoom.png"),
        "predictions": {m: str(pred_dir / f"{m}.png") for m in methods},
        "mask_area_pct": 100.0 * mask_actual_ratio(mask),
    }
    with (output_dir / "demo_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary
# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for reproduction, live demo, and model download modes."""
    parser = argparse.ArgumentParser(
        description=(
            "CPMK 4 Image Inpainting pipeline (NRP 5054241014): Telea, LaMa, and "
            "Stable Diffusion Inpainting with 10/25/40% square masks."
        )
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Enable live-demo mode for a new image and mask.",
    )
    parser.add_argument("--image", type=str, help="Input image path for --demo mode.")
    parser.add_argument("--mask", type=str, help="Input mask path for --demo mode.")
    parser.add_argument("--gt", type=str, default=None, help="Optional ground-truth path for demo metrics.")
    parser.add_argument("--mask-invert", action="store_true", help="Invert the mask (black = hole).")
    parser.add_argument(
        "--no-composite",
        action="store_true",
        help="Do not recomposite original pixels outside the mask (show raw model output).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=list(METHODS),
        help="Methods to run in --demo mode (default: telea lama sd).",
    )
    parser.add_argument("--telea-radius", type=int, default=DEFAULT_TELEA_RADIUS)
    parser.add_argument("--sd-steps", type=int, default=SD_DEFAULT_STEPS)
    parser.add_argument("--sd-guidance", type=float, default=SD_DEFAULT_GUIDANCE)
    parser.add_argument("--sd-strength", type=float, default=SD_DEFAULT_STRENGTH)
    parser.add_argument("--sd-prompt", type=str, default=DEFAULT_SD_PROMPT)
    parser.add_argument("--sd-negative-prompt", type=str, default=DEFAULT_SD_NEGATIVE_PROMPT)
    parser.add_argument("--sd-resolution", type=int, default=SD_RESOLUTION)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--warmup", action="store_true", help="Perform one warm-up before inference.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUTS_DIR / "live_demo"),
        help="Output directory for --demo mode.",
    )
    # Flags specific to reproduction mode and development smoke tests.
    parser.add_argument("--reproduce", action="store_true", help="Full reproduction mode (default).")
    parser.add_argument("--skip-sd", action="store_true", help="Skip SD Inpainting (smoke tests only).")
    parser.add_argument("--skip-lama", action="store_true", help="Skip LaMa (smoke tests only).")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip ablation (smoke tests only).")
    parser.add_argument("--max-images", type=int, default=None, help="Limit the number of photos (smoke tests only).")
    parser.add_argument("--ablation-images", type=int, default=3, help="Number of photos used for ablation.")
    parser.add_argument("--force-rerun", action="store_true", help="Ignore the prediction cache and rerun.")
    # Model download mode.
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download and cache LaMa and Stable Diffusion Inpainting weights in weights/.",
    )
    parser.add_argument("--lama-only", action="store_true", help="With --download-models: download LaMa only.")
    parser.add_argument("--sd-only", action="store_true", help="With --download-models: download SD Inpainting only.")
    parser.add_argument("--force", action="store_true", help="With --download-models: re-download existing files.")
    parser.add_argument(
        "--sd-model-id",
        type=str,
        default=None,
        help=f"Alternative Hugging Face repository with --download-models (default: {SD_MODEL_ID}).",
    )
    return parser


def _run_download_mode(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Execute the model download mode selected through the CLI."""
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
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.download_models:
        if args.demo:
            parser.error("--download-models cannot be combined with --demo.")
        return _run_download_mode(args, parser)
    if args.demo:
        if not args.image or not args.mask:
            parser.error("--demo mode requires --image and --mask.")
        try:
            run_demo(
                image_path=args.image,
                mask_path=args.mask,
                gt_path=args.gt,
                output_dir=args.output_dir,
                methods=args.methods,
                telea_radius=args.telea_radius,
                sd_steps=args.sd_steps,
                sd_guidance=args.sd_guidance,
                sd_strength=args.sd_strength,
                sd_prompt=args.sd_prompt,
                sd_negative_prompt=args.sd_negative_prompt,
                sd_resolution=args.sd_resolution,
                seed=args.seed,
                mask_invert=args.mask_invert,
                composite_unmasked=not args.no_composite,
                warmup=args.warmup,
            )
        except Exception as exc:
            logger.error("Live demo failed: %s", exc)
            return 1
        return 0
    return run_reproduce(args)


if __name__ == "__main__":
    sys.exit(main())
