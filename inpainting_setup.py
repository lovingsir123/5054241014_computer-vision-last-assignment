"""Notebook setup shim.

Loads the shared pipeline from ``run_all.py`` and defines notebook-only
configuration, stage toggles, shared state, and visualisation helpers.
"""

from pathlib import Path
import importlib.util
import logging
import os

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display, Markdown, Image as IPyImage

ROOT_DIR = Path.cwd()
if not (ROOT_DIR / "run_all.py").exists():
    raise FileNotFoundError(
        "Run this notebook from the project root directory (the folder that contains run_all.py)."
    )
ROOT = ROOT_DIR

# Load the pipeline without relying on a stale import cache.
_spec = importlib.util.spec_from_file_location("inpainting_pipeline", ROOT_DIR / "run_all.py")
_pipeline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pipeline)

# Export the pipeline namespace (including private helpers used by the notebook).
globals().update({k: v for k, v in vars(_pipeline).items() if not k.startswith("__")})
del _spec, _pipeline

logger = logging.getLogger("inpainting")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Notebook configuration, shared state, and visualisation helpers
# ---------------------------------------------------------------------------

# --- Stage toggles (True = run) ---
RUN_DATA_PREP = True
RUN_MASKS = True
RUN_INPAINTING = True
RUN_EVALUATION = True
RUN_QUALITATIVE = True
RUN_ABLATION = True
RUN_FAILURE = True

# --- Experiment toggles ---
FORCE_RERUN = False
MAX_IMAGES = None          # set a number for a quick test; None = all photos
RUN_LAMA = True
RUN_SD = True
WARMUP = False             # optional: one warm-up inference (logged transparently)
TELEA_RADIUS = DEFAULT_TELEA_RADIUS
SD_STEPS = SD_DEFAULT_STEPS
SD_GUIDANCE = SD_DEFAULT_GUIDANCE
SD_STRENGTH = SD_DEFAULT_STRENGTH
SD_PROMPT = None           # None = use the per-photo sd_prompt from metadata.csv
SD_NEGATIVE_PROMPT = DEFAULT_SD_NEGATIVE_PROMPT
SD_RESOLUTION = SD_RESOLUTION

# --- Model download toggle ---
DOWNLOAD_MODELS = False
DOWNLOAD_LAMA_ONLY = False
DOWNLOAD_SD_ONLY = False
DOWNLOAD_FORCE = False
DOWNLOAD_SD_MODEL_ID = None

# --- Ablation configuration ---
RUN_TELEA_ABLATION = True
RUN_SD_ABLATION = True
ABLATION_MAX_IMAGES = 3
TELEA_RADII = (1, 3, 7, 15, 25)
SD_ABLATION_PARAM = "num_inference_steps"   # or "guidance_scale"
SD_STEP_VALUES = (5, 15, 25, 50)
SD_GUIDANCE_VALUES = (1.0, 3.5, 7.5, 12.0)

# --- Shared state across sections ---
prep = {}
rows = []
mask_records = []
processed = []
methods = ["telea"] + (["lama"] if RUN_LAMA else []) + (["sd"] if RUN_SD else [])
per_image = []
summary = []
qualitative_info = {"grids": [], "zooms": []}
telea_rows = []
sd_rows = []
failure_rows = []


def ensure_experiment_state():
    """Load existing metadata and the mask manifest when prior stages were skipped or cached."""
    global rows, mask_records
    if not rows:
        rows = load_metadata()
    if not mask_records:
        mask_records = load_existing_mask_records()
    if MAX_IMAGES is not None:
        allowed = {Path(r["filename"]).stem for r in rows[: int(MAX_IMAGES)]}
        rows = [r for r in rows if Path(r["filename"]).stem in allowed]
        mask_records = [m for m in mask_records if m["stem"] in allowed]
    return rows, mask_records


print("Active methods:", methods)

METHOD_COLORS = {"telea": "#4c72b0", "lama": "#55a868", "sd": "#c44e52"}

def display_saved(path: Any, label: str | None = None) -> bool:
    """Display a saved PNG inline when it exists; otherwise print a short notice."""
    path = Path(path)
    if not path.exists():
        print(f"[visual] File not available: {path}")
        return False
    if label:
        print(label)
    display(IPyImage(filename=str(path)))
    return True

def _error_map(pred: Any, gt: Any) -> Any:
    """Mean absolute RGB error per pixel (0-255 scale)."""
    return np.mean(
        np.abs(np.asarray(pred, dtype=np.float32) - np.asarray(gt, dtype=np.float32)),
        axis=2,
    )

def save_error_maps(
    predictions: dict[str, Any], gt: Any, mask: Any,
    output_path: Path | str, title: str | None = None,
) -> Path | None:
    """Plot one absolute-error heatmap per method with a shared colour scale."""
    if not predictions:
        return None
    plt = _pyplot()
    arrays = {m: _error_map(img, gt) for m, img in predictions.items()}
    finite_peaks = [float(np.percentile(a, 99.5)) for a in arrays.values() if a.size]
    vmax = max(finite_peaks) if finite_peaks and max(finite_peaks) > 0 else 1.0
    mask_bin = binarize_mask(mask) > 127
    fig, axes = plt.subplots(1, len(arrays), figsize=(4.2 * len(arrays), 4.0), squeeze=False)
    im = None
    for ax, (method, arr) in zip(axes[0], arrays.items()):
        im = ax.imshow(arr, cmap="inferno", vmin=0, vmax=vmax)
        if mask_bin.shape == arr.shape and mask_bin.any():
            ax.contour(mask_bin.astype(float), levels=[0.5], colors="cyan", linewidths=0.8)
        ax.set_title(
            f"{METHOD_LABELS.get(method, method)}\nmean |error| = {arr.mean():.1f}",
            fontsize=10,
        )
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02, label="Mean absolute RGB error")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out

def save_contact_sheet(
    paths: Sequence[Any], labels: Sequence[str], output_path: Path | str,
    ncols: int = 4, title: str | None = None, thumb: tuple[int, int] = (360, 260),
) -> Path | None:
    """Build a compact thumbnail contact sheet from existing image files."""
    plt = _pyplot()
    items = [(Path(p), str(lab)) for p, lab in zip(paths, labels) if Path(p).exists()]
    if not items:
        print(f"[visual] No images available for contact sheet: {output_path}")
        return None
    ncols = max(1, min(int(ncols), len(items)))
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3.2 * ncols, 2.8 * nrows + (0.4 if title else 0.0)),
        squeeze=False,
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (path, label) in zip(axes.flat, items):
        with Image.open(path) as im:
            thumb_im = im.convert("RGB")
            thumb_im.thumbnail(thumb)
            ax.imshow(np.asarray(thumb_im))
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out

if DOWNLOAD_MODELS:
    if DOWNLOAD_LAMA_ONLY and DOWNLOAD_SD_ONLY:
        raise ValueError("DOWNLOAD_LAMA_ONLY and DOWNLOAD_SD_ONLY cannot both be True.")
    ensure_dirs()
    if not DOWNLOAD_SD_ONLY:
        download_lama(force=DOWNLOAD_FORCE)
    if not DOWNLOAD_LAMA_ONLY:
        download_sd(force=DOWNLOAD_FORCE, model_id=DOWNLOAD_SD_MODEL_ID)
else:
    print("Model download skipped (DOWNLOAD_MODELS = False). Existing weights in weights/ will be reused.")
