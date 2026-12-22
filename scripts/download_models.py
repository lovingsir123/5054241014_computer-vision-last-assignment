#!/usr/bin/env python3
"""Download and cache pretrained LaMa and SD Inpainting weights via run_all.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import run_all as core


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pretrained weights into weights/.")
    parser.add_argument("--lama-only", action="store_true", help="Download only big-lama.pt.")
    parser.add_argument("--sd-only", action="store_true", help="Download only the SD Inpainting model.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached files exist.")
    parser.add_argument("--sd-model-id", default=core.SD_MODEL_ID, help="Hugging Face SD Inpainting model ID.")
    args = parser.parse_args()
    return core._run_download_mode(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
