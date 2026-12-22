# CPMK 4 — Computational Photography: Image Inpainting

**Student ID (NRP):** `5054241014`  
**Course:** EA234503 Computer Vision — Institut Teknologi Sepuluh Nopember (ITS)  
**Track:** Track I — Image Inpainting (`D1 = 4`, even)  
**Mandatory methods:** Telea (`cv2.INPAINT_TELEA`), pretrained LaMa (`big-lama`), Stable Diffusion Inpainting (`stable-diffusion-v1-5/stable-diffusion-inpainting`)  
**Mandatory experimental variation (`D3 = 0`):** square masks covering **10%, 25%, and 40%** of the image area.

This project provides a complete, self-contained pipeline (one root notebook and one CLI entry point) for data auditing, mask generation, inference with the three methods, quantitative evaluation (PSNR, SSIM, LPIPS), qualitative evaluation, a blind survey with at least 5 respondents, parameter ablation, failure-case candidates, and a live demo for unseen input.

> **Academic integrity rule:** `data/raw/` is read-only. Do not place synthetic or generated photos in `data/raw/`. Complete every `[TODO]` section in `HYPOTHESIS.md`, `LOGBOOK.md`, `AI_DECLARATION.md`, and the qualitative interpretation cells based on your own experiments.

---

## 1. Project Structure

```text
.
├── README.md
├── requirements.txt
├── LOGBOOK.md
├── HYPOTHESIS.md
├── AI_DECLARATION.md
├── run_all.py                                                  # Self-contained CLI: full reproduction + live demo
├── 5054241014_computer-vision-last-assignment.ipynb           # Self-contained 7-section pipeline notebook
├── weights/                                                    # Local model cache (Git-ignored)
├── data/
│   ├── raw/                                                    # Original photos (READ-ONLY) + _nrp frames
│   ├── metadata_template.csv                                   # Metadata annotation template
│   ├── processed/                                              # Working PNGs (EXIF-transposed, multiple of 8)
│   ├── masks/                                                  # 10/25/40% square masks
│   └── unseen_demo/                                            # Optional folder for live-demo tests
└── outputs/
    ├── predictions/
    ├── tables/
    ├── figures/
    ├── ablation/
    └── survey/
```

The root notebook embeds every library and pipeline function (`config`, data utilities, mask utilities, metrics, visualisation, inpainting wrappers, model downloader, and pipeline functions) and mirrors `run_all.py` one-to-one. The `weights/` directory is retained locally for cached model weights. The repository `.gitignore` excludes itself, `AGENTS.md`, agent caches (`.agent-cache/`), model weights, Python caches, processed data, predictions, and other large temporary outputs from Git commits. All local tool/agent caches are kept under the single `.agent-cache/` directory.

---

## 2. Environment Setup

Python **3.10–3.12** is recommended. Example using a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

When using an NVIDIA GPU, ensure that PyTorch is installed with a compatible CUDA build. Check the installation:

```bash
python -c "import torch, cv2, diffusers, lpips; print(torch.__version__, torch.cuda.is_available())"
```

### Downloading Models

```bash
# Download both models (LaMa TorchScript + SD Inpainting snapshot into weights/)
python run_all.py --download-models

# Download only one model
python run_all.py --download-models --lama-only
python run_all.py --download-models --sd-only

# Force re-download
python run_all.py --download-models --force
```

- LaMa uses `simple-lama-inpainting` as the primary loader when that package is installed and compatible; the wrapper automatically falls back to `weights/big-lama.pt` (TorchScript) otherwise. On Python 3.14, `simple-lama-inpainting` is omitted from `requirements.txt` because its metadata generation fails; run `python run_all.py --download-models --lama-only` to use the TorchScript fallback.
- SD Inpainting uses `stable-diffusion-v1-5/stable-diffusion-inpainting` through `AutoPipelineForInpainting`. If the repository requires a licence or token, run `huggingface-cli login` and repeat the download.
- The model source can also be overridden through the `SD_INPAINT_MODEL_ID` environment variable.
- Model weights must not be committed; the `weights/` folder is Git-ignored.

---

## 3. Preparing Photo Data

Place original photos directly into `data/raw/` (the files are never modified). Filename conventions:

| Filename pattern | Role |
|---|---|
| `photo_01.jpg` | Primary personal photo |
| `photo_01_nrp.jpg` | NRP + date verification frame for `photo_01.jpg` |
| `ext_cat.jpg` | External comparison data (`ext_`), not counted toward the 10 personal photos |

- Supported formats: `.jpg`, `.jpeg`, `.png`, and `.heic` when `pillow-heif` is installed.
- Minimum target: 10 personal photos, ideally each with a matching `_nrp` frame.
- After running Section 1 in `5054241014_computer-vision-last-assignment.ipynb`, complete the manual annotations in `data/metadata.csv`:
  - `tag_textured`: mark at least 2 strongly textured photos;
  - `tag_cuts_structure`: mark at least 1 photo whose mask cuts across a structure or object edge;
  - `mask_anchor`: `center`, `top_left`, `top_right`, `bottom_left`, `bottom_right`, `random_seeded`, or `custom` (fill `mask_cx_norm`, `mask_cy_norm`);
  - `sd_prompt`: a photo-specific prompt for Stable Diffusion Inpainting.
- Lossless working copies are created in `data/processed/` with the correct EXIF orientation and dimensions that are multiples of 8 (`MAX_SIDE = 768` in the Global Configuration cell and `run_all.py`).

---

## 4. Running the Root Notebook

Start Jupyter from the project root:

```bash
jupyter lab
```

Open `5054241014_computer-vision-last-assignment.ipynb`. The **Global Setup** and **Global Configuration** cells at the top control all stage toggles (`RUN_DATA_PREP`, `RUN_MASKS`, `RUN_INPAINTING`, `RUN_EVALUATION`, `RUN_QUALITATIVE`, `RUN_ABLATION`, `RUN_FAILURE`, `RUN_LIVE_DEMO`), method toggles (`RUN_LAMA`, `RUN_SD`), SD parameters, ablation settings, survey settings, model download settings, and live-demo settings (`LIVE_*`). The notebook contains 7 sequential sections:

1. Raw data audit and non-destructive preprocessing.
2. Generation of 10/25/40% square masks, actual-ratio verification, overlays.
3. Theory, architecture, losses, and Telea/LaMa/SD Inpainting inference plus runtime.
4. Quantitative evaluation: full and masked PSNR/SSIM/LPIPS, runtime, hardware info, plots.
5. Comparison grids, critical boundary zooms, blind survey kit, response analysis.
6. Telea radius and SD parameter ablation, failure-case candidates plus analysis template.
7. Fast live demo for a new image and mask from the lecturer.

Predictions and inference times are cached under `outputs/`; set `FORCE_RERUN = True` in the Global Configuration cell to force recomputation. For the live demo, set `LIVE_IMAGE_PATH`, `LIVE_MASK_PATH`, and optionally `LIVE_GT_PATH`, then set `RUN_LIVE_DEMO = True` during the demo session.

### Blind Survey (at least 5 respondents)

1. Share the images in `outputs/survey/images/` with at least 5 respondents (do not reveal `blind_key.json`).
2. Copy `outputs/survey/responses_template.csv` to `outputs/survey/responses.csv`, then fill in `best_choice` (`A`/`B`/`C`) and `brief_reason`.
3. Run the survey analysis cell in Section 5 to decode the key and display vote counts and win percentages.

---

## 5. Running the CLI `run_all.py`

### Full Reproduction Mode

```bash
python run_all.py
```

Runs deterministically: audit → preprocessing → 10/25/40% masks → Telea/LaMa/SD → metrics and hardware info → grids/zooms → blind survey kit → ablation → failure cases → CSV/Markdown summaries.

Development/smoke-test flags (not for final results):

```bash
python run_all.py --skip-sd --max-images 2                    # quick test without SD
python run_all.py --skip-sd --skip-lama --skip-ablation --max-images 1
python run_all.py --force-rerun                               # ignore the prediction cache
python run_all.py --warmup                                    # one warm-up before inference
```

### Live-Demo Mode (Unseen Input)

```bash
python run_all.py --demo \
  --image path/to/new_image.jpg \
  --mask path/to/new_mask.png \
  --telea-radius 5 \
  --sd-steps 20 \
  --sd-guidance 7.5 \
  --sd-prompt "photograph of a clean seamless background, natural lighting" \
  --output-dir outputs/live_demo
```

Additional options:

- `--mask-invert` — when the lecturer's mask uses black = hole.
- `--no-composite` — show raw model output outside the mask.
- `--methods telea lama sd` — select which methods to run.
- `--gt path/to/ground_truth.png` — immediately compute and print masked and full PSNR/SSIM/LPIPS.
- `--seed 42`, `--warmup`, `--sd-resolution 512`.

Live-demo outputs: `predictions/<method>.png`, `comparison.png`, `zoom.png`, `mask_overlay.png`, `demo_summary.json`, and `demo_metrics.csv` (when `--gt` is provided).

---

## 6. Brief Methodology Notes

- **Mask convention:** `255` (white) = hole to be inpainted; `0` (black) = original pixel preserved.
- **Mask area:** square side `s = round(sqrt(r * H * W))`; the actual ratio is recorded in `outputs/tables/masks.csv`.
- **Telea:** Fast Marching Method plus distance-weighted gradient propagation; fast but tends to blur and colour bleeding on large holes.
- **LaMa:** Fast Fourier Convolution (global receptive field in the frequency domain), trained with a high receptive field perceptual loss, adversarial loss, and feature matching loss.
- **Stable Diffusion Inpainting:** latent diffusion with an 8× downsampling VAE, a CLIP ViT-L/14 text encoder, and a 9-channel inpainting UNet (4 latent `x_t` + 4 known-image latents + 1 mask); training minimises the epsilon-prediction loss in latent space.
- **Evaluation:** PSNR/SSIM/LPIPS are computed for the full image and the mask region. Masked LPIPS uses the mask bounding-box crop because LPIPS requires a 2D spatial patch; masked SSIM averages `ssim_map` over mask pixels (not the bounding box).
- **Compositing:** the default `composite_unmasked=True` copies original pixels outside the mask for a fair comparison; `--no-composite` shows the raw model output.

---

## 7. Photo Consent Statement

> **[TODO — complete and sign before submission]**  
> I declare that all personal photos used in this assignment are my own works/photos or were used with the owner's permission. For photos containing other people, I have explained the academic purpose of the photo usage and obtained verbal or written consent from the individuals concerned. I did not use other people's personal photos without permission and did not add synthetic or generated photos to `data/raw/`.
>
> Name: ____________________  NRP: `5054241014`  Date: ____________________

---

## 8. Final Submission Checklist

- [ ] `HYPOTHESIS.md` completed **before** running Section 3 of `5054241014_computer-vision-last-assignment.ipynb` and committed.
- [ ] `LOGBOOK.md` completed with dated attempts in attempt order (not a single final commit).
- [ ] `AI_DECLARATION.md` completed, including the "Examples of Incorrect / Inappropriate AI Suggestions" section.
- [ ] At least 10 personal photos plus `_nrp` frames; complete `metadata.csv` annotations; consent statement completed.
- [ ] Predictions from all three methods for 10/25/40% masks are available.
- [ ] Quantitative tables, the metric-versus-ratio plot, and `hardware_info.json` are available.
- [ ] Qualitative grids, critical boundary zooms, and a blind survey with at least 5 respondents have been analysed.
- [ ] Ablation (Telea ≥ 4 values; SD steps ≥ 4 values) and at least 3 failure cases have been analysed manually (no fabrication).
- [ ] **Demo video ≤ 8 minutes** with face and voice, screen recording, and a line-by-line explanation of one core function.
- [ ] **14-slide deck** using `IF_PPT_Template_1` in both `.pptx` and `.pdf` formats.
- [ ] All files uploaded to **myITS Classroom**.
