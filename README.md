# Image Inpainting Experiment

Self-contained implementation and evaluation of three image-inpainting methods:

- **Telea** (`cv2.inpaint`, `cv2.INPAINT_TELEA`)
- **LaMa** (`big-lama`, pretrained)
- **Stable Diffusion Inpainting** (`stable-diffusion-v1-5/stable-diffusion-inpainting`)

The experiment uses square masks covering **10%, 25%, and 40%** of the image area. The same modules power both the executable pipeline and the experiment notebook.

> `data/raw/` is read-only. Do not modify original photos or place synthetic/generated images in `data/raw/`.

---

## 1. Project Structure

```text
.
├── README.md
├── requirements.txt
├── HYPOTHESIS.md
├── LOGBOOK.md
├── AI_DECLARATION.md
├── run_all.py                                  # CLI: full experiment reproduction
├── inpainting_experiment.ipynb                 # Main experiment notebook
├── inpainting_setup.py                         # Notebook setup/config (loads run_all.py)
├── live_demo.ipynb                             # Standalone unseen-input notebook
├── survey.ipynb                                # Standalone blind-survey notebook
├── scripts/
│   ├── download_models.py                      # Cache pretrained weights
│   └── make_form_images.py                     # Render form-ready survey images
├── data/
│   ├── raw/                                    # Original photos (READ-ONLY)
│   ├── metadata_template.csv                   # Metadata annotation template
│   ├── processed/                              # EXIF-oriented PNG working copies
│   ├── masks/                                  # 10/25/40% square masks
│   └── unseen_demo/                            # Optional unseen-input examples
├── weights/                                    # Local model cache (Git-ignored)
└── outputs/
    ├── predictions/
    ├── tables/
    ├── figures/
    ├── ablation/
    └── survey/
```

`inpainting_experiment.ipynb` loads `inpainting_setup.py`, which reuses the pipeline in `run_all.py`. `live_demo.ipynb` and `survey.ipynb` are standalone workflows outside the experiment core. Cached weights, processed data, predictions, and live-demo outputs are excluded from Git.

---

## 2. Environment Setup

Python **3.10–3.12** is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For NVIDIA GPUs, install a PyTorch build matching the local CUDA version. Verify the installation:

```bash
python -c "import torch, cv2, diffusers, lpips; print(torch.__version__, torch.cuda.is_available())"
```

### Downloading Models

```bash
# Download LaMa TorchScript and SD Inpainting into weights/
python scripts/download_models.py

# Download one model only
python scripts/download_models.py --lama-only
python scripts/download_models.py --sd-only

# Force re-download
python scripts/download_models.py --force
```

Equivalent CLI flags also exist on `run_all.py`:

```bash
python run_all.py --download-models
python run_all.py --download-models --lama-only
python run_all.py --download-models --sd-only
```

- LaMa uses `simple-lama-inpainting` when installed and compatible, otherwise falls back automatically to `weights/big-lama.pt` (TorchScript). On Python 3.14, `simple-lama-inpainting` is omitted from `requirements.txt` because its package metadata generation fails; use the TorchScript fallback via `scripts/download_models.py --lama-only`. On Python 3.10–3.12, `pip install simple-lama-inpainting>=0.1.2` can be attempted.
- SD Inpainting loads `stable-diffusion-v1-5/stable-diffusion-inpainting` through `AutoPipelineForInpainting`. If the repository requires authentication, run `huggingface-cli login` first. Override the model ID with the `SD_INPAINT_MODEL_ID` environment variable if needed.
- Model weights must not be committed; `weights/` is Git-ignored.

---

## 3. Data Preparation

Place original photos directly into `data/raw/` without modifying them.

- Supported formats: `.jpg`, `.jpeg`, `.png`, and `.heic` when `pillow-heif` is installed.
- Filename prefix `ext_` marks external comparison data, reported separately from primary photos.
- All other supported filenames are treated as primary photos.

After running Section 1 of `inpainting_experiment.ipynb` (or `python run_all.py`), complete the manual annotations in `data/metadata.csv`:

- `tag_textured`: mark strongly textured photos;
- `tag_cuts_structure`: mark photos whose mask cuts across a structure or object edge;
- `mask_anchor`: `center`, `top_left`, `top_right`, `bottom_left`, `bottom_right`, `random_seeded`, or `custom` (fill `mask_cx_norm`, `mask_cy_norm`);
- `sd_prompt`: photo-specific Stable Diffusion Inpainting prompt.

Non-destructive working copies are saved to `data/processed/` as lossless PNGs with EXIF orientation applied and dimensions rounded to multiples of 8 (`MAX_SIDE = 768`).

---

## 4. Running the Experiment Notebook

Start Jupyter from the project root:

```bash
jupyter lab
```

Open `inpainting_experiment.ipynb`. The notebook loads `inpainting_setup.py`; that file controls stage toggles (`RUN_DATA_PREP`, `RUN_MASKS`, `RUN_INPAINTING`, `RUN_EVALUATION`, `RUN_QUALITATIVE`, `RUN_ABLATION`, `RUN_FAILURE`), method toggles (`RUN_LAMA`, `RUN_SD`), SD parameters, and ablation settings. Sections:

1. Raw data audit and non-destructive preprocessing.
2. Generation of 10/25/40% square masks, actual-ratio verification, and overlays.
3. Theory, architecture, losses, and Telea/LaMa/SD Inpainting inference plus runtime.
4. Quantitative evaluation: full and masked PSNR/SSIM/LPIPS, runtime, hardware info, and plots.
5. Comparison grids and critical boundary zooms.
6. Parameter ablation (Telea radius and SD parameters), failure-case candidates, and analysis templates.

Predictions and inference times are cached under `outputs/`; set `FORCE_RERUN = True` in the Global Configuration cell to force recomputation.

Optional standalone notebooks:

- `live_demo.ipynb` — run one unseen image and mask through selected methods with diagnostics.
- `survey.ipynb` — generate a blind survey kit from cached predictions and analyze responses.

---

## 5. Running the CLI `run_all.py`

Full deterministic reproduction:

```bash
python run_all.py
```

Pipeline: audit → preprocessing → 10/25/40% masks → Telea/LaMa/SD → metrics and hardware info → grids/zooms → ablation → failure cases → CSV/Markdown summaries.

Development/smoke-test flags (not for final results):

```bash
python run_all.py --skip-sd --max-images 2                    # quick test without SD
python run_all.py --skip-sd --skip-lama --skip-ablation --max-images 1
python run_all.py --force-rerun                               # ignore prediction cache
python run_all.py --warmup                                    # one warm-up before inference
```

---

## 6. Methodology Notes

- **Mask convention:** `255` (white) = hole to inpaint; `0` (black) = preserved original pixel.
- **Mask area:** square side `s = round(sqrt(r * H * W))`; actual ratio is recorded in `outputs/tables/masks.csv`.
- **Telea:** Fast Marching Method plus distance-weighted gradient propagation; fast, but tends to blur and colour-bleed on large holes.
- **LaMa:** Fast Fourier Convolution (global receptive field in the frequency domain), trained with high-receptive-field perceptual loss, adversarial loss, and feature-matching loss.
- **Stable Diffusion Inpainting:** latent diffusion with an 8× downsampling VAE, CLIP ViT-L/14 text encoder, and a 9-channel inpainting UNet (4 noisy latents + 4 known-image latents + 1 mask); training minimizes the epsilon-prediction loss in latent space.
- **Evaluation:** PSNR/SSIM/LPIPS are computed for the full image and the mask region. Masked LPIPS uses the mask bounding-box crop because LPIPS requires a 2D spatial patch; masked SSIM averages `ssim_map` strictly over mask pixels.
- **Compositing:** `composite_unmasked=True` preserves exact original pixels outside the mask for fair comparison.
