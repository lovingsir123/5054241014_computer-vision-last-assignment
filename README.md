# Image Inpainting Experiment

**Jonathan Anderson Manurung** · NRP **5054241014**  
EA234503 Visi Komputer — Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember  
Repository: <https://github.com/lovingsir123/5054241014_computer-vision-last-assignment>

Self-contained implementation and evaluation of three image-inpainting methods:

- **Telea** (`cv2.inpaint`, `cv2.INPAINT_TELEA`)
- **LaMa** (`big-lama`, pretrained)
- **Stable Diffusion Inpainting** (`stable-diffusion-v1-5/stable-diffusion-inpainting`)

The experiment uses square masks covering **10%, 25%, and 40%** of the image area on 10 personal photos. The same modules power both the executable pipeline and the experiment notebook.

> `data/raw/` is read-only. Do not modify original photos or place synthetic/generated images in `data/raw/`.

---

## 1. Results at a Glance

Masked metrics are averaged over n = 10 photos (`outputs/tables/quantitative_summary.csv`):

| Method | Mask % | Masked PSNR (dB) | Masked SSIM | Masked LPIPS | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Telea | 10 | 17.26 ± 3.37 | 0.621 ± 0.135 | 0.631 ± 0.103 | 0.08 ± 0.02 |
| Telea | 25 | 14.94 ± 1.97 | 0.608 ± 0.137 | 0.690 ± 0.125 | 0.18 ± 0.00 |
| Telea | 40 | 14.13 ± 2.81 | 0.621 ± 0.149 | 0.705 ± 0.140 | 0.28 ± 0.00 |
| LaMa | 10 | 21.22 ± 5.78 | 0.634 ± 0.177 | 0.447 ± 0.167 | 0.22 ± 0.19 |
| LaMa | 25 | 17.80 ± 3.43 | 0.594 ± 0.190 | 0.526 ± 0.155 | 0.22 ± 0.21 |
| LaMa | 40 | 15.64 ± 2.57 | 0.601 ± 0.177 | 0.541 ± 0.111 | 0.16 ± 0.00 |
| SD Inpainting | 10 | 19.23 ± 5.46 | 0.567 ± 0.189 | 0.415 ± 0.127 | 3.88 ± 0.13 |
| SD Inpainting | 25 | 17.31 ± 4.90 | 0.539 ± 0.201 | 0.500 ± 0.168 | 3.86 ± 0.09 |
| SD Inpainting | 40 | 15.24 ± 2.44 | 0.513 ± 0.182 | 0.554 ± 0.101 | 3.91 ± 0.12 |

Key findings:

- **PSNR (masked):** LaMa is best at all ratios (21.22 / 17.80 / 15.64 dB); Telea is weakest (17.26 / 14.94 / 14.13 dB).
- **LPIPS (masked):** SD is best at 10% (0.415) and 25% (0.500); LaMa is best at 40% (0.541); Telea is worst at all ratios (0.631 / 0.690 / 0.705).
- **SSIM (masked):** mixed — LaMa best at 10% (0.634), Telea best at 25% (0.608) and 40% (0.621), SD lowest at all ratios.
- **Runtime:** Telea 0.08–0.28 s; LaMa median ≈0.16 s (mean skewed by cold-start outlier); SD 3.86–3.91 s per image.
- **Statistics:** Friedman test is significant for PSNR/LPIPS at all ratios and SSIM at 10%/40%; SSIM at 25% p = 0.0608 (n = 10; `outputs/tables/statistical_tests.csv`).
- **Ablation:** Larger Telea radius improves PSNR/SSIM but worsens LPIPS and increases runtime; SD quality plateaus around 15–25 steps.

Detailed hypothesis comparison is in `HYPOTHESIS.md` §4.

---

## 2. Project Structure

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
    ├── predictions/                            # Cached inpainted images
    ├── tables/                                 # Metrics, hardware and statistical tests
    ├── figures/                                # Grids, zooms, audit and failure cases
    └── ablation/                               # Radius/steps ablation CSV and plots
```

`inpainting_experiment.ipynb` loads `inpainting_setup.py`, which reuses the pipeline in `run_all.py`. `live_demo.ipynb` and `survey.ipynb` are standalone workflows outside the experiment core. Cached weights, processed data, predictions, and live-demo outputs are excluded from Git; CSV/Markdown tables, ablation results, and figures are commit-able.

---

## 3. Environment Setup

The reference experiment was executed on:

- Python **3.14.4**, PyTorch **2.16.0+cu132**, CUDA runtime **13.2**
- OpenCV **5.1.0.95**, Diffusers **0.43.0**, LPIPS **0.1.4**, scikit-image **0.26.0**
- NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), Intel Core i7-14700HX (28 logical CPUs), 15.47 GB RAM (`outputs/tables/hardware_info.json`)

Python 3.10–3.12 is also supported, with optional `simple-lama-inpainting`.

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
- Model weights must not be committed; `weights/` is Git-ignored. Model load times in the reference run: LaMa 0.52 s, SD 3.40 s (`outputs/tables/model_load_times.json`).

---

## 4. Data Preparation

Place original photos directly into `data/raw/` without modifying them.

- Supported formats: `.jpg`, `.jpeg`, `.png`, and `.heic` when `pillow-heif` is installed.
- Filename prefix `ext_` marks external comparison data, reported separately from primary photos.
- All other supported filenames are treated as primary photos.

The current dataset contains 10 personal JPEG photos (EXIF read 10/10, 0 external). After running Section 1 of `inpainting_experiment.ipynb` (or `python run_all.py`), optional manual annotations can be completed in `data/metadata.csv`:

- `tag_textured`: mark strongly textured photos;
- `tag_cuts_structure`: mark photos whose mask cuts across a structure or object edge;
- `mask_anchor`: `center`, `top_left`, `top_right`, `bottom_left`, `bottom_right`, `random_seeded`, or `custom` (fill `mask_cx_norm`, `mask_cy_norm`);
- `sd_prompt`: photo-specific Stable Diffusion Inpainting prompt.

Non-destructive working copies are saved to `data/processed/` as lossless PNGs with EXIF orientation applied and dimensions rounded to multiples of 8 (`MAX_SIDE = 768`).

---

## 5. Running the Experiment Notebook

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

## 6. Running the CLI `run_all.py`

Full deterministic reproduction (`SEED = 42`):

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

Key outputs:

- `outputs/tables/quantitative_summary.csv` — per-method, per-mask mean ± SD metrics and runtime
- `outputs/tables/quantitative_per_image.csv` — per-image metrics
- `outputs/tables/statistical_tests.csv` — Friedman and Holm-corrected Wilcoxon tests
- `outputs/tables/hardware_info.json`, `model_load_times.json` — environment record
- `outputs/ablation/ablation_telea.png`, `ablation_sd.png` — ablation curves
- `outputs/figures/grids/`, `outputs/figures/zooms/`, `outputs/figures/failure_candidates/` — qualitative evidence

---

## 7. Methodology Notes

- **Mask convention:** `255` (white) = hole to inpaint; `0` (black) = preserved original pixel.
- **Mask area:** square side `s = round(sqrt(r * H * W))`; actual ratio is recorded in `outputs/tables/masks.csv`.
- **Telea:** Fast Marching Method plus distance-weighted gradient propagation; fast, but tends to blur and colour-bleed on large holes.
- **LaMa:** Fast Fourier Convolution (global receptive field in the frequency domain), trained with high-receptive-field perceptual loss, adversarial loss, and feature-matching loss.
- **Stable Diffusion Inpainting:** latent diffusion with an 8× downsampling VAE, CLIP ViT-L/14 text encoder, and a 9-channel inpainting UNet (4 noisy latents + 4 known-image latents + 1 mask); training minimizes the epsilon-prediction loss in latent space.
- **Evaluation:** PSNR/SSIM/LPIPS are computed for the full image and the mask region. Masked LPIPS uses the mask bounding-box crop because LPIPS requires a 2D spatial patch; masked SSIM averages `ssim_map` strictly over mask pixels.
- **Compositing:** `composite_unmasked=True` preserves exact original pixels outside the mask for fair comparison.
