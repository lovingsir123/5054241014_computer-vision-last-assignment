# AI USAGE DECLARATION

> Complete the table based on the AI usage actually performed. List the files and parts/lines assisted by AI, and the changes made yourself. Do not falsify this declaration.

## 1. AI Usage Declaration Table

| Tool (name & version) | Purpose | Main prompt | AI-assisted part (file & line/section) | What you changed & why |
|---|---|---|---|---|
| OpenCode v2.6.6 — DeepSeek V4.1 Flash (nexa) | Scaffold the reproducible experiment pipeline and CLI | Build a modular image-inpainting experiment pipeline for Telea, pretrained LaMa, and Stable Diffusion Inpainting with 10/25/40% square masks, PSNR/SSIM/LPIPS evaluation, visualisation, ablation, and deterministic reproduction. | `run_all.py` (configuration, data/mask helpers, inpainting wrappers, metrics, visualisation, ablation, failure-case export); `inpainting_experiment.ipynb` (embedded library and Sections 1–6) | Reviewed the generated pipeline structure, kept the 255/0 mask convention and `SEED = 42`, removed survey/live-demo code from the experiment core, and validated the notebook/CLI after each edit. |
| OpenCode v2.6.6 — DeepSeek V4.1 Flash (nexa) | Split optional workflows into standalone notebooks | Refactor the project into an experiment-focused core plus standalone live-demo and survey notebooks; remove identity-specific and external framing from code and documentation. | `live_demo.ipynb`; `survey.ipynb`; `scripts/make_form_images.py`; `scripts/download_models.py`; `data/metadata_template.csv`; `requirements.txt` | Verified that the experiment CLI no longer depends on survey/live-demo code, changed survey form labels to English, added the model-download wrapper, and checked notebook JSON/AST validity. |
| OpenCode v2.6.6 — DeepSeek V4.1 Flash (nexa) | Check environment compatibility and model loading path | Inspect the Python/GPU environment and adapt requirements; verify compatibility of `simple-lama-inpainting` and provide a TorchScript `big-lama.pt` fallback. | `run_all.py` (LaMa loader and model downloader); `requirements.txt` (LaMa dependency note) | Removed `simple-lama-inpainting` from the default install after its metadata generation failed on Python 3.14, retained the automatic TorchScript fallback, and documented the download command. |
| OpenCode v2.6.6 — DeepSeek V4.1 Flash (nexa) | Clean documentation and process templates | Rewrite the README and process templates as neutral technical documentation; fill the AI declaration from actual session facts and leave remaining manual fields blank. | `README.md`; `HYPOTHESIS.md`; `LOGBOOK.md`; `AI_DECLARATION.md` | Removed identity-specific framing and unsupported claims, preserved empty `[TODO]` placeholders for hypotheses, logbook entries, and experimental analyses, and recorded only actually observed implementation and validation work. |

## 2. Examples of Incorrect / Inappropriate AI Suggestions (MANDATORY)

> This section contains a genuine example of an incorrect or incompatible AI suggestion, how it was detected, and how it was corrected.

### 2.1 Description of the Error / Inappropriate Suggestion

The initial environment setup listed `simple-lama-inpainting>=0.1.2` as a default install dependency for LaMa. On Python 3.14, installation of that package failed during package metadata generation, so the primary LaMa loader could not be installed in the available environment.

### 2.2 How It Was Detected (Test / Visualisation / Documentation)

The failure was observed while checking the installed Python version (`3.14.4`) and testing dependency installation / package metadata generation for `simple-lama-inpainting`. The resulting packaging error prevented a clean `pip install -r requirements.txt` on this environment.

### 2.3 How It Was Corrected

`simple-lama-inpainting` was removed from the default `requirements.txt` (kept only as an optional note for Python 3.10–3.12). The LaMa wrapper retains the automatic TorchScript fallback using `weights/big-lama.pt`, and `scripts/download_models.py` was added to fetch the cached weights. The correction was verified by running `python -m py_compile run_all.py`, `python run_all.py --help`, and `python scripts/download_models.py --help` successfully; LaMa inference itself requires downloading the weights first.

## 3. Integrity Statement

> I declare that this declaration is completed honestly according to my actual AI usage. All analyses, result interpretations, failure cases, logbook entries, and hypotheses represent my own understanding and writing based on the experiments I conducted.

Name: ____________________  Date: ____________________
