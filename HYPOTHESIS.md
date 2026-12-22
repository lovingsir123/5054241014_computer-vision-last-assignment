# PRE-EXPERIMENT HYPOTHESIS

> **IMPORTANT:** Complete every `[TODO]` section **BEFORE** running Section 3 (inpainting) of `5054241014_computer-vision-last-assignment.ipynb`. After completing the file, run `git add HYPOTHESIS.md && git commit -m "docs: complete pre-experiment hypothesis"` as time evidence. Do not modify the hypothesis after experiments begin; add the hypothesis-versus-results comparison at the end or in a separate document.

**Student ID (NRP):** `5054241014`  
**Date completed:** `[TODO]`  
**Hypothesis commit hash:** `[TODO]`

---

## 1. Predicted Winner by Mask Area (10%, 25%, 40%)

Write your prediction (which quantitative metric should be superior and its theoretical reason), not the already known result.

| Mask area | Predicted best method (PSNR/SSIM/LPIPS) | Predicted weakest method | Expected theoretical reason |
|---|---|---|---|
| 10% | `[TODO]` | `[TODO]` | `[TODO]` |
| 25% | `[TODO]` | `[TODO]` | `[TODO]` |
| 40% | `[TODO]` | `[TODO]` | `[TODO]` |

**Explanation of the degradation trend as mask area increases:**  
`[TODO]`

---

## 2. Prediction by Content Type

| Content type | Predicted best method | Predicted weakest method | Expected theoretical reason |
|---|---|---|---|
| Textured (`tag_textured`) | `[TODO]` | `[TODO]` | `[TODO]` |
| Cutting across structure (`tag_cuts_structure`) | `[TODO]` | `[TODO]` | `[TODO]` |
| Smooth / general background | `[TODO]` | `[TODO]` | `[TODO]` |

**Predicted influence of the Stable Diffusion Inpainting prompt on results:**  
`[TODO]`

---

## 3. Predicted Runtime Trade-off

| Method | Estimated runtime order per image | Estimated resource requirement | Reason |
|---|---|---|---|
| Telea | `[TODO]` | `[TODO]` | `[TODO]` |
| LaMa | `[TODO]` | `[TODO]` | `[TODO]` |
| SD Inpainting | `[TODO]` | `[TODO]` | `[TODO]` |

**Predicted influence of `num_inference_steps` on SD quality versus runtime:**  
`[TODO]`

**Predicted influence of the Telea radius on quality and runtime:**  
`[TODO]`

---

## 4. Predicted Blind Survey Results

| Question | Your prediction |
|---|---|
| Method most frequently selected by respondents | `[TODO]` |
| Expected dominant visual reasons (seam, blur, hallucination, etc.) | `[TODO]` |
| Is the survey ranking expected to match the LPIPS ranking? | `[TODO]` |

---

## 5. Hypothesis versus Results Comparison (Completed After Experiments)

> **Complete only after Sections 3–6 of `5054241014_computer-vision-last-assignment.ipynb` are finished.** Do not modify Sections 1–4.

| Hypothesis | Actual result | Consistent / inconsistent | Explanation |
|---|---|---|---|
| `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
