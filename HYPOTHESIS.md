# HYPOTHESIS

> Completed retrospectively on **2026-12-24** from the recorded experiment outputs. Sections 1–3 record theory-based predictions; Section 4 compares them with the actual results. This is not a pre-registered artifact: no pre-experiment commit hash exists.

**Date completed:** `2026-12-24`  
**Hypothesis commit hash:** `N/A — completed after experiments; no pre-experiment commit exists`

---

## 1. Predicted Winner by Mask Area (10%, 25%, 40%)

| Mask area | Predicted best method (PSNR/SSIM/LPIPS) | Predicted weakest method | Expected theoretical reason |
|---|---|---|---|
| 10% | LaMa for PSNR/SSIM; SD for LPIPS | Telea | Small holes retain enough context for LaMa’s FFC receptive field to continue texture; SD can add sharp detail but may hallucinate; Telea only smooths local boundary values. |
| 25% | LaMa for PSNR/SSIM; SD competitive for LPIPS | Telea | More context is removed, so local FMM propagation loses structure; LaMa uses learned large-mask priors; SD remains perceptually sharp but risks semantic drift. |
| 40% | LaMa for PSNR/SSIM; SD/LPIPS less reliable | Telea | Large holes require global structure and texture synthesis; Telea has no semantic context and only propagates boundary colour, while SD has more freedom to invent content. |

**Explanation of the degradation trend as mask area increases:**  
A larger hole removes more boundary evidence and increases the number of unknown pixels. Local PDE propagation then has less reliable texture and edge information, while generative methods must rely more on learned priors. PSNR/SSIM/LPIPS should therefore worsen with mask area, and the gap between local and learned methods should widen.

---

## 2. Prediction by Content Type

| Content type | Predicted best method | Predicted weakest method | Expected theoretical reason |
|---|---|---|---|
| Textured (`tag_textured`) | LaMa | Telea | FFC combines local convolutions with global frequency information, which should continue repeated texture better than local weighted averaging; SD may produce plausible but invented texture. |
| Cutting across structure (`tag_cuts_structure`) | LaMa | Telea | Continuing an edge or object across a hole requires long-range context; Telea fills from the nearest boundary and typically smears or bends the structure. |
| Smooth / general background | LaMa or Telea | SD | Smooth regions are easy for diffusion/interpolation; Telea can interpolate low-frequency colour well, while SD may over-generate texture or objects when the prompt is generic. |

**Predicted influence of the Stable Diffusion Inpainting prompt on results:**  
A generic prompt such as “natural seamless background scene” should help smooth background patches but can bias object-containing holes toward generic objects or textures. Photo-specific prompts should improve semantic fit; weak prompts may cause texture mismatch, while overly strong or misleading prompts may increase hallucination.

---

## 3. Predicted Runtime Trade-off

| Method | Estimated runtime order per image | Estimated resource requirement | Reason |
|---|---|---|---|
| Telea | Fastest; milliseconds to fractions of a second | CPU only; low memory | FMM performs local weighted interpolation without a learned model or GPU. |
| LaMa | Fast on GPU; much faster than diffusion, slower than Telea | GPU recommended; moderate model memory | Single forward pass through a pretrained fully convolutional network; no iterative sampling. |
| SD Inpainting | Slowest; seconds per image | GPU with several GB VRAM; largest model footprint | Multiple denoising steps through a latent diffusion model and VAE decode. |

**Predicted influence of `num_inference_steps` on SD quality versus runtime:**  
Increasing denoising steps should improve detail and prompt adherence up to a plateau, while runtime grows roughly linearly with the number of steps. Beyond the plateau, extra steps mainly increase cost.

**Predicted influence of the Telea radius on quality and runtime:**  
A larger radius brings more boundary neighbours into the weighted average, which can reduce seams in smooth regions but blur texture and sharp structures. Runtime should grow with the neighbourhood area; there is no single radius that is best for both pixel fidelity and perceptual detail.

---

## 4. Hypothesis versus Results Comparison (Completed After Experiments)

| Hypothesis | Actual result | Consistent / inconsistent | Explanation |
|---|---|---|---|
| LaMa gives the best PSNR at 10%, 25%, and 40%; Telea is weakest on pixel fidelity. | LaMa has the highest masked PSNR at all ratios: 21.22 / 17.80 / 15.64 dB. Telea has the lowest at all ratios: 17.26 / 14.94 / 14.13 dB. | Consistent | Learned large-mask context outperforms local FMM propagation, especially as the hole grows. |
| LaMa gives the best SSIM, with Telea weakest. | SSIM is best for LaMa at 10% (0.634) and Telea at 25% (0.608) and 40% (0.621). SD is weakest at all ratios (0.567 / 0.539 / 0.513). | Partially inconsistent | SSIM rewards locally smooth, structurally stable patches; Telea’s smoothing can score well on SSIM even when visual detail is lost, while SD hallucinations lower structural similarity. |
| SD gives the best LPIPS, especially at small holes; Telea is weakest perceptually. | LPIPS is best for SD at 10% (0.415) and 25% (0.500), and best for LaMa at 40% (0.541). Telea is worst at all ratios (0.631 / 0.690 / 0.705). | Consistent for 10%/25%; inconsistent at 40% | SD produces sharp, plausible-looking texture at small holes, but large holes increase semantic hallucination risk; Telea’s blur is penalized by LPIPS. |
| All methods degrade as mask area grows from 10% to 40%. | PSNR drops by 3.13 dB (Telea), 5.58 dB (LaMa), and 3.99 dB (SD). LPIPS worsens by 0.074 / 0.094 / 0.139. SSIM is flat for Telea, falls for LaMa and SD. | Consistent | Removing more context reduces available boundary evidence and makes global reconstruction harder. |
| LaMa is fastest deep method and close to Telea; SD is much slower. | Telea runtime is 0.08–0.28 s; LaMa median is about 0.16 s (mean inflated by first cold-start calls); SD is 3.86–3.91 s per image. | Consistent | Single-pass LaMa is near-real-time on the RTX 4060; SD pays for 25 iterative denoising steps. |
| Telea larger radius improves quality, but over-smoothing eventually hurts. | PSNR/SSIM increase monotonically from radius 1 to 25, while LPIPS worsens and runtime rises from 0.027 s to 3.95 s. Radius 25 is best for PSNR/SSIM; radius 1 is best for LPIPS. | Consistent for pixel metrics; inconsistent for perceptual metric | Wider FMM averaging smooths more strongly; this helps PSNR/SSIM on these cases but blurs texture and increases cost. |
| SD quality improves with steps up to a plateau; extra steps are costly. | PSNR peaks at 15 steps; SSIM peaks at 25; LPIPS improves from 0.621 at 5 steps to 0.581 at 25 and 0.581 at 50. Runtime grows from 0.99 s to 7.55 s. | Consistent | 15–25 steps capture most quality; 50 steps roughly doubles runtime over 25 with negligible LPIPS gain. |
| SD prompt bias affects object-containing holes. | SD failures include a red ball replacing a cup, a pale tag-like object replacing a keychain, and a woven basket replacing a clog. | Consistent | Generic background prompt and diffusion prior fill ambiguous holes with plausible objects rather than preserving the hidden object identity. |
| Content-type split should show LaMa best on textured/structure cases and SD strongest on smooth backgrounds. | `tag_textured` and `tag_cuts_structure` are `False` for all 10 metadata rows; no tagged subset exists. | Not testable | Manual metadata tags were not populated, so content-type hypotheses cannot be evaluated from current outputs. |
| Personal vs external subset comparison is possible if external photos exist. | All 10 photos are personal (`is_external=False`); external count is 0. | Not testable | No external subset exists in the current dataset; subset comparison was skipped. |
| `guidance_scale` affects prompt strength and hallucination. | Only `num_inference_steps` was ablated; `guidance_scale` was not tested. | Not tested | No empirical evidence for guidance effects beyond default guidance 7.5. |
| Differences between methods should be statistically distinguishable. | Friedman tests are significant for PSNR and LPIPS at all ratios, and SSIM at 10% and 40% but not 25% (p = 0.0608). Holm-corrected Wilcoxon tests remain limited by n = 10. | Consistent with caveats | Strong overall PSNR/LPIPS separation exists, but not every pairwise comparison survives correction, and SSIM ranking is ratio-dependent. |
