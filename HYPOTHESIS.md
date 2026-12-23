# HYPOTHESIS

## 1. Predicted Winner by Mask Area (10%, 25%, 40%)

| Mask area | Predicted best method (PSNR/SSIM/LPIPS) | Predicted weakest method | Expected theoretical reason |
|---|---|---|---|
| 10% | LaMa for PSNR/SSIM; SD for LPIPS | Telea | Small hole; LaMa uses context, SD adds detail, Telea only smooths locally. |
| 25% | LaMa for PSNR/SSIM; SD competitive for LPIPS | Telea | Less context; local FMM loses structure, while learned priors remain useful. |
| 40% | LaMa for PSNR/SSIM; SD/LPIPS less reliable | Telea | Large hole needs global structure; Telea only propagates boundary colour. |

**Explanation of the degradation trend as mask area increases:**  
Larger holes remove more boundary evidence and force methods to rely on learned priors, so PSNR/SSIM/LPIPS should worsen and local methods should fall further behind.

---

## 2. Prediction by Content Type

| Content type | Predicted best method | Predicted weakest method | Expected theoretical reason |
|---|---|---|---|
| Textured (`tag_textured`) | LaMa | Telea | FFC continues repeated texture better than local averaging; SD may invent texture. |
| Cutting across structure (`tag_cuts_structure`) | LaMa | Telea | Global receptive field continues edges; FMM smears structure across the hole. |
| Smooth / general background | LaMa or Telea | SD | Low-frequency regions are easy to interpolate; SD may over-generate objects/texture. |

**Predicted influence of the Stable Diffusion Inpainting prompt on results:**  
A generic background prompt should help smooth areas but may bias object holes toward invented content; photo-specific prompts should reduce semantic mismatch.

---

## 3. Predicted Runtime Trade-off

| Method | Estimated runtime order per image | Estimated resource requirement | Reason |
|---|---|---|---|
| Telea | Fastest; sub-second | CPU only | Local FMM interpolation without a learned model. |
| LaMa | Fast on GPU; between Telea and diffusion | GPU recommended | Single forward pass through a pretrained network. |
| SD Inpainting | Slowest; seconds | GPU with several GB VRAM | Iterative latent diffusion and VAE decoding. |

**Predicted influence of `num_inference_steps` on SD quality versus runtime:**  
Quality should improve until a plateau; runtime grows roughly linearly with steps.

**Predicted influence of the Telea radius on quality and runtime:**  
Larger radius reduces seams in smooth areas but blurs texture and increases runtime; no single radius is best for all metrics.

---

## 4. Hypothesis versus Results Comparison (Completed After Experiments)

| Hypothesis | Actual result | Consistent / inconsistent | Explanation |
|---|---|---|---|
| LaMa gives best PSNR at all ratios; Telea is weakest. | LaMa: 21.22 / 17.80 / 15.64 dB; Telea: 17.26 / 14.94 / 14.13 dB. | Consistent | Learned context beats local FMM propagation. |
| LaMa gives best SSIM; Telea is weakest. | LaMa best at 10% (0.634); Telea best at 25% (0.608) and 40% (0.621); SD weakest at all ratios (0.567 / 0.539 / 0.513). | Partially inconsistent | SSIM rewards smooth structure, including Telea’s over-smoothed fills. |
| SD gives best LPIPS; Telea is weakest. | SD best at 10% (0.415) and 25% (0.500); LaMa best at 40% (0.541); Telea worst at all ratios (0.631 / 0.690 / 0.705). | Consistent at 10–25%; inconsistent at 40% | SD texture is perceptually strong at small holes but hallucinates at large holes. |
| All methods degrade from 10% to 40%. | PSNR drops by 3.13 / 5.58 / 3.99 dB; LPIPS worsens by 0.074 / 0.094 / 0.139. | Consistent | Less context makes reconstruction harder. |
| LaMa is near Telea speed; SD is much slower. | Telea 0.08–0.28 s; LaMa median ≈0.16 s; SD 3.86–3.91 s. | Consistent | Single-pass LaMa versus 25 iterative diffusion steps. |
| Larger Telea radius improves quality but oversmooths. | Radius 25 best PSNR/SSIM; radius 1 best LPIPS; runtime 0.027 s → 3.95 s. | Consistent for PSNR/SSIM; inconsistent for LPIPS | Wider FMM averaging smooths more but blurs texture. |
| SD quality plateaus with steps. | PSNR peaks at 15, SSIM at 25, LPIPS plateaus by 25; 50 steps doubles runtime over 25. | Consistent | 15–25 steps capture most quality. |
| Generic prompt causes object hallucination. | SD invents a red ball, pale tag, and woven basket in object holes. | Consistent | Diffusion prior fills ambiguous holes with plausible objects. |
| Content-type and external-subset comparisons are possible. | All tags are `False`; all 10 photos are personal. | Not testable | No tagged or external subset exists. |
| Method differences are statistically distinguishable. | Friedman significant for PSNR/LPIPS all ratios; SSIM at 10% and 40%, not 25% (p = 0.0608). | Consistent with caveats | Holm-corrected pairwise tests remain limited by n = 10. |
