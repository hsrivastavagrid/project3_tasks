# Evaluation Matrix

**Evaluation Target:** Single pre-generated images (`R8_LR0.0001_S1000.png`).

| Evaluation Metric | SD 1.5 (Attention) | SD 1.5 (FFN) | SDXL (Attention) | SDXL (FFN) |
| :--- | :--- | :--- | :--- | :--- |
| **CLIP Score** *(Target: ~0.25 - 0.35)* | 0.3133 | 0.3047 | 0.3243 | 0.3304 |
| **FID** *(Lower is better)* | 10.19 | 15.16 | 28.56 | 22.22 |
| **Human Evaluation** | 7/10 | 5/10 | 9/10 | 9/10 |
| **Overfitting Check** *(CLIP score AND is_score)* | Pass | Pass | Pass | Pass |

### 🔍 Metric Definitions & Nuances
* **CLIP Score:** Measures semantic alignment perfectly on single images. 
* **FID:** Because this metric is run against a single generated image rather than a batch of 1,000+, the scores are statistical approximations meant for *relative comparison* between these four models, not for absolute benchmark publishing.
