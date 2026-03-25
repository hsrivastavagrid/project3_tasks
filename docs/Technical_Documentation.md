# Technical Document: Personal Style LoRA Adaptation for Stable Diffusion

## 1. Abstract
This project implements a parameter-efficient personalization pipeline for text-to-image generation by fine-tuning Stable Diffusion with Low-Rank Adaptation (LoRA). The objective is to transfer a target manga drawing style into a compact adapter while preserving prompt fidelity and reducing compute requirements.  

The implementation evaluates two base architectures (Stable Diffusion 1.5 and SDXL) and two LoRA injection strategies (attention layers vs. feed-forward network layers). Evaluation combines semantic alignment (CLIP), distributional comparison (FID), and qualitative human ratings. The system is designed for reproducible local experimentation on Apple Silicon (`mps`) and can be ported to CUDA with minimal changes.

## 2. Problem Statement and Scope
### 2.1 Problem
Given a small set of style examples, learn a reusable adapter that conditions a pre-trained diffusion model to generate images in that style from arbitrary text prompts.

### 2.2 Scope
- Base models: `runwayml/stable-diffusion-v1-5`, `stabilityai/stable-diffusion-xl-base-1.0`
- Training data: subset of `Chan-Y/Manga-Drawings` prepared as paired image-text examples
- Adaptation mechanism: LoRA injected into UNet transformer submodules
- Evaluation target: fixed prompt and standardized generated image per run

### 2.3 Design Constraints
- Consumer hardware feasibility (memory-limited environment)
- Small training corpus (default 100 images)
- Fast iteration over hyperparameters and injection strategies

## 3. Theoretical Foundations
### 3.1 Diffusion Training Objective
The project follows standard denoising diffusion training over latent representations:

\[
q(x_t \mid x_{t-1}) = \mathcal{N}\left(\sqrt{1-\beta_t}x_{t-1}, \beta_t I\right)
\]

\[
\mathcal{L}_{\text{simple}} = \mathbb{E}_{x_0,\epsilon,t}\left[\|\epsilon - \epsilon_\theta(x_t, t, c)\|_2^2\right]
\]

where:
- \(x_0\): clean latent,
- \(x_t\): noised latent at timestep \(t\),
- \(c\): text-conditioning embeddings,
- \(\epsilon_\theta\): UNet noise predictor.

In code, this is implemented via:
1. VAE encode image to latent,
2. sample Gaussian noise and timestep,
3. add noise with DDPM scheduler,
4. predict noise with conditioned UNet,
5. optimize MSE between predicted and sampled noise.

### 3.2 LoRA Parameterization
Instead of updating full dense weights \(W_0\), LoRA learns a low-rank update:

\[
W = W_0 + \Delta W,\quad \Delta W = \frac{\alpha}{r}BA
\]

with rank \(r \ll \min(d_{\text{in}}, d_{\text{out}})\), and trainable \(A, B\).  
This reduces trainable parameters from \(d_{\text{in}}d_{\text{out}}\) to \(r(d_{\text{in}}+d_{\text{out}})\) per adapted layer.

### 3.3 Why Attention vs. FFN Injection Matters
The project studies two adaptation hypotheses:
- `Attention-LoRA`: adapting `to_q`, `to_k`, `to_v`, `to_out.0` should improve text-style alignment and compositional conditioning.
- `FFN-LoRA`: adapting `ff.net.0.proj`, `ff.net.2` may better capture style texture priors and local feature transformations.

This controlled comparison is valuable because both methods keep the base model frozen but modify different representational pathways inside UNet transformer blocks.

## 4. System Architecture
### 4.1 End-to-End Pipeline
```mermaid
flowchart LR
    A[Chan-Y/Manga-Drawings] --> B[01_prepare_data.py]
    B --> C[Paired data: manga_XXX.jpg + manga_XXX.txt]

    C --> D[Training Script]
    D --> E[Load SD1.5 or SDXL]
    E --> F[Freeze VAE + Text Encoder(s)]
    F --> G[Inject LoRA into UNet]
    G --> H[Noise-Prediction MSE Training]
    H --> I[Save Adapter Weights]

    I --> J[Generate Standard Eval Image]
    J --> K[CLIP Similarity]
    J --> L[FID + IS (relative)]
    K --> M[evaluation_metrics_report.md]
    L --> M
```

### 4.2 Injection-Level Architecture
```mermaid
flowchart TD
    U[UNet Transformer Block] --> A1[Attention Projections]
    U --> F1[Feed-Forward Network]

    A1 --> A2[to_q]
    A1 --> A3[to_k]
    A1 --> A4[to_v]
    A1 --> A5[to_out.0]

    F1 --> F2[ff.net.0.proj]
    F1 --> F3[ff.net.2]

    A2 --> AL[Attention-LoRA]
    A3 --> AL
    A4 --> AL
    A5 --> AL

    F2 --> FL[FFN-LoRA]
    F3 --> FL
```

### 4.3 SDXL-Specific Conditioning Path
For SDXL runs, dual text encoders are used. The implementation:
- tokenizes prompt with `tokenizer` and `tokenizer_2`,
- extracts penultimate hidden states from both text encoders,
- concatenates embeddings (2048-dim combined stream),
- supplies pooled text embedding and `time_ids` via `added_cond_kwargs`.

This is required to match SDXL’s conditioning contract and maintain compatibility with its UNet forward signature.

## 5. Experimental Methodology
### 5.1 Data
- Dataset source: `Chan-Y/Manga-Drawings` via Hugging Face Datasets
- Default subset size: 100 images
- Preprocessing: RGB conversion, center crop, resize to 512x512
- Caption format: fixed style prompt per image (`.txt` sidecar file)

### 5.2 Training Configuration
Common defaults:
- Batch size: 1
- Steps: 1000 (sweep also includes 500)
- Learning rate: \(1 \times 10^{-4}\) and \(5 \times 10^{-4}\)
- Rank: 8 and 16
- Optimizer: AdamW
- Scheduler: DDPM scheduler from base model
- Gradient checkpointing enabled on UNet
- Mixed precision strategy adapted for `mps` stability (UNet often kept in fp32 for gradients)

### 5.3 Hyperparameter Grid (SD 1.5 Attention Sweep)
The matrix script executes:
- rank in {8, 16}
- learning rate in {1e-4, 5e-4}
- steps in {500, 1000}

Total runs: 8.

### 5.4 Evaluation Protocol
- **CLIP Similarity**: `openai/clip-vit-base-patch32`, cosine-style similarity via embedding dot product between fixed prompt and generated image.
- **FID**: computed against up to 50 real images from `data/`.
- **IS**: computed for generated image tensor; used internally for heuristic overfitting check.
- **Overfitting Heuristic**: high-risk if `CLIP > 0.35` and `IS <= 1.5`.

Important validity note: this pipeline evaluates single representative generated images for architecture comparison. Therefore FID/IS are used as relative indicators, not publication-grade absolute benchmarks.

## 6. Results and Analysis
### 6.1 SD 1.5 Attention Sweep (CLIP Leaderboard)
From `sweep_eval/clip_scores.json`:

| Rank | LR | Steps | CLIP Score |
| :--- | :--- | :--- | :--- |
| 16 | 0.0005 | 1000 | **0.3277** |
| 16 | 0.0005 | 500 | 0.3154 |
| 8 | 0.0001 | 1000 | 0.3133 |
| 16 | 0.0001 | 500 | 0.3017 |
| 8 | 0.0005 | 500 | 0.2970 |
| 16 | 0.0001 | 1000 | 0.2932 |
| 8 | 0.0001 | 500 | 0.2872 |
| 8 | 0.0005 | 1000 | 0.2152 |

Observation:
- Highest alignment in available sweep runs occurs at higher rank + higher learning rate (`R16`, `5e-4`, `1000`).
- The weakest run (`R8`, `5e-4`, `1000`) indicates learning-rate sensitivity under lower-rank capacity.

### 6.2 Cross-Architecture Comparison
From `evaluation_metrics_report.md` (target image: `R8_LR0.0001_S1000.png`):

| Metric | SD 1.5 (Attention) | SD 1.5 (FFN) | SDXL (Attention) | SDXL (FFN) |
| :--- | :--- | :--- | :--- | :--- |
| CLIP | 0.3133 | 0.3047 | 0.3243 | **0.3304** |
| FID (lower better) | **10.19** | 15.16 | 28.56 | 22.22 |
| Human Evaluation | 7/10 | 5/10 | 9/10 | 9/10 |
| Overfitting Check | Pass | Pass | Pass | Pass |

Interpretation:
- SDXL variants produce stronger CLIP and human-perceived quality in this setup.
- SD 1.5 attention run yields the lowest FID among compared single-image evaluations.
- FFN injection outperforms attention for SDXL on CLIP, but underperforms SD 1.5 attention on FID in this specific protocol.

### 6.3 Technical Interpretation
- **Model scale effect**: SDXL’s larger representational capacity appears beneficial for style fidelity.
- **Injection effect**: attention and FFN adaptation each emphasize different pathways; no single strategy dominates all metrics.
- **Metric coupling**: higher CLIP does not always imply lower FID under single-image estimation, reinforcing the need for multi-metric evaluation.

## 7. Technologies and Libraries Used
### 7.1 Core Training Stack
- `torch==2.2.1`: tensor ops, autograd, optimizer, and `mps` device support
- `diffusers==0.27.2`: Stable Diffusion/SDXL pipelines, schedulers, latent workflows
- `peft==0.10.0`: LoRA configuration, adapter injection, adapter load/save
- `transformers==4.39.3`: CLIP tokenizers/encoders, CLIP model for scoring, BLIP captioning
- `accelerate==0.29.1`: compatibility support for efficient model execution

### 7.2 Data and Evaluation
- `datasets==2.18.0`: dataset loading from Hugging Face Hub
- `Pillow==10.3.0`: image I/O and preprocessing
- `torchvision==0.17.1`: transformations used in FID/IS pipelines
- `torchmetrics==1.1.0`: Frechet Inception Distance and Inception Score metrics

### 7.3 Interface Layer
- `streamlit==1.33.0`: interactive app for generation, caption assistance, report viewing, and A/B comparison.

## 8. Reproducibility and Artifacts
Key scripts:
- `01_prepare_data.py`: dataset preparation
- `02_train_lora.py`, `03_train_lora_sdxl.py`: single-run attention LoRA
- `07_train_lora_ffn.py`, `08_train_lora_ffn_sdxl.py`: single-run FFN LoRA
- `04_train_sweep.py`, `05_run_matrix.py`: SD 1.5 attention sweep
- `06_eval_clip.py`, `09_generate_sdxl_eval.py`, `10_comprehensive_eval.py`: evaluation and report generation

Primary outputs:
- Adapter weights in `output_lora/`, `output_lora_sdxl/`, `sweep_weights*/`
- Evaluation images in `sweep_eval*/`
- CLIP leaderboard in `sweep_eval/clip_scores.json`
- Final architecture comparison in `evaluation_metrics_report.md`

## 9. Limitations and Future Work
### 9.1 Current Limitations
- FID/IS are computed on very small generated sample sets (often one image per model in matrix report), limiting statistical reliability.
- Captions are mostly template-based, which may constrain concept diversity.
- Hardware-aware settings (`mps`, batch size 1) prioritize feasibility over throughput.

### 9.2 Recommended Next Steps
- Evaluate each variant over a larger prompt set and larger generated batch size.
- Expand caption quality with richer prompt engineering or curated annotations.
- Add seed-controlled repeated trials for confidence intervals.
- Extend sweeps to SDXL and FFN variants with matched grids for fairer comparative analysis.

## 10. Conclusion
The project demonstrates that style personalization can be achieved effectively with LoRA adapters on top of pre-trained diffusion models under constrained hardware. Theoretical design (low-rank updates in selected UNet submodules) translates into practical gains, with measurable differences across base architecture and injection strategy.  

Within current runs, SDXL variants show stronger prompt-style alignment, while SD 1.5 attention yields competitive FID in relative comparison. The codebase provides a reproducible foundation for deeper ablations on rank, learning rate, adapter targets, and evaluation scale.
