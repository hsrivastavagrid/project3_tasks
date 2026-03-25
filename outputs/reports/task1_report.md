# Task 1 Report
## Multi-Resolution LoRA Training and Inference Pipeline

## 1. Task Description
This task focused on building a complete multi-resolution LoRA workflow for personal style adaptation on top of Stable Diffusion 1.5. The objective was to train a style adapter progressively, benchmark quality and latency trade-offs across multiple LoRA ranks, and deploy the result in an inference interface that supports dynamic adapter selection and model comparison.

The required scope included:
- progressive LoRA training from `256px` to `512px`
- separate LoRA ranks `4`, `8`, and `16`
- inference benchmarking on Apple Silicon `MPS`
- dynamic rank selection at inference time
- adapter switching without reloading the full base model
- A/B comparison between `SD 1.5 + LoRA` and raw `SDXL`

## 2. Objective
The goal of this task was to achieve faster and more flexible style transfer than full fine-tuning while preserving visual quality. In practice, this meant identifying a rank/resolution configuration that balanced:
- training efficiency
- inference latency
- visual quality
- deployment flexibility

## 3. Procedure
The Task 1 workflow was executed in the following stages:

1. A style dataset of paired image-caption examples was prepared for LoRA training.
2. A progressive training pipeline was used to begin learning at `256px` and continue refinement at `512px`.
3. Separate LoRA adapters were produced for ranks `4`, `8`, and `16`.
4. Each rank was benchmarked across `256px`, `384px`, and `512px`.
5. A Streamlit inference interface was used to support memory-aware rank selection and generation.
6. A comparison view was included to evaluate `SD 1.5 + LoRA` against raw `SDXL` under the same prompt and seed.

## 4. Technical Implementation Details
The implementation used a frozen Stable Diffusion 1.5 base model and inserted LoRA modules into the U-Net attention pathway. The training process was staged in two phases:

- **Phase 1:** low-resolution structural adaptation at `256px`
- **Phase 2:** high-resolution stylistic refinement at `512px`

This progressive design allowed the adapter to first learn large-scale composition and then focus on finer textural details. Separate runs were produced for rank `4`, `8`, and `16` so that low-rank efficiency and capacity could be compared directly.

At inference time, the system supported adapter loading and hot-swapping without rebuilding the base pipeline. A dynamic rank selector was added to the Streamlit application so that the selected adapter could respond to the machine’s currently available memory. The interface also included a direct A/B testing mode to compare `SD 1.5 + LoRA` against a raw `SDXL` baseline.

## 5. Evidence

### 5.1 Training and Benchmarking Evidence
[Insert Figure 1 here: Progressive training workflow or training pipeline screenshot
Source: capture from `scripts/run_progressive_train.py` execution, or use a screenshot of the training phases (`256px` then `512px`) from terminal output / Streamlit explanation]

[Insert Figure 2 here: Benchmark output screenshots for rank 4, 8, and 16
Source: `outputs/benchmark_r4_256px.png`, `outputs/benchmark_r8_256px.png`, `outputs/benchmark_r16_256px.png`, `outputs/benchmark_r4_512px.png`, `outputs/benchmark_r8_512px.png`, `outputs/benchmark_r16_512px.png`]

### 5.2 Inference Interface Evidence
[Insert Figure 3 here: Streamlit generation tab showing dynamic rank selection
Source: screenshot from `app.py` running in Streamlit, especially the Dynamic Memory & Rank Auto-Selector section]

[Insert Figure 4 here: A/B comparison interface between SD 1.5 + LoRA and SDXL
Source: screenshot from the A/B Playground tab in the Streamlit app defined in `app.py`]

## 6. Results

The benchmark covered three LoRA ranks (`4`, `8`, `16`) across three resolutions (`256px`, `384px`, `512px`). The recorded results are summarized below:

### 6.0 Recorded Benchmark Values

| Rank | Latency @ 256px | Latency @ 384px | Latency @ 512px | CLIP @ 256px | CLIP @ 384px | CLIP @ 512px |
|---|---:|---:|---:|---:|---:|---:|
| 4  | 3.01 s | 8.91 s | 13.10 s | 28.06 | 27.65 | 27.56 |
| 8  | 2.73 s | 6.61 s | 13.23 s | 26.56 | 28.14 | 28.24 |
| 16 | 2.76 s | 6.65 s | 13.44 s | 26.35 | 27.07 | 28.15 |

### 6.1 Latency Results
[Insert Table 1 here: Latency matrix for ranks 4/8/16 across 256px, 384px, and 512px
Source: `outputs/task1_full_benchmark.csv` or `task1_eval.txt`]

### 6.2 Quality Results
[Insert Table 2 here: CLIP quality matrix for ranks 4/8/16 across 256px, 384px, and 512px
Source: `outputs/task1_full_benchmark.csv` or `task1_eval.txt`]

### 6.3 Key Findings
The benchmark results showed that:

- `Rank 8` provided the strongest overall quality-speed trade-off.
- At `384px` and `512px`, `Rank 8` achieved the best CLIP-based quality scores.
- Inference latency at `512px` was similar across ranks, meaning the quality gain from higher-capacity adapters did not come with a large runtime penalty.
- `Rank 4` remained competitive at lower resolution and is a practical fallback for lower-memory inference conditions.

## 7. Discussion
Task 1 demonstrates that progressive LoRA training is a practical strategy for personal style transfer on constrained hardware. Instead of performing expensive full-model fine-tuning, the system learns compact adapters that can be switched, benchmarked, and deployed efficiently.

The most important technical pattern in the benchmark is that resolution dominated runtime much more strongly than LoRA rank. Moving from `256px` to `512px` increased latency from roughly `2.7-3.0 s` to about `13.1-13.4 s`, while moving from rank `4` to rank `16` at a fixed resolution changed latency only slightly. This is expected mathematically: LoRA adds a low-rank residual update `ΔW`, but the cost of applying that update is small relative to the much larger cost of denoising higher-resolution latent tensors across the full U-Net. In other words, the spatial scaling of the diffusion pass dominates the extra matrix arithmetic introduced by larger LoRA rank.

The results therefore suggest that `Rank 8` is the most balanced configuration for this setup. It preserved quality better than the smallest adapter at mid and high resolution while staying nearly identical in runtime to the higher-capacity alternatives. The memory-aware inference logic further improves usability by adapting to the system state during runtime, making the deployment path more robust on Apple Silicon.

## 8. Conclusion
Task 1 successfully established a full multi-resolution LoRA training and inference workflow. The final system supports:

- progressive style adaptation from `256px` to `512px`
- multiple adapter ranks
- latency and quality benchmarking
- memory-aware inference selection
- adapter hot-swapping
- direct baseline comparison with `SDXL`

Overall, this task provides a strong engineering foundation for compact, reproducible, and deployable style-transfer experiments.

## 9. Appendix
Suggested inserts for the final shared version:
- **Table 1:** Latency benchmark matrix
  Source: `outputs/task1_full_benchmark.csv` or `task1_eval.txt`
- **Table 2:** Quality benchmark matrix
  Source: `outputs/task1_full_benchmark.csv` or `task1_eval.txt`
- **Figure 1:** Progressive training pipeline
  Source: terminal/training screenshots from `scripts/run_progressive_train.py`
- **Figure 2:** Rank comparison image grid
  Source: `outputs/benchmark_r4_256px.png`, `outputs/benchmark_r8_256px.png`, `outputs/benchmark_r16_256px.png`, `outputs/benchmark_r4_512px.png`, `outputs/benchmark_r8_512px.png`, `outputs/benchmark_r16_512px.png`
- **Figure 3:** Dynamic rank selector screenshot
  Source: Streamlit app UI from `app.py`
- **Figure 4:** A/B comparison screenshot
  Source: Streamlit A/B Playground from `app.py`
