# Task 3 Report
## LoRA Injection Point Ablation Study

## 1. Task Description
This task investigated how the LoRA injection point inside the Stable Diffusion U-Net affects adapter efficiency and style transfer behaviour. Rather than assuming that all target layers contribute equally, the goal was to compare multiple injection strategies and determine which parts of the network contribute most to the learned style.

The ablation covered four configurations:
- `attention-only`
- `ffn-only`
- `attention + ffn`
- `all-layers`

The broader purpose of this task was to determine whether a smaller, more targeted LoRA configuration could preserve most of the style quality while reducing adapter size and inference overhead.

## 2. Objective
The goal of Task 3 was to study the trade-off between:
- adapter size
- inference latency
- style transfer strength
- interaction between attention and feed-forward pathways

The intended outcome was to identify whether a limited injection strategy could deliver near-full style performance at lower cost.

## 3. Procedure
The Task 3 workflow was performed in the following stages:

1. A common training configuration was fixed for all ablation runs.
2. Four LoRA injection strategies were defined and trained independently.
3. Each adapter was saved in isolation so weights from one strategy did not contaminate another.
4. The resulting adapters were audited for file size and inference latency.
5. A layer-wise SVD analysis was performed to estimate which parts of the U-Net absorbed the largest LoRA updates.
6. A cross-layer interference check was run to estimate whether broader injection introduced conflict relative to the attention-only baseline.

## 4. Technical Implementation Details
The ablation logic was implemented by mapping each strategy to different target modules inside the U-Net:

- **Attention-only:** `to_q`, `to_k`, `to_v`, `to_out.0`
- **FFN-only:** `ff.net.0.proj`, `ff.net.2`
- **Attention + FFN:** union of both target sets
- **All-layers:** wider regex-based targeting of attention, FFN, projection, and convolution blocks

Each run used the same base model and the same saved-style training setup. The core ablation runner reloaded a fresh U-Net for every strategy to ensure isolation between experiments.

After training, the adapters were analyzed using:
- directory size measurement
- inference latency timing
- SVD decomposition of LoRA matrices
- CLIP-image embedding comparison for a simple cross-layer interference estimate

## 5. Evidence

### 5.1 Trained Ablation Artifacts
[Insert Figure 1 here: screenshot or folder view of the four ablation adapter outputs
Source: `outputs/ablation_study/lora_attention-only/`, `outputs/ablation_study/lora_ffn-only/`, `outputs/ablation_study/lora_attention-ffn/`, `outputs/ablation_study/lora_all-layers/`]

### 5.2 SVD / Layer-Wise Evidence
[Insert Figure 2 here: SVD heatmap showing layer/block importance
Source: `outputs/svd_heatmap_lora_attention-ffn.png`]

### 5.3 Audit and Comparison Evidence
[Insert Figure 3 here: Task 3 audit dashboard table or screenshot
Source: `outputs/task3_ablation_dashboard.csv`]

[Insert Figure 4 here: ablation generation comparison images, if available
Source: generate or capture from the ablation adapters in `outputs/ablation_study/` using the same prompt/seed protocol]

## 6. Results

### 6.1 Adapter Size and Latency
The saved audit results are:

- `attention-only`: `6.13 MB`, `13.28 s`
- `ffn-only`: `5.35 MB`, `13.19 s`
- `attention-ffn`: `11.47 MB`, `13.53 s`
- `all-layers`: `27.95 MB`, `13.99 s`

### 6.2 Tables
[Insert Table 1 here: adapter size and inference latency comparison
Source: `outputs/task3_ablation_dashboard.csv`]

[Insert Table 2 here: layer-wise SVD summary or block-level importance table
Source: derive from `src/utils/svd_analyzer.py` output or the heatmap data used to create `outputs/svd_heatmap_lora_attention-ffn.png`]

The size gap is especially notable: `all-layers` (`27.95 MB`) is more than five times larger than `ffn-only` (`5.35 MB`) while adding less than one second of latency relative to the smallest strategies. This makes the ablation primarily a parameter-efficiency question rather than a pure runtime question.

### 6.3 Key Findings
The current ablation audit indicates:

- `FFN-only` produced the smallest adapter (`5.35 MB`).
- `Attention-only` remained compact while preserving a similar latency profile.
- `Attention + FFN` roughly doubled the adapter size relative to single-path strategies.
- `All-layers` was substantially larger (`27.95 MB`) while providing only a modest latency increase, suggesting diminishing efficiency.
- The SVD analysis provides evidence that the learned update is not uniformly distributed across the network and can be inspected block-by-block.

## 7. Discussion
Task 3 demonstrates that LoRA injection strategy has a meaningful effect on parameter footprint and runtime efficiency. A narrow target set can substantially reduce adapter size without requiring a full-network adaptation strategy.

The current evidence suggests that:
- single-path strategies are materially more compact
- combined strategies increase capacity but also cost
- all-layer targeting is the most expensive option and may not be necessary for practical style transfer

Architecturally, attention-path adaptation is often the most style-relevant because attention layers control how text-conditioned tokens are mapped onto spatial feature structure inside the denoising process. In contrast, FFN layers act more like local feature transformers: they can enrich texture, tone, and feature statistics, but they do not govern token-to-image alignment as directly as attention projections do. This helps explain why attention-based LoRA updates are usually strong candidates for compact style transfer, while FFN updates may behave more like supportive refinement terms.

The SVD-based layer analysis is especially useful because it provides a mathematical view of where the learned low-rank updates are concentrated inside the U-Net. Instead of treating all target modules as equally valuable, the decomposition offers a way to identify whether style information clusters in structurally meaningful blocks.

## 8. Conclusion
Task 3 successfully established a working ablation framework for LoRA injection-point analysis. The system now supports:

- four isolated injection strategies
- adapter size comparison
- inference latency comparison
- SVD-based layer importance visualization
- a basic cross-layer interference audit

Overall, this task provides a strong experimental base for identifying more efficient LoRA target configurations in future work.

## 9. Appendix
Suggested inserts for the final shared version:
- **Table 1:** Adapter size and latency comparison
  Source: `outputs/task3_ablation_dashboard.csv`
- **Table 2:** Layer-wise importance summary
  Source: `src/utils/svd_analyzer.py` outputs / aggregated SVD values
- **Figure 1:** Four trained ablation adapters
  Source: `outputs/ablation_study/`
- **Figure 2:** SVD heatmap
  Source: `outputs/svd_heatmap_lora_attention-ffn.png`
- **Figure 3:** Ablation dashboard screenshot
  Source: `outputs/task3_ablation_dashboard.csv`
- **Figure 4:** Generated image comparison across strategies
  Source: images produced from the four ablation adapters under a fixed prompt and seed
