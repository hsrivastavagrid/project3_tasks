# Task 2 Report
## Style Consistency Scoring and Evaluation Framework

## 1. Task Description
This task focused on building an automated evaluation framework for measuring the quality of a style LoRA adapter. The main objective was to move beyond purely visual inspection and create a repeatable local pipeline that could score generated images for:
- prompt adherence
- style consistency
- output diversity
- style leakage / failure cases

The intended system needed to generate a controlled evaluation batch, compute CLIP-based metrics, surface failure modes, and support before/after comparison of style transfer behaviour.

## 2. Objective
The goal of Task 2 was to create a reproducible local evaluation workflow that could objectively assess whether the LoRA adapter:
- preserves the requested prompt content
- applies the learned style consistently
- maintains sufficient diversity
- does not over-apply the style to unrelated prompts

This framework was designed to guide both model selection and future data collection improvements.

## 3. Procedure
The Task 2 workflow was carried out in the following stages:

1. A fixed prompt set was defined to generate a controlled batch of test images.
2. Each prompt was evaluated across multiple seeds to reduce single-sample bias.
3. CLIP-based prompt adherence was computed using image-text similarity.
4. CLIP-based style consistency was computed using image-image similarity against reference style images.
5. A diversity score was computed from inter-image similarity across the generated batch.
6. A diagnostic dashboard was used to inspect score distributions and prompt-style trade-offs.
7. A style leakage analysis was performed by comparing base-model outputs and LoRA outputs on out-of-domain prompts.

## 4. Technical Implementation Details
The evaluation framework used CLIP embeddings as the shared representation for all metrics.

- **Prompt Adherence:** measured by comparing each generated image embedding against the corresponding prompt embedding.
- **Style Consistency:** measured by comparing each generated image embedding against a set of reference training images.
- **Diversity:** measured by computing inter-image similarity across the generated evaluation set.
- **Style Leakage:** measured by generating the same prompt before and after LoRA injection and comparing the semantic score shift.

The main Task 2 implementation components were:
- a generation-and-scoring pipeline for prompt adherence and style consistency
- a CLIP-based evaluation utility layer
- a leakage detector for out-of-domain prompts
- a Streamlit dashboard for visual diagnostics

## 5. Evidence

### 5.1 Evaluation Pipeline Evidence
[Insert Figure 1 here: evaluation pipeline output or generated evaluation samples
Source: generated evaluation images from `outputs/eval_p*_s*.png`]

[Insert Figure 2 here: prompt-style dashboard screenshot
Source: Diagnostic Dashboard tab in the Streamlit app defined in `app.py`]

### 5.2 Leakage and Failure-Case Evidence
[Insert Figure 3 here: before/after style leakage comparison images
Source: `outputs/task2_leakage/before_0.png` to `before_3.png` and `outputs/task2_leakage/after_0.png` to `after_3.png`]

[Insert Figure 4 here: failure-case examples with low style consistency
Source: identify low-scoring rows from `outputs/evaluation_scores.csv` and pair them with the corresponding `outputs/eval_p*_s*.png` images]

## 6. Results

### 6.1 Aggregate Evaluation Results
The current saved evaluation run contains `50` generated images (`10 prompts × 5 seeds`) with the following average metrics:

- **Average Prompt Adherence:** `0.3211`
- **Average Style Consistency:** `0.5493`
- **Average Inference Latency:** `11.2808 s`
- **Global Diversity (Inter-image similarity):** `0.5956`

### 6.2 Tables
[Insert Table 1 here: aggregate Task 2 metrics summary
Source: `outputs/evaluation_scores.csv` and `outputs/global_metrics.txt`]

[Insert Table 2 here: style leakage detector results
Source: `outputs/task2_leakage/task2_leakage_report.csv`]

The saved leakage results were:

| Prompt (truncated) | Base Score | LoRA Score | Leakage Penalty |
|---|---:|---:|---:|
| A plate of spaghetti with meat... | 35.65 | 35.34 | 0.31 |
| A golden retriever playing fet... | 38.26 | 38.40 | -0.14 |
| A sleek modern sports car driv... | 32.39 | 32.77 | -0.39 |
| A futuristic space station orb... | 30.15 | 31.91 | -1.76 |

### 6.3 Key Findings
The current results indicate:

- The adapter maintains a reasonable balance between prompt fidelity and style transfer, with average prompt adherence `0.3211` and average style consistency `0.5493`.
- The best recorded style consistency in the current run reached `0.6408`, while the weakest case dropped to `0.4468`, showing that style application is generally stable but still prompt-sensitive.
- The diversity score of `0.5956` suggests the outputs remain stylistically related without fully collapsing into near-identical generations.
- The leakage detector did not show severe semantic collapse overall; the average leakage penalty was `-0.495`, with the worst positive penalty being `0.31`.

## 7. Discussion
Task 2 shows that CLIP-based evaluation is a practical local framework for auditing LoRA quality. Rather than relying only on manual review, the project now supports:
- batch generation
- prompt-vs-style analysis
- diversity estimation
- targeted style leakage checks

One of the most interesting outcomes is the negative average leakage penalty (`-0.495`). In this setup, a negative penalty means the LoRA-injected model often achieved equal or better CLIP semantic alignment than the base model on the tested out-of-domain prompts. The safest interpretation is not that the LoRA somehow became universally smarter, but that the learned style prior did not destructively overwrite the base model’s semantic competence for these prompts. In several cases, the additional low-rank update may even have regularized the generated image toward cleaner CLIP-recognizable features rather than causing harmful concept bleed.

The current evaluation setup is especially useful for comparing model variants under a consistent protocol. It also makes it easier to identify whether poor generations are caused by weak prompt following, weak style transfer, or over-aggressive style injection. At the same time, the leakage detector should still be interpreted conservatively because it currently covers only a small out-of-domain prompt set.

## 8. Conclusion
Task 2 successfully established a local automated evaluation framework for LoRA quality assessment. The system now supports:

- per-image prompt adherence scoring
- per-image style consistency scoring
- batch-level diversity measurement
- failure-case surfacing
- out-of-domain leakage testing
- before/after comparison of style application

Overall, the task provides a solid measurement layer for future LoRA experiments and model selection decisions.

## 9. Appendix
Suggested inserts for the final shared version:
- **Table 1:** Aggregate Task 2 evaluation metrics
  Source: `outputs/evaluation_scores.csv` and `outputs/global_metrics.txt`
- **Table 2:** Style leakage report
  Source: `outputs/task2_leakage/task2_leakage_report.csv`
- **Figure 1:** Evaluation sample grid
  Source: `outputs/eval_p*_s*.png`
- **Figure 2:** Diagnostic dashboard screenshot
  Source: Streamlit Diagnostic Dashboard in `app.py`
- **Figure 3:** Before/after leakage examples
  Source: `outputs/task2_leakage/before_*.png` and `outputs/task2_leakage/after_*.png`
- **Figure 4:** Lowest style-consistency examples
  Source: locate the weakest rows from `outputs/evaluation_scores.csv` and match them with `outputs/eval_p*_s*.png`
