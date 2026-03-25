# Task 4 Report
## Caption Generation and Data Augmentation Pipeline

## 1. Task Description
This task focused on building a caption-driven data preparation and training workflow for style LoRA adaptation. The goal was to test how different captioning strategies affect style generalization, prompt following, and output detail quality.

The task explored three main caption sources:
- automatically generated captions
- simple manual captions
- augmented or expanded captions

It also extended the pipeline toward a broader end-to-end workflow that could crop user images, generate captions, augment them, and launch LoRA training automatically.

## 2. Objective
The objective of Task 4 was to determine how caption quality influences LoRA training outcomes. In particular, the task aimed to measure whether richer or augmented captions improve:
- prompt following
- style consistency
- detail accuracy
- robustness of the training pipeline

This task also aimed to reduce manual effort by building a more reusable captioning and augmentation workflow.

## 3. Procedure
The Task 4 workflow was carried out in the following stages:

1. A common image set was duplicated into separate caption tracks.
2. Three caption strategies were prepared:
   - BLIP-generated captions
   - simplified manual captions
   - augmented captions with additional descriptive tokens
3. A separate LoRA adapter was trained for each caption track.
4. A CLIP-based evaluation protocol was run across 20 prompts for all trained adapters.
5. Additional final metrics were computed for:
   - prompt following
   - style consistency
   - detail accuracy
6. A broader end-to-end pipeline was implemented for crop -> caption -> augment -> train automation.
7. A separate LLM-based paraphrasing workflow was added for synthetic caption rewriting.

## 4. Technical Implementation Details
Task 4 combines dataset creation, caption generation, LoRA training, and evaluation into a single experimental workflow.

The implementation includes:
- BLIP caption generation for automatic captioning
- manual/simple prompt generation for a lightweight baseline
- augmented caption expansion for richer conditioning
- optional LLM-based rewriting using Flan-T5
- LoRA training runs per caption track
- CLIP-based metric evaluation across a fixed 20-prompt test set

The end-to-end automation pipeline was designed so that arbitrary user images could be:
- cropped to square format
- captioned automatically
- optionally augmented
- packed into metadata
- sent into the LoRA training pipeline

## 5. Evidence

### 5.1 Caption Track and Training Evidence
[Insert Figure 1 here: screenshot or folder view of the three Task 4 caption datasets and adapters
Source: `data/task4_blip/`, `data/task4_simple/`, `data/task4_augmented/`, and `outputs/progressive_lora/lora_task4_blip_only/`, `outputs/progressive_lora/lora_task4_simple_manual/`, `outputs/progressive_lora/lora_task4_augmented/`]

[Insert Figure 2 here: screenshot of the end-to-end captioning / data-prep workflow
Source: `scripts/run_e2e_pipeline.py`, `scripts/run_task4_experiment.py`, or the Dataset Helper tab in `app.py`]

### 5.2 Evaluation Evidence
[Insert Figure 3 here: comparison images across caption tracks
Source: `outputs/task4_comparison/comparison_blip_only.png`, `outputs/task4_comparison/comparison_simple_manual.png`, `outputs/task4_comparison/comparison_augmented.png`]

[Insert Figure 4 here: final Task 4 evaluation summary or table screenshot
Source: `outputs/task4_final_eval/task4_master_report.txt` and `outputs/task4_final_eval/task4_full_metrics.csv`]

## 6. Results

### 6.1 Final Caption-Track Summary
The final saved Task 4 summary reports:

- **Augmented**
  - Prompt Following: `0.300815`
  - Style Consistency: `0.59118`
  - Detail Accuracy: `0.237030`

- **BLIP Only**
  - Prompt Following: `0.310125`
  - Style Consistency: `0.58998`
  - Detail Accuracy: `0.234330`

- **Simple Manual**
  - Prompt Following: `0.302390`
  - Style Consistency: `0.60364`
  - Detail Accuracy: `0.239045`

### 6.2 Tables
[Insert Table 1 here: average Task 4 caption-track comparison
Source: `outputs/task4_final_eval/task4_master_report.txt`]

[Insert Table 2 here: full per-prompt Task 4 metrics
Source: `outputs/task4_final_eval/task4_full_metrics.csv`]

### 6.3 Key Findings
The current Task 4 results indicate:

- `BLIP Only` achieved the strongest prompt-following score.
- `Simple Manual` produced the highest style consistency and the highest detail accuracy in the saved final summary.
- The three tracks performed relatively close to one another, suggesting that caption formulation affects the output, but not always in a dramatic way.
- The pipeline now supports both simple augmentation and true LLM-based caption rewriting as reusable preprocessing strategies.

## 7. Discussion
Task 4 shows that caption engineering has a measurable impact on LoRA behaviour. Even with the same image set, changing caption structure alters the trade-off between semantic prompt preservation and stylistic alignment.

The strongest numerical anomaly is that `simple_manual` achieved the highest saved style consistency (`0.60364`) and the highest detail accuracy (`0.239045`) while not achieving the best prompt-following score. This should not automatically be treated as a pure win. A plausible interpretation is that the simpler caption track reduced textual variability enough that the adapter leaned more aggressively into the dominant visual prior of the training set. That can increase apparent style consistency, but it may also indicate weaker semantic disentanglement between subject content and style conditioning.

For that reason, the `simple_manual` result is best interpreted as a warning signal as much as a success signal. It may reflect a partial collapse toward a narrower conditioning manifold rather than genuinely better caption semantics. By contrast, the `BLIP Only` track achieved the strongest prompt following (`0.310125`), which suggests richer captions can help preserve subject identity even if they do not maximize style consistency.

The results therefore suggest that:
- simpler captions can increase stylistic concentration, but possibly at the cost of broader text conditioning robustness
- BLIP-generated captions can preserve prompt semantics more reliably
- augmented captions can enrich conditioning, though they do not automatically dominate across every metric

Just as importantly, the task now provides a reusable workflow for testing future caption strategies rather than relying on one fixed metadata format.

## 8. Conclusion
Task 4 successfully established a caption-centric LoRA training and evaluation workflow. The system now supports:

- multiple caption tracks
- automated caption generation
- synthetic caption augmentation
- LLM-based caption rewriting
- comparative LoRA training across caption sources
- final evaluation on prompt following, style consistency, and detail accuracy
- an end-to-end pipeline from raw images to training-ready LoRA data

Overall, this task provides a strong base for future caption ablations and data-centric LoRA experiments.

## 9. Appendix
Suggested inserts for the final shared version:
- **Table 1:** Caption-track summary table
  Source: `outputs/task4_final_eval/task4_master_report.txt`
- **Table 2:** Full per-prompt Task 4 metrics
  Source: `outputs/task4_final_eval/task4_full_metrics.csv`
- **Figure 1:** Caption track datasets and adapters
  Source: `data/task4_blip/`, `data/task4_simple/`, `data/task4_augmented/`, and `outputs/progressive_lora/lora_task4_*`
- **Figure 2:** End-to-end pipeline or dataset helper screenshot
  Source: `scripts/run_e2e_pipeline.py`, `scripts/run_task4_experiment.py`, or Streamlit UI in `app.py`
- **Figure 3:** Caption-track comparison images
  Source: `outputs/task4_comparison/`
- **Figure 4:** Final evaluation report screenshot
  Source: `outputs/task4_final_eval/task4_master_report.txt`
