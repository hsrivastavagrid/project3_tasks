# Personal Style LoRA Adapter for Stable Diffusion

This repository is a full LoRA experimentation project built around Stable Diffusion 1.5, SDXL baselines, style evaluation, caption augmentation, and real-time style interpolation. It includes:

- Training scripts
- Evaluation pipelines
- A Streamlit dashboard
- Example datasets
- Generated outputs and reports

If someone clones this repo and wants to run it without surprises, the safest path is:

1. Use Python `3.10`, `3.11`, or `3.12`
2. Create a fresh virtual environment
3. Install `requirements.txt`
4. Launch the Streamlit app with `streamlit run app.py`

Python `3.13+` may work in some environments, but older Streamlit builds can behave inconsistently there. The repo includes `.streamlit/config.toml` to reduce watcher/event-loop issues, but Python `3.10-3.12` is still the recommended range.

## What This Repo Does

The project is organized around five tasks:

1. Task 1: Progressive LoRA training and inference with dynamic adapter selection.
2. Task 2: Style-consistency evaluation, failure detection, and leakage analysis.
3. Task 3: Injection-point ablation across attention, FFN, and combined LoRA targets.
4. Task 4: Caption generation, hybrid caption editing, and caption-based dataset building.
5. Task 5: Real-time style interpolation and blended generation between LoRA adapters.

## Task-Wise Techniques And Results

### Task 1: Multi-Resolution LoRA Training

Techniques implemented:

- Progressive training from `256px` to `512px`
- Separate LoRA ranks `4`, `8`, and `16`
- Memory-aware rank selection in the Streamlit app
- Adapter hot-swapping without rebuilding the base model
- SD 1.5 + LoRA vs raw SDXL A/B comparison

Results obtained:

- `Rank 8` gave the best overall quality-speed trade-off in the saved benchmark
- Benchmark latencies at `512px` were:
  - Rank 4: `13.10 s`
  - Rank 8: `13.23 s`
  - Rank 16: `13.44 s`
- CLIP scores at `512px` were:
  - Rank 4: `27.56`
  - Rank 8: `28.24`
  - Rank 16: `28.15`
- Main takeaway: moving from `256px` to `512px` had a much larger runtime cost than increasing LoRA rank

### Task 2: Style Consistency Evaluation

Techniques implemented:

- CLIP-based prompt adherence scoring
- CLIP-based style consistency scoring against reference images
- Diversity scoring across generated outputs
- Failure-case detection and HTML gallery generation
- Leakage testing on out-of-domain prompts

Results obtained:

- Evaluation run covered `50` images (`10 prompts x 5 seeds`)
- Average prompt adherence: `0.3211`
- Average style consistency: `0.5493`
- Global diversity: `0.5956`
- Average inference latency: `11.2808 s`
- Leakage remained mild overall, with average leakage penalty `-0.495`

### Task 3: Injection-Point Ablation

Techniques implemented:

- Four target strategies:
  - attention-only
  - ffn-only
  - attention + ffn
  - all-layers
- Adapter-size and latency auditing
- SVD-based layer importance analysis
- Cross-layer interference checks

Results obtained:

- `ffn-only` produced the smallest adapter: `5.35 MB`
- `attention-only` adapter size: `6.13 MB`
- `attention + ffn` adapter size: `11.47 MB`
- `all-layers` adapter size: `27.95 MB`
- Saved latency results ranged from `13.19 s` to `13.99 s`
- Main takeaway: broader injection increased adapter size much more than it improved runtime behavior

### Task 4: Caption Generation And Augmentation

Techniques implemented:

- BLIP caption generation
- Editable BLIP captions in the Streamlit UI
- Manual and hybrid captioning flows
- Augmented caption tracks
- LLM-based paraphrasing workflow
- End-to-end crop -> caption -> save dataset pipeline

Results obtained:

- `BLIP Only` had the best prompt-following score: `0.310125`
- `Simple Manual` had the highest style consistency: `0.60364`
- `Simple Manual` also had the highest detail accuracy: `0.239045`
- `Augmented` remained competitive with style consistency `0.59118`
- Main takeaway: caption strategy measurably changes the trade-off between prompt fidelity and stylistic strength

### Task 5: Style Interpolation And Blending

Techniques implemented:

- Weighted PEFT-based adapter blending
- Real-time single-image interpolation
- Fixed-seed 10-frame interpolation sequences
- Pairwise style-space exploration matrix
- Smoothness estimation from frame-to-frame pixel shifts

Results obtained:

- `5` style adapters are wired into the interpolation workflow:
  - manga
  - cubism
  - anime
  - oil painting
  - watercolor
- Sequence generation uses `10` interpolation steps
- The orbit-style exploration produces a `4 x 4` matrix (`16` generated images)
- This task is implementation-complete, but unlike Tasks 1-4 it does not yet archive a single final numeric summary table in `outputs/`

## Recommended Environment

### Hardware

- Apple Silicon Mac with MPS support is the primary target.
- CUDA GPUs should work for most scripts with small adjustments.
- At least `16 GB` RAM is recommended.
- `24 GB+` RAM is preferable if you plan to compare against SDXL frequently.

### Software

- Python `3.10-3.12`
- `pip`
- Internet access on first run to download Hugging Face models if they are not already cached locally

## Installation

```bash
git clone <your-repo-url>
cd sd-lora

python3.12 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Optional sanity checks:

```bash
python -c "import torch; print(torch.__version__)"
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
python -c "import streamlit; print(streamlit.__version__)"
```

## Fastest Way To Run The Project

If you mostly want to inspect the project and use the dashboard:

```bash
source venv/bin/activate
streamlit run app.py
```

Notes:

- The repository already contains example `data/` and many precomputed `outputs/`.
- Tabs 2, 3, and parts of 4 can show existing artifacts immediately if the files are present.
- Tabs 1 and 5 may download or load large model weights on first use.

## Common Run Paths

### Run the Web App

```bash
streamlit run app.py
```

### Run the End-to-End Pipeline

```bash
python scripts/run_e2e_pipeline.py
```

### Prepare Data

```bash
python scripts/run_data_prep.py
```

### Train Progressive LoRA

```bash
python scripts/run_progressive_train.py
```

### Evaluate Style Consistency

```bash
python scripts/run_evaluation.py
python scripts/run_task2_failure_detection.py
python scripts/run_task2_leakage.py
```

### Run Ablation Studies

```bash
python scripts/run_ablation_study.py
python scripts/run_task3_full_audit.py
```

### Run Caption Experiments

```bash
python scripts/run_task4_experiment.py
python scripts/run_task4_llm_augment.py
python scripts/run_task4_final_metrics.py
```

## Streamlit App Overview

The main app is [app.py](./app.py).

- Tab 1: Progressive LoRA inference, adapter loading, and SD 1.5 vs SDXL A/B comparison
- Tab 2: Evaluation metrics, leakage examples, and failure gallery
- Tab 3: Ablation dashboard, interference metrics, and SVD visualizations
- Tab 4: Caption generation, BLIP editing, manual captioning, and dataset preview
- Tab 5: Style blending, interpolation sequences, and smoothness analysis

## Repository Map

This section explains what each top-level folder is for and what files live inside it.

### Root Files

- `app.py`
  - Main Streamlit dashboard.
- `requirements.txt`
  - Pinned Python dependencies.
- `.streamlit/config.toml`
  - Streamlit runtime config. Uses polling-based file watching to avoid certain event-loop and watcher issues.
- `project.txt`
  - Original project brief and task descriptions.
- `TASK1_USAGE_GUIDE.md`
  - Notes and usage help for Task 1.
- `TASK2_ENHANCEMENT_SUMMARY.md`
  - Summary of Task 2 additions and improvements.
- `TASK2_FAILURE_ANALYSIS.md`
  - Failure detection/dashboard notes for Task 2.
- `task1_eval.txt`, `task3_eval.txt`, `task4_eval.txt`
  - Evaluation notes captured during development.
- `task1_metrics.png`, `task5_arch.png`
  - Standalone figures referenced during experimentation.

### `assets/`

Static images used for documentation and architecture context.

Files:

- `assets/lora_attention.png`
- `assets/lora_ffn.png`
- `assets/sd1.5.png`
- `assets/sdxl.png`

### `docs/`

Supplementary documentation and longer-form reports.

Files:

- `docs/README.md`
  - Older, longer walkthrough of the project and workflow.
- `docs/evaluation_metrics_report.md`
  - Notes/reporting around evaluation metrics.

### `src/`

Reusable Python modules used by the training and inference scripts.

#### `src/data/`

- `src/data/__init__.py`
- `src/data/progressive_loader.py`
  - Dataset loader for progressive-resolution training.

#### `src/models/`

- `src/models/__init__.py`
- `src/models/lora_targets.py`
  - Target-module definitions for LoRA injection.
- `src/models/peft_router.py`
  - Shared router that loads, swaps, blends, and runs LoRA adapters in the app.

#### `src/utils/`

- `src/utils/__init__.py`
- `src/utils/metrics.py`
  - Metrics helpers used in evaluation flows.
- `src/utils/mps_profiler.py`
  - Apple Silicon / MPS profiling helpers.
- `src/utils/svd_analyzer.py`
  - SVD-based analysis utilities for Task 3.

### `scripts/`

Primary runnable scripts for each task.

Files:

- `scripts/download_hf_dataset.py`
  - Downloads the source dataset from Hugging Face.
- `scripts/generate_task1_report.py`
  - Generates a report for Task 1 results.
- `scripts/generate_task4_eval.py`
  - Produces Task 4 evaluation artifacts.
- `scripts/run_ablation_study.py`
  - Runs Task 3 injection-point experiments.
- `scripts/run_data_prep.py`
  - Prepares and captions training data.
- `scripts/run_e2e_pipeline.py`
  - Orchestrates a broader end-to-end pipeline.
- `scripts/run_evaluation.py`
  - Generates Task 2 evaluation outputs and metrics.
- `scripts/run_latency_benchmark.py`
  - Benchmarks inference/runtime latency.
- `scripts/run_progressive_train.py`
  - Progressive multi-resolution LoRA training entrypoint.
- `scripts/run_task1_benchmark.py`
  - Task 1 benchmark script.
- `scripts/run_task1_enhanced_benchmark.py`
  - Expanded Task 1 benchmarking and reporting.
- `scripts/run_task2_failure_detection.py`
  - Detects poor-performing generations and builds the failure gallery.
- `scripts/run_task2_leakage.py`
  - Measures style leakage on out-of-domain prompts.
- `scripts/run_task3_full_audit.py`
  - Full Task 3 audit including interference and SVD-related outputs.
- `scripts/run_task4_experiment.py`
  - Task 4 experiment driver across caption strategies.
- `scripts/run_task4_final_metrics.py`
  - Computes final Task 4 metrics.
- `scripts/run_task4_llm_augment.py`
  - LLM-based caption augmentation for Task 4.
- `scripts/run_task4_metrics.py`
  - Task 4 metrics helper/evaluation script.

### `legacy_scripts/`

Older versions of the pipeline kept for reference.

Files:

- `legacy_scripts/01_prepare_data.py`
- `legacy_scripts/02_train_lora.py`
- `legacy_scripts/03_train_lora_sdxl.py`
- `legacy_scripts/04_train_sweep.py`
- `legacy_scripts/05_run_matrix.py`
- `legacy_scripts/06_eval_clip.py`
- `legacy_scripts/07_train_lora_ffn.py`
- `legacy_scripts/08_train_lora_ffn_sdxl.py`
- `legacy_scripts/09_generate_sdxl_eval.py`
- `legacy_scripts/10_comprehensive_eval.py`

These are useful for understanding the project’s evolution, but new users should start with `scripts/` and `app.py`.

### `data/`

Training and experiment datasets.

At the root of `data/`:

- `data/manga_000.jpg` through `data/manga_099.jpg`
  - Example manga training images.
- `data/manga_000.txt` through `data/manga_099.txt`
  - Paired text captions for the root manga images.
- `data/metadata.jsonl`
  - Caption metadata index.

Subfolders:

- `data/raw/`
  - Raw input images for the base manga dataset.
- `data/processed/`
  - Processed manga dataset with `metadata.jsonl`.
- `data/raw_anime/`, `data/raw_cubism/`, `data/raw_oil/`, `data/raw_watercolor/`
  - Raw style-source datasets for Task 5 and style-specific experiments.
- `data/processed_anime/`, `data/processed_cubism/`, `data/processed_oil/`, `data/processed_watercolor/`
  - Processed versions of the style datasets, usually including `metadata.jsonl`.
- `data/processed_custom_test/`
  - Custom processed set used for specific experiments.
- `data/task4_blip/`
  - BLIP-captioned Task 4 dataset variant.
- `data/task4_simple/`
  - Manually captioned or simpler-caption Task 4 dataset variant.
- `data/task4_augmented/`
  - Augmented caption dataset variant.
- `data/task4_llm_augmented/`
  - LLM-augmented caption dataset variant.

### `outputs/`

Generated artifacts, trained adapters, dashboards, and reports. This is the main results folder.

Key files at the root of `outputs/`:

- `outputs/evaluation_scores.csv`
- `outputs/global_metrics.txt`
- `outputs/task1_enhanced_benchmark.csv`
- `outputs/task1_full_benchmark.csv`
- `outputs/task1_latency_matrix.csv`
- `outputs/task1_tradeoff_curves.png`
- `outputs/task2_failure_gallery.html`
- `outputs/task2_failures_catalog.csv`
- `outputs/task3_ablation_dashboard.csv`
- `outputs/task3_interference_metrics.json`
- `outputs/task4_clip_analysis.csv`
- `outputs/svd_heatmap_lora_attention-ffn.png`
- `outputs/eval_p*_s*.png`
  - Evaluation images for Task 2.
- `outputs/benchmark_r*_*.png`
  - Task 1 benchmark images.

Important subfolders:

- `outputs/progressive_lora/`
  - Saved LoRA adapters, including `lora_rank_4`, `lora_rank_8`, `lora_rank_16`, `lora_manga`, `lora_anime`, `lora_cubism`, `lora_oilpainting`, `lora_watercolor`, and Task 4 variants.
- `outputs/reports/`
  - Generated markdown reports such as `task1_report.md`, `task2_report.md`, `task3_report.md`, `task4_report.md`, `task5_report.md`.
- `outputs/task2_leakage/`
  - Before/after leakage comparison images and reports.
- `outputs/task4_dataset/`
  - Images and `captions.csv` created from the Streamlit caption workflow.
- `outputs/task4_final_eval/`
  - Final Task 4 metrics and master report.
- `outputs/task4_comparison/`
  - Task 4 comparison artifacts.
- `outputs/ablation_study/`
  - Task 3 ablation outputs.
- `outputs/output_lora/`, `outputs/output_lora_sdxl/`
  - Trained adapter outputs from earlier flows.
- `outputs/sweep_eval/`, `outputs/sweep_eval_ffn/`, `outputs/sweep_eval_sdxl/`, `outputs/sweep_eval_sdxl_ffn/`
  - Hyperparameter sweep evaluation outputs.
- `outputs/sweep_weights/`, `outputs/sweep_weights_ffn/`, `outputs/sweep_weights_sdxl_ffn/`
  - Saved weights from sweep experiments.

### `venv/`

Local virtual environment created on the development machine.

Contents:

- `venv/bin/`
- `venv/include/`
- `venv/lib/`
- `venv/share/`
- `venv/pyvenv.cfg`

This folder is not required for other users. They should create their own virtual environment instead of relying on this one.

### `__pycache__/`, `src/__pycache__/`, `scripts/__pycache__/`

Python bytecode caches generated automatically during local runs. These are not part of the source logic.

## What A New User Should Read First

If someone is opening the repo for the first time:

1. Start with this `README.md`
2. Open `app.py` to understand the Streamlit UI entrypoint
3. Check `scripts/` for task-specific runnable scripts
4. Check `src/` for reusable logic
5. Inspect `outputs/` if you want to see example results without re-running training

## Troubleshooting

### 1. Streamlit opens but some tabs show warnings

That usually means the corresponding precomputed CSVs, images, or reports are missing from `outputs/`. The app will still run, but that tab will only fully populate after the relevant script is executed.

### 2. First model load is slow

This is expected. The first run may download Hugging Face models and warm the local cache.

### 3. Streamlit watcher or event loop errors

The repo includes `.streamlit/config.toml` with polling-based watching. If you still hit issues, use Python `3.10-3.12` in a fresh environment.

### 4. SDXL comparisons feel slow

That is normal on Apple Silicon. The SDXL baseline is much heavier than the SD 1.5 + LoRA path.

### 5. Uploading images or generating captions feels stateful

The Streamlit app uses session state to keep captions, generated images, and active-tab behavior stable across reruns.

## Minimal Reproduction Setup For Reviewers

If a reviewer only wants to run the app and inspect the included outputs:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

That is the shortest supported path to get the repository running locally.
