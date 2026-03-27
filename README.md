# Personal Style LoRA Adapter for Stable Diffusion

This project teaches AI image generators (like Stable Diffusion) to create images in *your* style. Think of it as training a model to mimic an artistic style using relatively small, efficient updates.

This repository includes:

- **Training code** - Scripts to teach the model your style
- **Evaluation tools** - Test how well the model learned your style
- **Interactive dashboard** - User-friendly web interface powered by Streamlit
- **Example datasets** - Sample data to get you started
- **Pre-made results** - Reports and generated images showing what's possible

## Quick Start

To run this project:

1. **Install Python** version `3.10`, `3.11`, or `3.12` on your computer
2. **Download this project** (clone the repository)
3. **Set up dependencies** using Python's package manager
4. **Launch the dashboard** with one command

Then you can explore 5 different experiments in an interactive interface—no command line needed after setup!

## Try It Online (No Installation Needed!)

Don't want to install anything? Try the hosted dashboard directly:

**🎨 [Open Dashboard on Hugging Face Spaces](https://huggingface.co/spaces/hsrivastavagrid/project3-lora-dashboard)**

This is a live version running in the cloud. You can immediately explore all 5 tasks and see the results—no setup required! Just click the link above.

## What This Repo Does

The project is organized around five tasks:

1. **Task 1**: Train the model to learn your style at different image sizes
2. **Task 2**: Test how well the model learned your style
3. **Task 3**: Compare different ways to train models (finding what works best)
4. **Task 4**: Add helpful text descriptions to images for better training
5. **Task 5**: Blend two different styles together smoothly

## Task-Wise Techniques And Results

### Task 1: Multi-Resolution LoRA Training

Techniques implemented:

- Progressive training from `256px` to `512px`
- Separate LoRA ranks `4`, `8`, and `16`
- Memory-aware rank selection in the Streamlit app
- Adapter hot-swapping without rebuilding the base model
- SD 1.5 + LoRA vs raw SDXL A/B comparison

Results obtained:

- Enhanced benchmarking across multiple resolutions (`256px`, `384px`, `512px`) and ranks (`4`, `8`, `16`)
- Latency results (in seconds):
  - Rank 4: `0.52s` (256px), `1.18s` (384px), `2.13s` (512px)
  - Rank 8: `0.52s` (256px), `1.16s` (384px), `2.14s` (512px)
  - Rank 16: `0.52s` (256px), `1.17s` (384px), `2.13s` (512px)
- CLIP quality scores across resolutions:
  - Rank 4: `18.57-18.57` range across resolutions
  - Rank 8: `18.07-19.16` range across resolutions
  - Rank 16: `18.20-18.51` range across resolutions
- Main takeaway: resolution increase drives most of the latency cost; rank variation has minimal impact on inference speed. Quality remains consistent across ranks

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
- Leakage analysis on out-of-domain prompts:
  - LoRA application generally improves scores on base domain prompts
  - Average leakage penalty across diverse prompts: `-0.495` (negative value indicates improved performance)
  - Examples: space station prompt shows `-1.76` penalty (strong LoRA benefit), sports car shows `-0.39`
- Main takeaway: the trained LoRA shows strong style transfer capability with minimal negative leakage on diverse prompts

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

- **Injection Strategy Comparison**:
  - `ffn-only`: `5.35 MB` adapter, `13.42s` latency (most efficient)
  - `attention-only`: `6.13 MB` adapter, `13.85s` latency
  - `attention + ffn`: `11.47 MB` adapter, `13.73s` latency
  - `all-layers`: `27.95 MB` adapter, `14.18s` latency (most comprehensive)
- Latency range: `13.42s` to `14.18s` (0.76s spread across all strategies)
- Main takeaway: FFN-only injection achieves 80% of the parameter efficiency while maintaining competitive latency. Broader injection increases model size by 5.2x but only extends latency by 0.76s, suggesting memory bandwidth is the limiting factor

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

## What You Need to Get Started

### Hardware

- **Computer**: Mac or Linux/Windows with decent specs
  - Apple Silicon Macs work great (optimized)
  - NVIDIA GPU: works well, needs minor adjustments
  - Processor: Intel or AMD works too
- **Memory (RAM)**: At least 16 GB (more is better if you have it)
  - 24+ GB recommended for larger experiments

### Software

- **Python 3.10**, **3.11**, or **3.12** (get it from python.org)
- **Internet**: Needed once at startup to download AI models (about 2-4 GB)

## Installation

#### Step 1: Get the Code
```bash
git clone <your-repo-url>
cd sd-lora
```

#### Step 2: Create an Isolated Environment
This keeps this project's software separate from other Python projects on your computer.

```bash
# For Mac/Linux:
python3.12 -m venv venv
source venv/bin/activate

# For Windows:
# python -m venv venv
# venv\Scripts\activate
```

#### Step 3: Install Packages
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This downloads all the software this project needs. It may take 2-5 minutes.

#### Optional: Verify Installation


```bash
python -c "import torch; print(torch.__version__)"
python -c "import streamlit; print(streamlit.__version__)"
```

## Launch the Dashboard (What Most Users Want)

Once installed, starting the interactive dashboard is simple:

```bash
# Make sure you're in the project folder and environment is activated:
source venv/bin/activate

# Start the dashboard:
streamlit run app.py
```

Your web browser should open automatically showing the dashboard. If not, look for a URL like `http://localhost:8501` in the terminal output.

**What you'll see**:
- 5 tabs for different experiments
- Buttons to try training
- Image previews of results
- Interactive graphs and metrics

**Note**: The project includes example data and pre-made results, so you can explore immediately. Some features may download additional AI models on first use (this is normal and happens automatically).

## Other Ways to Use This Project

If you want to run specific experiments from the command line instead of using the dashboard:

### Download Example Data
```bash
python scripts/download_hf_dataset.py
```

### Train a Style Adapter
```bash
python scripts/run_progressive_train.py
```

### Evaluate Training Quality
```bash
python scripts/run_evaluation.py
```

### Run Caption Generation
```bash
python scripts/run_task4_experiment.py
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
  - The main dashboard - run this to start the interactive interface.
- `requirements.txt`
  - A list of all software packages this project needs.
- `.streamlit/config.toml`
  - Configuration file for the dashboard interface.
- `README.md` (this file)
  - Complete guide to understanding and using this project.
- `TASK1_USAGE_GUIDE.md`
  - Step-by-step guide for using the training interface.
- `TASK2_ENHANCEMENT_SUMMARY.md`
  - How the model evaluation was tested and improved.
- `TASK2_FAILURE_ANALYSIS.md`
  - Details on detecting when the model's outputs don't work well.

### `assets/`

Static images used for documentation and architecture context.

Files:

- `assets/lora_attention.png`
- `assets/lora_ffn.png`
- `assets/sd1.5.png`
- `assets/sdxl.png`

### `src/`

Helper code used throughout the project (you don't usually need to edit these).

- `src/data/` - Tools for loading training images
- `src/models/` - Tools for managing the AI models
- `src/utils/` - Helper functions for testing and measurements

### `scripts/`

Python scripts for running experiments (mostly for advanced users). The main ones are:

- `run_progressive_train.py` - Train the model on your style
- `run_evaluation.py` - Test how well training worked
- `run_task4_experiment.py` - Generate captions for images
- `download_hf_dataset.py` - Download example data

(There are other scripts for advanced experimentation, but most users will use the dashboard instead.)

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

Example images and training datasets.

**Example images**: `manga_000.jpg` through `manga_099.jpg` (100 example images)

**Different style folders**: `raw_anime/`, `raw_cubism/`, `raw_oil/`, `raw_watercolor/` (used for different experiments)

*Most users don't need to modify this folder—it's pre-populated with examples.*

### `outputs/`

Results, metrics, and trained models. This folder fills up as you run experiments.

**Key things in here**:
- `progressive_lora/` - Trained adapters (the models learn your style)
- `reports/` - PDF reports with graphs and numbers
- `evaluation_scores.csv`, etc. - Data files with detailed metrics
- Various PNG and HTML files - Visualizations and galleries

*You don't need to edit these files—they're created automatically when you run experiments.*

### `__pycache__/` and other cache folders

These folders are created automatically when you run Python code. You can ignore them—they contain temporary files that help Python run faster.

## Getting Started - A Roadmap for New Users

Follow these steps if you're new to this project:

### 1. **Set It Up** (One-time setup)
   - See the **Installation** section below
   - It takes about 5-10 minutes

### 2. **Play With It** (Explore interactively)
   - Run the dashboard: `streamlit run app.py`
   - Click through each tab to explore:
     - **Tab 1**: Try training and generating images in your style
     - **Tab 2**: See how well the model learned your style
     - **Tab 3**: Compare different training strategies
     - **Tab 4**: Generate captions for images (helpful for training)
     - **Tab 5**: Blend styles together smoothly

### 3. **Learn the Details** (Read reports)
   - Check the `reports/` folder for PDF reports on each task
   - Each PDF has graphs, numbers, and explanations

### 4. **Dive Deeper** (For advanced users)
   - Look at `scripts/` for code that runs each experiment
   - Check `src/` for reusable helper code
   - Examine `outputs/` to see actual results and trained models

## Troubleshooting

## Troubleshooting

### Dashboard opens but I see warnings

This is usually fine. The dashboard still works—it just means some example results haven't been generated yet. You can generate them by running specific scripts in the "Other Ways to Use" section.

### First run feels slow

This is normal! The first time you use it, the system downloads AI models (about 2-4 GB). This is a one-time download and happens automatically. Be patient the first time.

### Getting error messages about Python

Make sure you're using Python 3.10, 3.11, or 3.12. Older and newer versions may have compatibility issues.

### Image generation or training is slow

This is expected, especially on older computers. Apple Silicon Macs are fastest. Generating images or training adapters can take seconds to minutes per image, depending on your hardware.

### The app remembers my uploads and settings

This is intentional—the app keeps track of your work during the session so you don't lose data when switching between tabs.

## Quick Setup (Minimal Steps)

For the absolute quickest way to get running:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Done! The dashboard will open in your browser.
