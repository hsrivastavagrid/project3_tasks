# Detailed Code Report

This document provides a thorough, line-by-line explanation of the repository's Python scripts and the reasoning behind every parameter choice. It is intended for readers who wish to understand the inner workings of the system or modify it for their own research. Every decision is tied back to the problem statement: teaching Stable Diffusion a personal artistic style using LoRA.

---

## 1. General Design Principles

- **Parameter Efficiency:** We adopt LoRA (Low-Rank Adaptation) to avoid fine‑tuning the entire 1–3 billion‑parameter UNet. Only small matrices are learned, making training feasible on consumer hardware (MPS, single GPU).
- **Modular Scripts:** Separate scripts for data prep, training, sweeping, evaluation, inference, and UI keep concerns isolated and the project accessible to beginners.
- **Reproducibility:** Paths and hyperparameters are either hard‑coded at the top of each script or exposed via CLI arguments. Output directories are organized by run name.
- **Device Agnostic:** All code checks for and uses `mps` on macOS; switching to `cuda` requires only changing a variable.

---

## 2. Data Preparation (`01_prepare_data.py`)

```python
def prepare_dataset(save_dir="data", num_images=100):
    print("Downloading dataset...")
    dataset = load_dataset("Chan-Y/Manga-Drawings", split=f"train[:{num_images}]")
    ...
```

- **Source choice:** `Chan-Y/Manga-Drawings` is a small, publicly available HF dataset with high‑quality line art. It matches the "personal style" objective because most users collect a similar handful of images.
- **num_images:** Default 100 reflects the recommended 20–100 images for LoRA. It is parameterized so users can experiment with fewer or more samples.
- **Center crop & resize:** Ensures square inputs required by SD pipelines. 512×512 is the common resolution for SD v1.5; SDXL later uses 1024×1024 in a similar fashion.
- **Caption generation:** A simple static prompt is written for each image (`"a black and white manga drawing, highly detailed style"`). This is intentionally minimal; real projects should use more descriptive or manually curated prompts.

Outputs: a `data/` directory with `.jpg` images and matching `.txt` prompts.

---

## 3. Core Training Script (`02_train_lora.py`)

### Important variables

```python
MODEL_ID = "runwayml/stable-diffusion-v1-5"
DATA_DIR = "data"
OUTPUT_DIR = "output_lora"
DEVICE = "mps"
BATCH_SIZE = 1
STEPS = 1000
LEARNING_RATE = 1e-4
RANK = 8
```

- **MODEL_ID:** SD v1.5 is chosen for its balance of quality and footprint. It is the most commonly used base model and has wide community support.
- **RANK:** The LoRA rank controls the dimensionality of the learnable matrices. Values 4–16 cover the tradeoff between adaptation capacity and memory. 8 is a default moderate choice.
- **LEARNING_RATE:** 1e‑4 is low enough to avoid destabilizing the pre-trained weights but high enough to see progress in 1000 steps. When sweeping, values up to 1e‑3 are explored.
- **STEPS:** 1000 steps is typically sufficient to converge on small datasets. Longer runs (5000) are available in the sweep script.
- **DEVICE:** Hard-coded to `mps` for Mac acceleration. Swapping to `cuda` is a one-line change.
- **BATCH_SIZE:** 1 keeps memory usage minimal; every sample is processed independently. Multiples can be used on GPUs with more VRAM.

### Dataset class

```python
class StyleDataset(Dataset):
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        ...
        inputs = self.tokenizer(prompt, padding="max_length", max_length=self.tokenizer.model_max_length, truncation=True, return_tensors="pt")
```

- Tokenization uses the model's max length to avoid truncation problems.
- Pixel values normalized from [0,255] to [-1,1] following the pipeline's expectations.

### Training loop

1. **Model loading:**
   - `StableDiffusionPipeline` is instantiated to retrieve the VAE and UNet modules. The text encoder is loaded separately to allow freezing.
2. **Freezing & checkpointing:**
   - `vae.requires_grad_(False)` and `text_encoder.requires_grad_(False)` reduce gradient computations.
   - `unet.enable_gradient_checkpointing()` trades computation for memory, crucial for 1024×1024 images on limited hardware.
3. **LoRA injection:**
   - `LoraConfig(r=RANK, lora_alpha=RANK, target_modules=["to_q","to_k","to_v","to_out.0"])` targets the attention projections. `lora_alpha` set equal to `RANK` is a common heuristic to scale updates appropriately.
   - `get_peft_model(unet, lora_config)` returns a wrapped UNet where only the LoRA parameters require gradients.
4. **Optimizer:**
   - `torch.optim.AdamW(unet.parameters(), lr=LEARNING_RATE)` optimizes the sparse LoRA parameters.
5. **Noise schedule & loss:**
   - Follows standard DDPM training: sample latents, add noise, predict noise with UNet, and compute MSE loss.
   - `timesteps` are sampled uniformly to avoid bias.
6. **Logging:**
   - Loss printed every 100 steps for progress monitoring.
7. **Saving:**
   - After training, `unet.save_pretrained(OUTPUT_DIR)` writes the LoRA weights.
8. **Auto-eval image:**
   - To quickly visualize results, the script loads a fresh pipeline and attaches the trained LoRA adapter via `PeftModel.from_pretrained`. A fixed prompt is used to save an image in `sweep_eval/`.

---

## 4. Hyperparameter Sweep (`04_train_sweep.py`)

This script generalizes the core training code and adds argument parsing.

- **CLI arguments** (`--rank`, `--lr`, `--steps`) allow external control, enabling automated experimentation.
- The run name (`RUN_NAME`) encodes parameters so output directories are self-documenting.
- Everything else duplicates `02_train_lora.py`, ensuring consistency. The extra evaluation image saves time during analysis.

The sweep is orchestrated either manually or via `05_run_matrix.py` which loops through pre-defined parameter lists.

---

## 5. SDXL Training (`03_train_lora_sdxl.py`)

Identical to `02_train_lora.py` except:

- Image dimensions increased to 1024×1024.
- Model ID changed to an SDXL checkpoint (assumed to be `runwayml/stable-diffusion-xl` or similar).
- More aggressive use of gradient checkpointing and `torch_dtype=torch.float16` across modules.
- Memory demands doubled; RANK and STEPS may need reduction on smaller GPUs.

The logic and parameter choice rationale mirror the SD1.5 version.

---

## 6. FFN Variant Training (`07_train_lora_ffn.py` & `08_train_lora_ffn_sdxl.py`)

Motivation: Investigate whether style adaptation is better served by injecting LoRA into feed‑forward network (FFN) layers instead of attention projections.

Changes compared to attention runs:

```python
lora_config = LoraConfig(
    r=RANK,
    lora_alpha=RANK,
    target_modules=["ff.net.0.proj", "ff.net.2"]
)
```

- Those module names correspond to the two projection layers inside each UNet transformer block's FFN.
- The rest of the training procedure remains unchanged.

FFN variants can capture different features; experiments in the sweep directory pair attention and FFN results for comparison.

---

## 7. Evaluation Scripts

### CLIP evaluation (`06_eval_clip.py` and `09_generate_sdxl_eval.py`)

Core logic:

- Load CLIP processor and model (`openai/clip-vit-base-patch32`).
- Iterate over images in `EVAL_DIR` (`sweep_eval/`, `sweep_eval_ffn/`, etc.).
- Encode both prompt and images simultaneously to ensure consistent preprocessing:
  ```python
  inputs = processor(text=[PROMPT], images=image, return_tensors="pt", padding=True).to(DEVICE)
  outputs = model(**inputs)
  score = torch.matmul(outputs.text_embeds, outputs.image_embeds.t()).item()
  ```
- Store (filename, score) pairs and sort descending.
- Write results to `clip_scores.json` for later inspection.

Parameter rationale:
- `PROMPT` is fixed to the same one used during auto‑eval image generation, ensuring fair comparison.
- `DEVICE` set to MPS by default; CPU fallback is simple.

### Inference helper (`05_run_matrix.py`)

This convenience script loops over hard‑coded lists of ranks, LRs, and steps, invoking `04_train_sweep.py` with each combination.

- Useful for quickly launching a grid of experiments on personal hardware.
- Records start/end times for each run to help with resource planning.

---

## 8. Streamlit App (`app.py`)

The UI provides two primary functions:

1. **Data acquisition:**
   - Users upload images, which are automatically cropped to 512×512 and stored in `data/` along with `.txt` prompts generated using a simple template or by calling a captioning API (not shown).
2. **Inference:**
   - A dropdown allows selection of an existing LoRA adapter folder.
   - A text box takes a prompt; sliders control guidance scale and seed.
   - The app loads the base pipeline and merges the chosen adapter via `PeftModel` before generating an image.

The code is structured with Streamlit's declarative layout (`st.sidebar`, `st.file_uploader`, etc.) and only runs expensive operations when the "Run" button is pressed to avoid overuse of resources.

---

## 9. Parameter Selection Rationale

Every tunable hyperparameter was chosen based on existing literature, empirical tests, and hardware considerations:

| Parameter        | Candidate Range        | Selected Default | Reasoning |
|------------------|------------------------|------------------|-----------|
| `RANK`           | 1–64                   | 8                | Balances capacity vs memory; literature suggests 4–16 suffices for style transfer. |
| `LEARNING_RATE`  | 1e‑5–1e‑3              | 1e‑4             | Standard for fine-tuning pre-trained diffusers; too high causes divergence. |
| `STEPS`          | 500–5000+              | 1000             | Quick convergence on small datasets; longer runs improve scores but risk overfitting. |
| `BATCH_SIZE`     | 1–8                    | 1                | Hardware constrained; batch normalization not used so batch size has minor effect. |
| `MODEL_ID`       | SD1.5 vs SDXL variants | SD1.5            | Chosen for accessibility; SDXL used in separate experiments for comparison. |
| `DEVICE`         | mps/cuda/cpu           | mps              | Leverages Apple Silicon; fallback to GPU/CPU is trivial. |
| `PROMPT` in eval | Free-form text         | Fixed template   | Ensures consistent scoring across models.

Additional architectural choices:
- **Target modules for LoRA:** attention projections (most common) vs FFN (exploratory). 
- **Gradient checkpointing:** Essential for high-resolution images, trading compute for memory.
- **FP16 vs FP32:** FP16 reduces memory consumption; UNet kept in FP32 on MPS for numerical stability.

---

## 10. Output Directories Explained

- `data/`: Training images & captions generated by `01_prepare_data.py` or the Streamlit UI.
- `output_lora/` and `output_lora_sdxl/`: Single-run LoRA adapters for SD1.5 and SDXL.
- `sweep_weights/` & `sweep_weights_ffn/`: Directories created during sweeping; each subfolder encodes experiment parameters.
- `sweep_eval/` & `sweep_eval_ffn/`: Images generated at the end of each run for quick visual inspection.
- `clip_scores.json`: CLIP similarity scores produced by evaluation scripts.

---

## 11. Running the Full Pipeline (For Reproducibility)

1. `python 01_prepare_data.py` to populate `data/`.
2. Option A: `python 02_train_lora.py` for a quick single run.
3. Option B: `python 05_run_matrix.py` to launch a suite of experiments.
4. `python 06_eval_clip.py` to compute CLIP scores.
5. View results in `sweep_eval/` and `clip_scores.json`. Compare with previous best runs noted in the README.

Each step can be repeated with different parameters; the directory structure ensures that historic results are retained.

---