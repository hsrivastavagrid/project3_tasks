    # Task 2: Enhanced Failure Case Detection & Dashboard

## Overview

Task 2 now includes automated failure case detection and visualization to help identify and debug problematic generated images.

## New Components

### 1. Failure Detection Script

**File:** `scripts/run_task2_failure_detection.py`

Automatically identifies the worst-performing generated images based on style consistency scores.

#### Usage:

```bash
# Basic usage (detects bottom 10% of cases)
python scripts/run_task2_failure_detection.py

# Custom percentile (e.g., bottom 25%)
python scripts/run_task2_failure_detection.py --percentile 25

# Custom paths
python scripts/run_task2_failure_detection.py \
    --eval_csv outputs/evaluation_scores.csv \
    --image_dir outputs \
    --output_catalog outputs/task2_failures_catalog.csv \
    --output_html outputs/task2_failure_gallery.html
```

#### Output Files:

| File | Purpose |
|------|---------|
| `outputs/task2_failures_catalog.csv` | Structured table of all failure cases, sorted by severity |
| `outputs/task2_failure_gallery.html` | Interactive visual gallery with thumbnails and metrics |

#### Severity Levels:

- **🔴 Critical:** Extremely low consistency (bottom 25% of failures)
- **🟠 High:** Low consistency (middle 50% of failures)
- **🟡 Medium:** Borderline consistency (top 25% of failures)

---

### 2. Enhanced Streamlit Dashboard

**Location:** `app.py` → Tab 3: Automated Diagnostic Dashboard

#### New Section: Failure Case Analysis

Displays:
- **Severity Breakdown:** Count of critical, high, and medium severity cases
- **Top 5 Worst Cases:** Table showing the poorest-performing generated images with metrics
- **Interactive Gallery Link:** Click to view the full interactive HTML failure gallery

#### Example Workflow:

1. Run evaluation pipeline: `python scripts/run_evaluation.py --lora_dir outputs/progressive_lora/lora_rank_8 --ref_dir data --adapter_name rank_8`

2. Generate failure detection: `python scripts/run_task2_failure_detection.py`

3. View in Streamlit:
   ```bash
   streamlit run app.py
   ```
   
4. Navigate to Tab 3 → scroll to "🚨 Failure Case Analysis" section

---

## Complete Task 2 Workflow

### Step 1: Generate Evaluation Data

```bash
python scripts/run_evaluation.py \
    --lora_dir outputs/progressive_lora/lora_rank_8 \
    --ref_dir data \
    --adapter_name rank_8
```

**Output:** `outputs/evaluation_scores.csv` (50 images × 10 prompts × 5 seeds)

### Step 2: Detect Failures

```bash
python scripts/run_task2_failure_detection.py
```

**Outputs:**
- `outputs/task2_failures_catalog.csv` – Sorted failure cases
- `outputs/task2_failure_gallery.html` – Visual gallery

### Step 3: Interpret Failures

Open the Streamlit dashboard:
```bash
streamlit run app.py
```

Navigate to **Tab 3: Automated Diagnostic Dashboard**

- **Top section:** Aggregate metrics (existing)
- **Middle section:** Consistency histogram & trade-off curve (existing)  
- **Bottom section:** 🚨 Failure Case Analysis (NEW)

### Step 4: Run Leakage Detection (Optional)

Test for style "bleeding" on out-of-domain prompts:

```bash
python scripts/run_task2_leakage.py
```

**Output:** `outputs/task2_leakage/`
- `before_0.png` to `before_3.png` – Base model outputs
- `after_0.png` to `after_3.png` – LoRA outputs
- `task2_leakage_report.csv` – Leakage penalty scores

---

## Understanding Failure Cases

### What constitutes a failure?

A "failure" is a generated image with **low style consistency score** (bottom 10% by default).

This typically occurs when:
- The prompt is very different from training data (out-of-distribution)
- The prompt explicitly contradicts the trained style
- The model generates a valid image but in a different artistic style than expected

### Example Failure Case:

| Metric | Value | Status |
|--------|-------|--------|
| Prompt | "A sleek modern sports car" | Realistic |
| Style Consistency | 0.3421 | ❌ Very Low |
| Prompt Adherence | 0.5892 | ✓ Good |
| Severity | Critical | 🔴 Worst performers |

**Interpretation:** The generated image correctly depicts a sports car (good adherence) but doesn't match the learned manga style (poor consistency). This is expected behavior if the training data was primarily manga-style images.

---

## Analyzing Results

### From the Failure Catalog CSV:

```csv
Prompt_ID,Seed,Image_Path,Style_Consistency,Prompt_Adherence,Latency,Severity
3,123,eval_p3_s123.png,0.3201,0.5421,2.34,Critical
5,456,eval_p5_s456.png,0.4123,0.6234,2.10,High
7,789,eval_p7_s789.png,0.4890,0.5678,2.56,Medium
```

### Actions Based on Failures:

**If many failures are Critical:**
- Training data was not diverse enough for the learned style
- Consider adding more varied training examples
- Verify LoRA rank (may be too high, causing overfitting)

**If failures cluster around specific prompts:**
- Those prompts are out-of-distribution for your style
- Expected behavior; not necessarily a problem
- Consider the prompts your LoRA is designed for

**If failures show High prompt adherence but Low style consistency:**
- The LoRA weights may be too weak
- Consider retraining with higher rank or more steps

---

## Gallery Navigation

### Opening the Interactive Gallery:

1. In Streamlit Tab 3, look for: **"📸 [View Interactive Failure Gallery →]"**
2. Click the link (or open `outputs/task2_failure_gallery.html` directly in browser)
3. Browse the visual grid of failure cases

### Gallery Features:

- **Grid Layout:** All failure cases displayed as cards
- **Image Preview:** Thumbnail of generated image
- **Metrics Display:**
  - Style Consistency (primary metric)
  - Prompt Adherence (supporting metric)
  - Inference Latency
- **Severity Badge:** Color-coded indicator (🔴 Critical, 🟠 High, 🟡 Medium)
- **Summary Stats:** Total failures, breakdown by severity, average consistency
- **Hover Effects:** Cards highlight on hover for better interactivity

---

## Integration with Other Tasks

### Task 2 → Task 3 (Ablation Study)

Use failure detection to evaluate different LoRA injection strategies:

```bash
# Train with different injection points
python scripts/run_ablation_study.py --injection_points "attention" "ffn" "both"

# Compare failure rates
python scripts/run_task2_failure_detection.py --eval_csv outputs/ablation_attention/scores.csv --output_catalog outputs/ablation_attention/failures.csv
python scripts/run_task2_failure_detection.py --eval_csv outputs/ablation_ffn/scores.csv --output_catalog outputs/ablation_ffn/failures.csv
```

### Task 2 → Task 4 (Caption Quality Impact)

Test if caption source (BLIP vs manual vs hybrid) affects failure rate:

```bash
# Evaluate adapters trained with different captions
python scripts/run_task4_metrics.py --adapter_source "blip" --output_dir outputs/task4_blip_eval
python scripts/run_task2_failure_detection.py --eval_csv outputs/task4_blip_eval/scores.csv

python scripts/run_task4_metrics.py --adapter_source "manual" --output_dir outputs/task4_manual_eval  
python scripts/run_task2_failure_detection.py --eval_csv outputs/task4_manual_eval/scores.csv
```

Compare failure counts to determine optimal caption strategy.

---

## Troubleshooting

### Gallery shows "No valid images found"

**Solution:** Ensure generated images exist:
```bash
ls -la outputs/eval_p*.png | head
```

If missing, rerun evaluation:
```bash
python scripts/run_evaluation.py --lora_dir outputs/progressive_lora/lora_rank_8 --ref_dir data
```

### All cases marked as "Critical"

**Possible causes:**
- Very small evaluation set (fewer than 10 samples)
- All generated images have similarly low consistency
- LoRA rank/steps insufficient

**Solution:** Retrain with more LoRA steps or higher rank.

### HTML gallery opens but shows no images

**Solution:** Gallery uses relative paths. Open from correct directory:
```bash
# From repo root:
open outputs/task2_failure_gallery.html
```

Or copy images to same directory as HTML and update paths.

---

## Performance Benchmarks

Expected failure rates for well-trained adapters:

| Condition | Expected Failures (bottom 10%) |
|-----------|--------------------------------|
| Well-converged (Rank 8, 1000 steps) | 5-8 cases with consistency < 0.45 |
| Undertrained (Rank 4, 500 steps) | 8-12 cases with consistency < 0.40 |
| Overtrained/Overfitted (Rank 16, 5000 steps) | 2-4 cases, but all from out-of-domain prompts |

---

## File Reference

### New Files:
- `scripts/run_task2_failure_detection.py` – Main detection script
- `TASK2_FAILURE_ANALYSIS.md` – This guide

### Modified Files:
- `app.py` – Enhanced Tab 3 dashboard (backwards compatible)

### Output Files Generated:
- `outputs/task2_failures_catalog.csv`
- `outputs/task2_failure_gallery.html`

---

## Quick Command Reference

```bash
# Full Task 2 workflow
python scripts/run_evaluation.py --lora_dir outputs/progressive_lora/lora_rank_8 --ref_dir data --adapter_name rank_8
python scripts/run_task2_failure_detection.py
python scripts/run_task2_leakage.py
streamlit run app.py

# View results
open outputs/task2_failure_gallery.html  # View gallery
cat outputs/task2_failures_catalog.csv   # View failure cases
```

---

**Last Updated:** March 2026  
**Status:** ✅ Task 2 Enhanced with Failure Detection & Gallery
