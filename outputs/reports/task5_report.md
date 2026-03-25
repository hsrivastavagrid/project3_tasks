# Task 5 Report
## Real-time Style Interpolation and Blending in Latent Space

## 1. Task Description
This task focused on blending multiple trained LoRA style adapters in real time to explore new hybrid visual styles. Instead of training a separate adapter for every desired aesthetic combination, the goal was to interpolate between existing adapters directly in weight space and expose that process through an interactive interface.

The task centered on:
- training or loading multiple style-specific LoRA adapters
- interpolating between two adapters with a weighted blending factor
- generating smooth transition sequences across style space
- building a Streamlit interface for interactive exploration
- evaluating whether interpolation behaves smoothly or introduces artifacts

## 2. Objective
The goal of Task 5 was to test whether style adapters can be blended continuously to create meaningful intermediate aesthetics. The task aimed to determine whether:
- interpolation between styles is smooth
- hybrid adapters remain visually coherent
- users can explore style space interactively without retraining

This enables a more creative deployment model where a small library of trained adapters can generate a much larger range of stylistic outputs.

## 3. Procedure
The Task 5 workflow was performed in the following stages:

1. Multiple style-specific LoRA adapters were prepared and stored.
2. Two adapters were loaded into memory at the same time.
3. A weighted interpolation was computed using a blending factor `alpha`.
4. Images were generated at multiple blend values from `0.0` to `1.0`.
5. A frame sequence was produced to visualize the transition between styles.
6. A pairwise style-space matrix was generated to inspect combinations across several styles.
7. A simple smoothness metric was computed from frame-to-frame image differences.

## 4. Technical Implementation Details
The interpolation logic was implemented through a PEFT-based routing layer that loads multiple LoRA adapters into a single Stable Diffusion pipeline and combines them using weighted adapter blending.

The system includes:
- adapter loading without rebuilding the base model
- real-time switching between active adapters
- weighted adapter blending
- sequence generation across a predefined interpolation schedule
- pairwise 2D orbit-style exploration for multiple styles

The main interactive implementation is provided in the Streamlit application, where the user can:
- choose two styles
- keep the seed fixed
- generate a 10-frame interpolation sequence
- inspect a pairwise style matrix across four selected styles

## 5. Evidence

### 5.1 Style Adapter Evidence
[Insert Figure 1 here: screenshot or folder view of the available style adapters
Source: `outputs/progressive_lora/lora_manga/`, `outputs/progressive_lora/lora_cubism/`, `outputs/progressive_lora/lora_anime/`, `outputs/progressive_lora/lora_oilpainting/`, `outputs/progressive_lora/lora_watercolor/`]

### 5.2 Interpolation Interface Evidence
[Insert Figure 2 here: Streamlit Style Interpolator tab screenshot
Source: Task 5 section of the Streamlit UI in `app.py`]

[Insert Figure 3 here: 10-frame interpolation sequence screenshot
Source: generate from the Style Interpolator tab in `app.py` using the sequence generation workflow]

[Insert Figure 4 here: 2D style orbit matrix screenshot
Source: generate from the pairwise style-space matrix workflow in the Style Interpolator tab of `app.py`]

## 6. Results

### 6.1 Functional Results
Task 5 successfully provides:
- multiple style adapters available for blending
- weighted interpolation between two adapters
- sequence generation across interpolation steps
- pairwise style-space exploration across multiple styles
- a simple smoothness metric for consecutive interpolation frames

The current implementation exposes a fixed experimental protocol:
- `5` distinct style adapters are available for exploration
- interpolation sequences are generated over `10` frames
- the blend factor `alpha` is swept from `0.0` to `1.0`
- the orbit view generates a `4 x 4` pairwise matrix, for a total of `16` images
- smoothness is estimated from frame-to-frame pixel-shift magnitude

### 6.2 Tables
[Insert Table 1 here: list of available style adapters and their intended style domains
Source: style dictionary and adapter folders referenced in `app.py`]

[Insert Table 2 here: interpolation smoothness or qualitative artifact summary
Source: line chart / observations produced from the frame-difference metric in the Style Interpolator tab of `app.py`]

The available style set currently consists of:

| Adapter | Style Domain |
|---|---|
| `lora_manga` | black-and-white manga drawing |
| `lora_cubism` | abstract geometric cubist painting |
| `lora_anime` | colorful anime / Studio Ghibli-like illustration |
| `lora_oilpainting` | classical oil painting |
| `lora_watercolor` | watercolor wash painting |

### 6.3 Key Findings
The current implementation demonstrates that:

- multiple LoRA adapters can be blended without retraining a new model from scratch
- fixed-seed interpolation makes it possible to inspect style changes more cleanly
- style-space exploration is practical through both sequences and pairwise blend matrices
- the workflow supports creative exploration of hybrid styles using a shared frozen base model

## 7. Discussion
Task 5 extends the project from pure adaptation into interactive creative tooling. Rather than treating each trained LoRA as an isolated endpoint, the task reframes adapters as points inside a broader style space.

This is useful because it:
- reduces the need for new training runs when exploring hybrid aesthetics
- makes style experimentation interactive
- allows deployment of multiple styles over a single shared model backbone

At the same time, this task currently has stronger implementation evidence than saved quantitative result evidence. The repo contains the interpolation engine, the UI, the frame-generation procedure, and the smoothness metric definition, but it does not yet archive a finalized numeric interpolation summary table in the same way Tasks 1-4 archive their main metrics. For that reason, the present report should be read as an implementation-first report with a clearly defined evaluation path rather than a fully closed empirical study.

The interpolation metric is currently simple, but it still provides a first-pass signal for whether transitions are smooth or unstable. A strong final version of this report should therefore include one exported sequence run, the corresponding line chart, and a short qualitative description of what happened near the mid-blend region (for example, whether color palette, texture, or line quality transitioned smoothly or showed structural artifacts).

## 8. Conclusion
Task 5 successfully established a real-time style interpolation framework for LoRA adapters. The system now supports:

- multi-style adapter loading
- weighted LoRA blending
- interpolation sequence generation
- pairwise style orbit exploration
- interactive control through Streamlit

Overall, this task provides a strong creative and deployment-oriented extension of the LoRA workflow by turning trained adapters into a navigable style space.

## 9. Appendix
Suggested inserts for the final shared version:
- **Table 1:** Available style adapters and style domains
  Source: adapter folders in `outputs/progressive_lora/` and the style dictionary in `app.py`
- **Table 2:** Interpolation smoothness or artifact summary
  Source: output of the frame-difference metric generated in the Style Interpolator section of `app.py`
- **Figure 1:** Style adapter inventory
  Source: `outputs/progressive_lora/lora_manga/`, `lora_cubism/`, `lora_anime/`, `lora_oilpainting/`, `lora_watercolor/`
- **Figure 2:** Streamlit interpolation UI
  Source: Style Interpolator tab in `app.py`
- **Figure 3:** 10-frame interpolation sequence
  Source: sequence generation result from the Style Interpolator tab in `app.py`
- **Figure 4:** 2D style orbit matrix
  Source: pairwise interpolation matrix generated in the Style Interpolator tab in `app.py`
