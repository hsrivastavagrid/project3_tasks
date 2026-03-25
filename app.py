import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import psutil
from pathlib import Path
from PIL import Image
import gc
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

# Import our custom MLOps Brain
from src.models.peft_router import DynamicLoRARouter

# PAGE CONFIG
st.set_page_config(page_title="LoRA MLOps Studio", layout="wide")
st.title("🚀 Advanced LoRA Studio (Apple Silicon)")

# Initialize the Router in Session State so it only loads into Mac Memory ONCE
if 'router' not in st.session_state:
    with st.spinner("Initializing MLOps Engine..."):
        st.session_state.router = DynamicLoRARouter()

# UI TABS
tab1, tab2, tab3, tab4,tab5 = st.tabs([
    "Task 1: Multi-Resolution LoRA",
    "Task 2: Style Consistency Eval",
    "Task 3: LoRA Ablation",
    "Task 4: Caption Augmentation",
    "Task 5: Style Interpolation"
])

with tab1:
    st.header("Task 1: Multi-Resolution LoRA Training and Inference")
    
    st.subheader("🧠 Dynamic Memory & Rank Auto-Selector")
    available_mem_gb = psutil.virtual_memory().available / (1024 ** 3)

    if available_mem_gb > 12.0:
        auto_rank = 16
        st.success(f"System Check: {available_mem_gb:.1f}GB Free RAM. Auto-selected optimal Rank: 16")
    elif available_mem_gb > 6.0:
        auto_rank = 8
        st.warning(f"System Check: {available_mem_gb:.1f}GB Free RAM. Auto-selected balanced Rank: 8")
    else:
        auto_rank = 4
        st.error(f"System Check: {available_mem_gb:.1f}GB Free RAM. Auto-selected lightweight Rank: 4")

    st.session_state.current_rank = auto_rank
    selected_adapter = f"rank_{st.session_state.current_rank}"
    st.caption(f"Using adapter: {selected_adapter}")
    
    if st.button("Load Adapter into Memory"):
        lora_path = f"outputs/progressive_lora/lora_{selected_adapter}"
        if Path(lora_path).exists():
            st.session_state.router.load_adapter(lora_path, adapter_name=selected_adapter)
            st.success(f"Successfully loaded {selected_adapter}!")
        else:
            st.error(f"Weights not found at {lora_path}. Did you run the training script?")

    st.markdown("---")
    
    prompt = st.text_area("Prompt", "A close up of a girl's face, looking at the camera, a black and white manga drawing, highly detailed style")
    
    col_steps, col_seed = st.columns(2)
    with col_steps:
        steps = st.slider("Inference Steps", 20, 50, 30)
    with col_seed:
        seed = st.number_input("Random Seed", value=42)
    
    if st.button("Generate Image", type="primary"):
        if selected_adapter not in st.session_state.router.loaded_adapters:
            st.warning("Please click 'Load Adapter' above first!")
        else:
            with st.spinner("Generating..."):
                # Notice how clean this is? The front-end just calls the Router!
                image, latency = st.session_state.router.generate_and_benchmark(
                    prompt=prompt, 
                    resolution=512, 
                    adapter_name=selected_adapter, 
                    steps=steps, 
                    seed=int(seed)
                )
                
                spacer_left, img_col, spacer_right = st.columns([1, 2, 1])
                with img_col:
                    st.image(image, caption=f"Adapter: {selected_adapter} | Latency: {latency:.2f}s", use_column_width=True)

    st.markdown("---")
    st.subheader("Task 1: A/B Playground (SD 1.5 + LoRA vs Raw SDXL)")
    st.write("A/B comparison is part of Task 1 pipeline; use this section for direct LoRA vs SDXL quality and latency.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.info("Model A: SD 1.5 + Your Best LoRA")
        model_a = st.selectbox("Select Adapter A:", ["rank_4", "rank_8", "rank_16"], index=1, key="mod_a")
    with col_b:
        st.info("Model B: Raw SDXL (Baseline)")
        st.write("*(Uses stabilityai/stable-diffusion-xl-base-1.0 without LoRA)*")

    comp_prompt = st.text_area("Shared Prompt", "A towering giant robot mecha standing in a desert", key="cp")
    comp_seed = st.number_input("Shared Seed", value=42, key="cs")

    if st.button("Run A/B Comparison"):
        if model_a not in st.session_state.router.loaded_adapters:
            st.error(f"Please load {model_a} in Tab 1 first!")
        else:
            with st.spinner(f"Generating A ({model_a})..."):
                img_a, lat_a = st.session_state.router.generate_and_benchmark(comp_prompt, 512, model_a, seed=int(comp_seed))

            with st.spinner("Generating B (Raw SDXL)..."):
                from diffusers import StableDiffusionXLPipeline, AutoencoderKL
                import time

                torch.mps.empty_cache()

                vae = AutoencoderKL.from_pretrained(
                    "madebyollin/sdxl-vae-fp16-fix",
                    torch_dtype=torch.float16
                )

                sdxl_pipe = StableDiffusionXLPipeline.from_pretrained(
                    "stabilityai/stable-diffusion-xl-base-1.0",
                    vae=vae,
                    torch_dtype=torch.float16
                ).to("mps")

                sdxl_pipe.enable_attention_slicing()

                torch.mps.synchronize()
                start_time = time.time()

                generator = torch.Generator("mps").manual_seed(int(comp_seed))
                img_b = sdxl_pipe(comp_prompt, num_inference_steps=30, generator=generator).images[0]

                torch.mps.synchronize()
                lat_b = time.time() - start_time

                del sdxl_pipe
                del vae
                gc.collect()
                torch.mps.empty_cache()

            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.image(img_a, caption=f"SD 1.5 + {model_a} | Latency: {lat_a:.2f}s", use_column_width=True)
            with res_col2:
                st.image(img_b, caption=f"Raw SDXL | Latency: {lat_b:.2f}s", use_column_width=True)

with tab2:
    st.header("Task 2: Style Consistency Scoring and Failure Gallery")
    st.write("Run the evaluation pipeline, inspect style consistency score distribution and failure cases.")

    eval_csv = Path("outputs/evaluation_scores.csv")
    if eval_csv.exists():
        eval_df = pd.read_csv(eval_csv)
        st.subheader("Figure 1: Evaluation Scores Summary")
        st.write("This table shows per-image prompt adherence + style consistency computed by the evaluation pipeline.")
        st.dataframe(eval_df.head(12), use_container_width=True)

        st.metric("Avg Style Consistency", f"{eval_df['Style_Consistency'].mean():.4f}")
        st.metric("Avg Prompt Adherence", f"{eval_df['Prompt_Adherence'].mean():.4f}")

        st.subheader("Evaluation Image Samples")
        eval_image_paths = sorted(Path("outputs").glob("eval_p*_s*.png"))
        if len(eval_image_paths) > 0:
            n_show = min(len(eval_image_paths), 8)
            cols = st.columns(4)
            for i, img_path in enumerate(eval_image_paths[:n_show]):
                with cols[i % 4]:
                    st.image(str(img_path), caption=f"{img_path.name}", use_column_width=True)
        else:
            st.warning("No generated eval images found in outputs/eval_p*_s*.png")

        st.markdown("---")
        st.subheader("Figure 2: Prompt vs. Style Tradeoff (from Task 2 data)")
        st.caption("Same plot data as the diagnostic dashboard, but accessible in Task 2 context.")
        plot1, plot2 = st.columns(2)
        with plot1:
            fig, ax = plt.subplots()
            sns.histplot(eval_df["Style_Consistency"], kde=True, color="indigo", ax=ax)
            ax.set_title("Style Consistency Distribution")
            st.pyplot(fig)
        with plot2:
            fig, ax = plt.subplots()
            sns.scatterplot(data=eval_df, x="Prompt_Adherence", y="Style_Consistency", hue="Prompt_ID", palette="tab10", ax=ax)
            ax.set_title("Prompt Adherence vs Style Consistency")
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            st.pyplot(fig)

    else:
        st.warning("Evaluation scores CSV not found yet; run python scripts/run_evaluation.py first.")

    st.markdown("---")
    st.subheader("Figure 3: Leakage and Failure-Case Evidence")
    leakage_dir = Path("outputs/task2_leakage")
    before_images = sorted(leakage_dir.glob("before_*.png"))
    after_images = sorted(leakage_dir.glob("after_*.png"))

    if len(before_images) >= 1 and len(after_images) >= 1:
        n_pairs = min(4, len(before_images), len(after_images))
        for i in range(n_pairs):
            st.markdown(f"**Leakage sample {i+1}**")
            col_before, col_after = st.columns(2)
            col_before.image(str(before_images[i]), caption=f"Before style adapter ({before_images[i].name})", use_column_width=True)
            col_after.image(str(after_images[i]), caption=f"After style adapter ({after_images[i].name})", use_column_width=True)
    else:
        st.info("Leakage images not found in outputs/task2_leakage/before_*.png or after_*.png")

    # Task2: Inline failure gallery (renders Task 2 HTML in Tab2) 
    st.markdown("---")
    st.subheader("📸 Task 2 Failure Gallery")
    failures_html = Path("outputs/task2_failure_gallery.html")
    failures_csv = Path("outputs/task2_failures_catalog.csv")

    if not failures_html.exists() or not failures_csv.exists():
        st.warning("No Task 2 failure gallery found yet. Run `python scripts/run_task2_failure_detection.py`.")
    else:
        failures_df = pd.read_csv(failures_csv)
        st.markdown("**Failure gallery found. Rendering inline below.**")

        # Show how many failures vs overall evaluation set.
        eval_csv = Path("outputs/evaluation_scores.csv")
        if eval_csv.exists():
            full_df = pd.read_csv(eval_csv)
            st.info(f"Showing {len(failures_df)} failures out of {len(full_df)} total evaluated images")

        # Display the top failed prompts with full text
        if "Prompt_Text" in failures_df.columns:
            display_df = failures_df[["Prompt_ID", "Prompt_Text", "Seed", "Style_Consistency", "Prompt_Adherence", "Severity"]].copy()
            display_df.columns = ["Prompt ID", "Prompt Text", "Seed", "Style Consistency", "Prompt Adherence", "Severity"]
            st.dataframe(display_df.head(10), use_container_width=True)

        try:
            gallery_html = failures_html.read_text(encoding="utf-8")
            st.components.v1.html(gallery_html, height=900, scrolling=True)
        except Exception as e:
            st.error(f"Unable to render gallery inline: {e}")

with tab3:
    st.header("Task 3: LoRA Injection Point Ablation Study")
    st.write("Compare attention-only, ffn-only, attention+ffn, and all-layers adapters; show ablation metrics, interference, and SVD analysis.")

    ablation_file = Path("outputs/task3_ablation_dashboard.csv")
    if ablation_file.exists():
        ablation_df = pd.read_csv(ablation_file)
        st.subheader("Ablation Metrics Summary")
        st.dataframe(ablation_df, use_container_width=True)

        st.markdown("**Train ing / evaluation metrics:**")
        st.metric("Avg Adapter Size MB", f"{ablation_df['Adapter_Size_MB'].mean():.2f}")
        st.metric("Avg Inference Latency (s)", f"{ablation_df['Inference_Latency_Sec'].mean():.2f}")

        st.markdown("### Per-Strategy Comparison")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=ablation_df, x="Injection_Strategy", y="Adapter_Size_MB", palette="deep", ax=ax)
        ax.set_title("Ablation Study: Adapter Size (MB)")
        st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=ablation_df, x="Injection_Strategy", y="Inference_Latency_Sec", palette="muted", ax=ax)
        ax.set_title("Ablation Study: Inference Latency (seconds)")
        st.pyplot(fig)
    else:
        st.warning("No Task 3 ablation dashboard found. Run `python scripts/run_task3_full_audit.py` first.")

    # Load interference metrics
    interference_path = Path("outputs/task3_interference_metrics.json")
    if interference_path.exists():
        import json
        vals = json.loads(interference_path.read_text())
        st.subheader("Cross-Layer Interference Evidence")
        st.metric("Attention vs All Cosine Similarity", f"{vals.get('attention_all_similarity', 0):.3f}")
        st.metric("Interference Penalty (%)", f"{vals.get('interference_penalty', 0):.2f}")
    else:
        st.info("No interference metrics found. Run `python scripts/run_task3_full_audit.py` to generate.")

    # SVD analysis images
    svd_glob = sorted(Path("outputs").glob("svd_heatmap_*.png"))
    if svd_glob:
        st.subheader("SVD Layer Importance Heatmaps")
        for img_path in svd_glob:
            st.image(str(img_path), caption=f"{img_path.name}", use_column_width=True)
    else:
        st.info("No SVD heatmaps found in outputs/svd_heatmap_*.png. Run `python scripts/svd_analyzer.py` to generate.")

with tab4:
    st.header("Task 4: Caption Generation and Data Augmentation")
    st.write("Upload user images, generate BLIP captions, and produce caption-augmented datasets for LoRA training.")

    @st.cache_resource(show_spinner=False)
    def load_blip():
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to("mps")
        return processor, blip_model

    upload_dir = Path("outputs/task4_dataset")
    upload_dir.mkdir(parents=True, exist_ok=True)

    uploaded_file = st.file_uploader("Upload an image (jpg/jpeg/png)", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        width, height = img.size
        min_dim = min(width, height)
        left, top = (width - min_dim) / 2, (height - min_dim) / 2
        right, bottom = (width + min_dim) / 2, (height + min_dim) / 2
        cropped_img = img.crop((left, top, right, bottom)).resize((512, 512), Image.LANCZOS)

        col1, col2 = st.columns(2)
        with col1:
            st.image(cropped_img, caption="Cropped 512x512", use_column_width=True)

        base_caption_input = st.text_input("Optional manual caption", "")
        if st.button("Generate Caption & Save"):
            processor, blip_model = load_blip()
            inputs = processor(cropped_img, return_tensors="pt").to("mps")
            out = blip_model.generate(**inputs, max_new_tokens=20)
            blip_caption = processor.decode(out[0], skip_special_tokens=True)
            final_caption = f"{blip_caption} {base_caption_input}".strip()
            filename = f"task4_{len(list(upload_dir.glob('*.png')))+1}.png"
            cropped_img.save(upload_dir / filename)

            metadata_path = upload_dir / "captions.csv"
            if not metadata_path.exists():
                metadata_path.write_text("filename,caption\n", encoding="utf-8")
            with open(metadata_path, "a", encoding="utf-8") as f:
                f.write(f"{filename},{final_caption}\n")

            st.success("Saved cropped image + caption metadata")
            st.markdown(f"**BLIP Caption:** {blip_caption}")
            st.markdown(f"**Final Caption:** {final_caption}")

    st.markdown("---")
    st.subheader("Saved Dataset Preview")
    if upload_dir.exists():
        captions_file = upload_dir / "captions.csv"
        if captions_file.exists():
            df = pd.read_csv(captions_file)
            st.dataframe(df.tail(8), use_container_width=True)
        else:
            st.info("No dataset captions saved yet.")
    else:
        st.info("No Task 4 dataset directory found yet.")

    st.markdown("---")
    st.subheader("Task 4: Ablation Results & Caption Strategy Comparison")
    st.write("Compare BLIP-only vs Simple Manual vs Augmented caption strategies across 20 test prompts.")

    metrics_file = Path("outputs/task4_final_eval/task4_full_metrics.csv")
    master_report = Path("outputs/task4_final_eval/task4_master_report.txt")

    if metrics_file.exists():
        metrics_df = pd.read_csv(metrics_file)
        st.subheader("Metrics Summary (20 Test Prompts)")
        
        summary_stats = metrics_df.groupby("Track")[["Prompt_Following", "Style_Consistency", "Detail_Accuracy"]].mean()
        st.dataframe(summary_stats, use_container_width=True)

        # Calculate improvement percentages
        if "blip_only" in summary_stats.index and "augmented" in summary_stats.index:
            blip_style = summary_stats.loc["blip_only", "Style_Consistency"]
            aug_style = summary_stats.loc["augmented", "Style_Consistency"]
            improvement = ((aug_style - blip_style) / blip_style * 100) if blip_style > 0 else 0
            st.success(f"🎯 **Augmented vs BLIP Improvement: {improvement:.1f}%**")

        st.markdown("### Per-Metric Comparison Charts")
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 4))
            summary_stats["Prompt_Following"].plot(kind="bar", ax=ax, color="skyblue")
            ax.set_title("Prompt Following Score by Caption Strategy")
            ax.set_ylabel("CLIP Similarity")
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(8, 4))
            summary_stats["Style_Consistency"].plot(kind="bar", ax=ax, color="salmon")
            ax.set_title("Style Consistency Score by Caption Strategy")
            ax.set_ylabel("CLIP Similarity")
            st.pyplot(fig)

        col3, col4 = st.columns(2)
        with col3:
            fig, ax = plt.subplots(figsize=(8, 4))
            summary_stats["Detail_Accuracy"].plot(kind="bar", ax=ax, color="lightgreen")
            ax.set_title("Detail Accuracy Score by Caption Strategy")
            ax.set_ylabel("CLIP Similarity")
            st.pyplot(fig)

        with col4:
            fig, ax = plt.subplots(figsize=(8, 4))
            x = range(len(summary_stats))
            width = 0.25
            ax.bar([i - width for i in x], summary_stats["Prompt_Following"], width, label="Prompt Following")
            ax.bar(x, summary_stats["Style_Consistency"], width, label="Style Consistency")
            ax.bar([i + width for i in x], summary_stats["Detail_Accuracy"], width, label="Detail Accuracy")
            ax.set_xlabel("Caption Strategy")
            ax.set_ylabel("Score")
            ax.set_title("All Metrics: Cross-Strategy Comparison")
            ax.set_xticks(x)
            ax.set_xticklabels(summary_stats.index, rotation=45)
            ax.legend()
            st.pyplot(fig)

        st.markdown("### Individual Sample Results (Top 10)")
        st.dataframe(metrics_df.head(10), use_container_width=True)

    elif Path("outputs/task4_final_eval").exists():
        st.info("Metrics directory exists but CSV not found. Run `python scripts/run_task4_final_metrics.py` to generate.")
    else:
        st.warning("No Task 4 metrics found. Run ablation study scripts: `python scripts/run_task4_experiment.py` and `python scripts/run_task4_final_metrics.py`")

    if master_report.exists():
        st.subheader("Master Report")
        report_text = master_report.read_text()
        st.text(report_text)

with tab5:
    st.header("Task 5: Real-time Style Interpolation and Blending")
    st.write("Interpolate between style adapters in latent space and generate transition sequences.")
    st.info("Enter only the base prompt text. Style trigger phrases are applied automatically from the selected styles.")
    
    from PIL import ImageChops, ImageStat
    import pandas as pd
    
    style_dictionary = {
        "lora_manga": "a black and white manga drawing, highly detailed style",
        "lora_cubism": "a cubist painting, abstract geometric style",
        "lora_anime": "a colorful anime style illustration, vibrant studio ghibli style",
        "lora_oilpainting": "a classical oil painting, traditional canvas art style, masterpiece",
        "lora_watercolor": "a beautiful watercolor painting, vibrant wash style, translucent colors"
    }
    
    available_styles = list(style_dictionary.keys())
    
    col_a, col_b = st.columns(2)
    with col_a:
        style_a = st.selectbox("Style A:", available_styles, index=2) # Default Anime
    with col_b:
        style_b = st.selectbox("Style B:", available_styles, index=3) # Default Oil Painting
        
    base_prompt = st.text_input("Subject Prompt", "A close up of a girl's face looking at the camera")
    interp_seed = st.number_input("Fixed Seed (Critical for consistent blending)", value=42)
    combined_prompt = f"{base_prompt}, {style_dictionary[style_a]}, {style_dictionary[style_b]}"
    
    st.markdown("---")
    st.subheader("🔧 Manual Alpha Blend (α)")
    alpha = st.slider("Blend factor α", 0.0, 1.0, 0.5, step=0.01)
    st.latex(r"\alpha \cdot A + (1 - \alpha) \cdot B")
    st.write(f"Current interpolation: α = {alpha:.2f} -> {alpha:.2f}·{style_a} + {(1-alpha):.2f}·{style_b}")

    if st.button("Generate Single Blended Image"):
        if style_a == style_b:
            st.error("Select two different styles for meaningful blending!")
        else:
            st.session_state.router.load_adapter(f"outputs/progressive_lora/{style_a}", style_a)
            st.session_state.router.load_adapter(f"outputs/progressive_lora/{style_b}", style_b)
            blend_name = f"single_alpha_{int(alpha*100)}"
            st.session_state.router.blend_adapters(style_a, style_b, float(alpha), blend_name)
            img, lat = st.session_state.router.generate_and_benchmark(combined_prompt, 512, blend_name, seed=int(interp_seed))
            st.image(img, caption=f"Single α-blend (α={alpha:.2f}) | Latency {lat:.2f}s", use_column_width=True)

    st.markdown("---")
    st.subheader("🎬 1. Generate 10-Frame Interpolation & Perceptual Metric")
    st.write("Generates the sequence and calculates the Adjacent Frame Pixel Shift (Smoothness Metric).")
    
    if st.button("Generate Sequence & Calculate Metrics"):
        if style_a == style_b:
            st.error("Select two different styles!")
        else:
            alphas = [x / 9.0 for x in range(10)] 
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            sequence_images = [] # We need to store images to calculate math on them later!
            
            st.session_state.router.load_adapter(f"outputs/progressive_lora/{style_a}", style_a)
            st.session_state.router.load_adapter(f"outputs/progressive_lora/{style_b}", style_b)
            
            cols = st.columns(5) 
            
            for i, current_alpha in enumerate(alphas):
                status_text.text(f"Generating Frame {i+1}/10 (α = {current_alpha:.2f})...")
                blend_name = f"seq_blend_{int(current_alpha * 100)}"
                st.session_state.router.blend_adapters(style_a, style_b, current_alpha, blend_name)
                
                img, _ = st.session_state.router.generate_and_benchmark(
                    combined_prompt, 512, blend_name, seed=int(interp_seed)
                )
                sequence_images.append(img)
                
                with cols[i % 5]:
                    st.image(img, caption=f"α = {current_alpha:.2f}")
                    
                progress_bar.progress((i + 1) / 10)
                
            status_text.success("Sequence Complete!")
            
            # --- THE PERCEPTUAL METRIC MATH ---
            st.markdown("#### 📊 Interpolation Smoothness Metric")
            st.write("This graph measures the pixel-wise structural difference between consecutive frames.")
            diffs = []
            for k in range(len(sequence_images)-1):
                # Calculate absolute pixel shift between Frame N and Frame N+1
                diff = ImageChops.difference(sequence_images[k], sequence_images[k+1])
                stat = ImageStat.Stat(diff)
                mean_diff = sum(stat.mean) / len(stat.mean)
                diffs.append(mean_diff)
                
            # Plot the metric
            chart_data = pd.DataFrame(diffs, columns=["Frame-to-Frame Shift Magnitude"])
            st.line_chart(chart_data)
            st.caption("Lower, relatively flat lines indicate a smooth latent space transition. Sharp spikes indicate structural artifacts.")

    st.markdown("---")
    st.subheader("🪐 2. 2D Style Space Orbits (Pairwise Matrix)")
    st.write("Explore all pairwise interpolations (50/50 blend) between 4 selected styles.")
    
    orbit_styles = st.multiselect("Select exactly 4 Styles for the Orbit Matrix:", available_styles, default=available_styles[:4])
    
    if st.button("Generate 2D Style Space Matrix"):
        if len(orbit_styles) != 4:
            st.error("Please select exactly 4 styles from the dropdown above!")
        else:
            orbit_progress = st.progress(0)
            st.write("Generating 16 images... this will take a moment.")
            
            for i, row_style in enumerate(orbit_styles):
                cols = st.columns(4)
                for j, col_style in enumerate(orbit_styles):
                    orbit_prompt = f"{base_prompt}, {style_dictionary[row_style]}, {style_dictionary[col_style]}"
                    
                    if i == j:
                        # Diagonal: 100% of the single style
                        st.session_state.router.load_adapter(f"outputs/progressive_lora/{row_style}", row_style)
                        st.session_state.router.set_active_adapter(row_style)
                        img, _ = st.session_state.router.generate_and_benchmark(orbit_prompt, 512, row_style, seed=int(interp_seed))
                        caption = f"100% {row_style.replace('lora_', '')}"
                    else:
                        # Off-Diagonal: 50/50 Blend
                        st.session_state.router.load_adapter(f"outputs/progressive_lora/{row_style}", row_style)
                        st.session_state.router.load_adapter(f"outputs/progressive_lora/{col_style}", col_style)
                        blend_name = f"orbit_{row_style}_{col_style}"
                        st.session_state.router.blend_adapters(row_style, col_style, 0.5, blend_name)
                        img, _ = st.session_state.router.generate_and_benchmark(orbit_prompt, 512, blend_name, seed=int(interp_seed))
                        caption = f"{row_style.replace('lora_', '')} + {col_style.replace('lora_', '')}"
                    
                    with cols[j]:
                        st.image(img, caption=caption)
                        
                    orbit_progress.progress(((i * 4) + j + 1) / 16)
            st.success("2D Style Space Generated!")
