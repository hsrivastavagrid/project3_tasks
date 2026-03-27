import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import psutil
import csv
import gc
import inspect
import json
import time
from pathlib import Path
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

# Import our custom MLOps Brain
from src.models.peft_router import DynamicLoRARouter

MANGA_TRIGGER_PHRASE = "a black and white manga drawing, highly detailed style"
TAB_LABELS = [
    "Task 1",
    "Task 2",
    "Task 3",
    "Task 4",
    "Task 5",
]

# PAGE CONFIG
st.set_page_config(page_title="LoRA MLOps Studio", layout="wide")
st.title("Advanced LoRA Studio")

for key, default in {
    "active_tab": TAB_LABELS[0],
    "ab_comparison_result": None,
    "task5_single_result": None,
    "task5_sequence_result": None,
}.items():
    st.session_state.setdefault(key, default)


def set_active_tab(tab_label: str) -> None:
    st.session_state.active_tab = tab_label


def sync_active_tab_fallback() -> None:
    target_tab = st.session_state.get("active_tab")
    if not target_tab:
        return

    st.components.v1.html(
        f"""
        <script>
        const targetTab = {json.dumps(target_tab)};
        const trySelectTab = () => {{
            const tabButtons = Array.from(window.parent.document.querySelectorAll('button[role="tab"]'));
            const targetButton = tabButtons.find((button) => button.innerText.trim() === targetTab);
            if (targetButton && targetButton.getAttribute("aria-selected") !== "true") {{
                targetButton.click();
            }}
        }};

        setTimeout(trySelectTab, 0);
        setTimeout(trySelectTab, 150);
        setTimeout(trySelectTab, 400);
        </script>
        """,
        height=0,
        width=0,
    )


def render_chart_tldr(text: str) -> None:
    st.markdown(
        (
            "<div style='text-align: justify; font-size: 0.95rem; "
            "color: rgba(250, 250, 250, 0.82); margin: 0.35rem 0 1rem 0;'>"
            f"{text}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def clear_inference_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def unload_router_from_memory() -> None:
    router = st.session_state.pop("router", None)
    if router is not None:
        del router
    clear_inference_memory()


def get_execution_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def unload_sdxl_from_memory() -> None:
    sdxl_pipe = st.session_state.pop("sdxl_pipe", None)
    st.session_state.pop("sdxl_pipe_mode", None)
    st.session_state.pop("sdxl_pipe_device", None)
    if sdxl_pipe is not None:
        if hasattr(sdxl_pipe, "remove_all_hooks"):
            try:
                sdxl_pipe.remove_all_hooks()
            except Exception:
                pass
        del sdxl_pipe
    clear_inference_memory()


def get_sdxl_pipe(safe_sdxl_mode: bool):
    from diffusers import StableDiffusionXLPipeline
    import torch
    import gc
    import streamlit as st

    # 1. Check Cache
    if st.session_state.get("sdxl_pipe") is not None:
        return st.session_state["sdxl_pipe"], False, "mps" if torch.backends.mps.is_available() else "cpu"

    # 2. Use standard FP16 to save RAM
    pipe_dtype = torch.float32  # Force float32 to avoid corruption
    variant = None

    # 3. Load Base SDXL natively (No custom VAE needed!)
    sdxl_pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=pipe_dtype,
        variant=variant,
        use_safetensors=True
    )

    # 4. Memory Optimization
    sdxl_pipe.enable_attention_slicing()
    sdxl_pipe.disable_vae_tiling()
    
    # 5. --- THE ULTIMATE MAC BLACK-SCREEN FIXES ---
    sdxl_pipe.watermark = None # Kill the corrupted watermarker
    # Disable upcast_vae to avoid conversion issues
    # if torch.backends.mps.is_available() and safe_sdxl_mode:
    #     sdxl_pipe.upcast_vae() 

    # 6. Device Routing
    execution_device = "mps" if torch.backends.mps.is_available() else "cpu"

    if safe_sdxl_mode:
        sdxl_pipe.enable_model_cpu_offload(device=execution_device)
    else:
        sdxl_pipe = sdxl_pipe.to(execution_device)

    # 7. Cache & Return
    st.session_state["sdxl_pipe"] = sdxl_pipe
    
    return sdxl_pipe, True, execution_device

def get_router() -> DynamicLoRARouter:
    router = st.session_state.get("router")
    if router is None:
        unload_sdxl_from_memory()
        with st.spinner("Initializing MLOps Engine..."):
            router = DynamicLoRARouter()
        st.session_state.router = router
    return router

# UI TABS
tabs_signature = inspect.signature(st.tabs)
if "default" in tabs_signature.parameters:
    tab1, tab2, tab3, tab4,tab5 = st.tabs(TAB_LABELS, default=st.session_state.active_tab)
else:
    tab1, tab2, tab3, tab4,tab5 = st.tabs(TAB_LABELS)
    sync_active_tab_fallback()

with tab1:
    st.header("Task 1: Multi-Resolution LoRA Training and Inference")
    
    st.subheader("Dynamic Memory & Rank Auto-Selector")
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
            get_router().load_adapter(lora_path, adapter_name=selected_adapter)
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
        with st.spinner("Generating..."):
            router = get_router()
            if selected_adapter not in router.loaded_adapters:
                lora_path = Path(f"outputs/progressive_lora/lora_{selected_adapter}")
                if not lora_path.exists():
                    st.error(f"Weights not found at {lora_path}. Did you run the training script?")
                    st.stop()
                router.load_adapter(str(lora_path), adapter_name=selected_adapter)

            image, latency = router.generate_and_benchmark(
                prompt=prompt, 
                resolution=512, 
                adapter_name=selected_adapter, 
                steps=steps, 
                seed=int(seed)
            )
            
            spacer_left, img_col, spacer_right = st.columns([1, 2, 1])
            with img_col:
                st.image(image, caption=f"Adapter: {selected_adapter} | Latency: {latency:.2f}s", use_column_width=True)

    st.subheader("Task 1: A/B Playground (SD 1.5 + LoRA vs Raw SDXL)")
    st.write("A/B comparison is part of Task 1 pipeline; use this section for direct LoRA vs SDXL quality and latency.")

    def extract_rank(adapter_name: str) -> int | None:
        try:
            return int(adapter_name.split("_")[-1])
        except (ValueError, IndexError):
            return None

    col_a, col_b = st.columns(2)
    with col_a:
        st.info("Model A: SD 1.5 + Your Best LoRA")
        model_a = st.selectbox("Select Adapter A:", ["rank_4", "rank_8", "rank_16"], index=1, key="mod_a")
    with col_b:
        st.info("Model B: Raw SDXL (Baseline)")
        st.write("*(Uses stabilityai/stable-diffusion-xl-base-1.0 without LoRA)*")

    comp_prompt = st.text_area("Shared Prompt", "A towering giant robot mecha standing in a desert", key="cp")
    default_ab_resolution = 512 if available_mem_gb > 18.0 else 384 if available_mem_gb > 8.0 else 256
    settings_col1, settings_col2, settings_col3 = st.columns(3)
    with settings_col1:
        comp_resolution = st.select_slider(
            "Shared Resolution",
            options=[256, 384, 512],
            value=default_ab_resolution,
            key="ab_resolution",
        )
    with settings_col2:
        ab_steps = st.slider("Shared Inference Steps", 12, 40, 25, key="ab_steps")
    with settings_col3:
        comp_seed = st.number_input("Shared Seed", value=42, key="cs")
    st.caption(
        "Both models now render at the same resolution and step count. "
        "The first SDXL run still loads weights once, but later runs reuse the cached baseline."
    )
    safe_sdxl_mode = st.checkbox(
        "Use safer SDXL loading mode (recommended)",
        value=True,
        help="Unloads the LoRA model first and uses a lower-memory SDXL loading path to reduce freezes.",
    )
    if st.session_state.get("sdxl_pipe") is not None and st.button("Unload Cached Raw SDXL"):
        unload_sdxl_from_memory()
        st.success("Removed the cached Raw SDXL pipeline from memory.")

    selected_rank = extract_rank(model_a)
    recommended_rank = st.session_state.current_rank
    requires_override = (
        selected_rank is not None
        and recommended_rank is not None
        and selected_rank > recommended_rank
    )

    allow_heavier_model = True
    if requires_override:
        st.warning(
            f"{model_a} is heavier than the recommended rank_{recommended_rank} for the current free RAM. "
            "You can still run it if you want."
        )
        allow_heavier_model = st.checkbox(
            f"I want to use {model_a} anyway",
            key=f"allow_heavier_{model_a}"
        )

    if st.button("Run A/B Comparison"):
        if requires_override and not allow_heavier_model:
            st.error("Confirm the warning above to run a heavier adapter in the playground.")
        else:
            status = st.status("Running A/B comparison...", expanded=True)
            try:
                router = get_router()
                if model_a not in router.loaded_adapters:
                    lora_path = Path(f"outputs/progressive_lora/lora_{model_a}")
                    if not lora_path.exists():
                        st.error(f"Weights not found at {lora_path}. Did you run the training script?")
                        st.stop()
                    status.write(f"Loading {model_a} into the playground...")
                    router.load_adapter(str(lora_path), adapter_name=model_a)

                status.write(f"Generating Model A with {model_a}...")
                img_a, lat_a = router.generate_and_benchmark(
                    comp_prompt,
                    comp_resolution,
                    model_a,
                    steps=ab_steps,
                    seed=int(comp_seed)
                )
                img_a = img_a.copy()

                status.write("Unloading SD 1.5 + LoRA from memory before loading SDXL...")
                unload_router_from_memory()

                status.write("Preparing the Raw SDXL baseline...")
                sdxl_pipe, loaded_now, execution_device = get_sdxl_pipe(safe_sdxl_mode)
                if loaded_now:
                    if safe_sdxl_mode and execution_device == "mps":
                        status.write("Raw SDXL loaded with sequential offload to keep MPS memory pressure lower.")
                    elif safe_sdxl_mode and execution_device == "cpu":
                        status.write("Safe mode fell back to CPU to avoid overloading MPS memory.")
                    else:
                        status.write(f"Raw SDXL loaded on {execution_device.upper()}.")
                else:
                    status.write("Reusing cached Raw SDXL baseline.")

                status.write("Generating Model B with Raw SDXL...")
                if execution_device == "mps":
                    torch.mps.synchronize()
                start_time = time.time()

                generator = torch.Generator(device=execution_device).manual_seed(int(comp_seed))
                
                with torch.no_grad():
                    img_b = sdxl_pipe(
                        comp_prompt,
                        num_inference_steps=ab_steps,
                        guidance_scale=7.5,
                        generator=generator
                    ).images[0]
                img_b = img_b.copy()

                if execution_device == "mps":
                    torch.mps.synchronize()
                lat_b = time.time() - start_time

                status.write("Finalizing comparison results...")
                st.session_state.ab_comparison_result = {
                    "model_a": model_a,
                    "img_a": img_a,
                    "lat_a": lat_a,
                    "img_b": img_b,
                    "lat_b": lat_b,
                }
                status.update(label="A/B comparison complete.", state="complete")
            except Exception as e:
                st.session_state.ab_comparison_result = None
                status.update(label=f"A/B comparison failed: {e}", state="error")
                st.exception(e)

    if st.session_state.ab_comparison_result is not None:
        result = st.session_state.ab_comparison_result
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.image(
                result["img_a"],
                caption=f"SD 1.5 + {result['model_a']} | Latency: {result['lat_a']:.2f}s",
                use_column_width=True
            )
        with res_col2:
            st.image(
                result["img_b"],
                caption=f"Raw SDXL | Latency: {result['lat_b']:.2f}s",
                use_column_width=True
            )

    st.markdown("---")
    st.subheader("Task 1 Metrics Snapshot")
    st.write("These charts summarize the main speed and quality results from Task 1 in a more visual way.")

    latency_chart = Path("task1_inference_latency.png")
    clip_chart = Path("task1_clip_score.png")
    tradeoff_chart = Path("task1_latency_quality_tradeoff.png")

    metrics_col1, metrics_col2 = st.columns(2)
    with metrics_col1:
        if latency_chart.exists():
            st.image(str(latency_chart), width=520)
            render_chart_tldr(
                "Table: This chart shows how long image generation takes at different settings. "
                "The simplest takeaway is that larger image sizes slow things down much more than changing the LoRA rank."
            )
    with metrics_col2:
        if clip_chart.exists():
            st.image(str(clip_chart), width=520)
            render_chart_tldr(
                "Table: This chart compares output quality scores across the tested settings. "
                "It helps show which setup gave the best-looking results instead of only the fastest runtime."
            )

    if tradeoff_chart.exists():
        left_space, tradeoff_col, right_space = st.columns([1, 3, 1])
        with tradeoff_col:
            st.image(str(tradeoff_chart), width=760)
            render_chart_tldr(
                "Table: This chart balances speed and quality in one view. "
                "Points that are higher and more to the left are usually the better overall choices because they keep quality high while reducing waiting time."
            )

with tab2:
    st.header("Task 2: Style Consistency Scoring and Failure Gallery")

    eval_csv = Path("outputs/evaluation_scores.csv")
    eval_df = pd.read_csv(eval_csv) if eval_csv.exists() else None

    if eval_df is not None:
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
        plot1, plot2 = st.columns(2)
        with plot1:
            fig, ax = plt.subplots()
            sns.histplot(eval_df["Style_Consistency"], kde=True, color="indigo", ax=ax)
            ax.set_title("Style Consistency Distribution")
            st.pyplot(fig)
            render_chart_tldr(
                "Table: This chart shows how consistently the model preserved the target art style across all test images. "
                "If most bars cluster toward the higher end, the style transfer is behaving reliably for most prompts."
            )
        with plot2:
            fig, ax = plt.subplots()
            sns.scatterplot(data=eval_df, x="Prompt_Adherence", y="Style_Consistency", hue="Prompt_ID", palette="tab10", ax=ax)
            ax.set_title("Prompt Adherence vs Style Consistency")
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            st.pyplot(fig)
            render_chart_tldr(
                "Table: Each dot compares how well one image followed the text prompt versus how well it kept the target style. "
                "Dots closer to the upper-right are the strongest results because they balance both goals well."
            )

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
    st.subheader("Task 2 Failure Gallery")
    failures_html = Path("outputs/task2_failure_gallery.html")
    failures_csv = Path("outputs/task2_failures_catalog.csv")

    if not failures_html.exists() or not failures_csv.exists():
        st.warning("No Task 2 failure gallery found yet. Run `python scripts/run_task2_failure_detection.py`.")
    else:
        failures_df = pd.read_csv(failures_csv)

        # Show how many failures vs overall evaluation set.
        if eval_df is not None:
            st.info(f"Showing {len(failures_df)} failures out of {len(eval_df)} total evaluated images")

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
        render_chart_tldr(
            "Table: This chart compares how much storage each LoRA design needs. "
            "Smaller adapters are lighter and easier to deploy, while larger ones usually mean more layers were modified."
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=ablation_df, x="Injection_Strategy", y="Inference_Latency_Sec", palette="muted", ax=ax)
        ax.set_title("Ablation Study: Inference Latency (seconds)")
        st.pyplot(fig)
        render_chart_tldr(
            "Table: This chart shows how long each adapter design takes to generate an image. "
            "Lower bars are better because they mean faster results for the user."
        )
    else:
        st.warning("No Task 3 ablation dashboard found. Run `python scripts/run_task3_full_audit.py` first.")

    # Load interference metrics
    interference_path = Path("outputs/task3_interference_metrics.json")
    if interference_path.exists():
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
            render_chart_tldr(
                "Table: This heatmap highlights which layers changed the most during training. "
                "Brighter or stronger regions suggest the model relied more heavily on those parts to learn the style."
            )
    else:
        st.info("No SVD heatmaps found in outputs/svd_heatmap_*.png. Run `python scripts/svd_analyzer.py` to generate.")

with tab4:
    st.header("Task 4: Caption Generation and Data Augmentation")

    @st.cache_resource(show_spinner=False)
    def load_blip():
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to("mps")
        return processor, blip_model

    upload_dir = Path("outputs/task4_dataset")
    upload_dir.mkdir(parents=True, exist_ok=True)

    uploaded_file = st.file_uploader(
        "Upload an image (jpg/jpeg/png)",
        type=["jpg", "png", "jpeg"],
        key="task4_uploaded_file",
        on_change=set_active_tab,
        args=(TAB_LABELS[3],),
    )
    if uploaded_file is not None:
        upload_signature = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("task4_upload_signature") != upload_signature:
            st.session_state.task4_upload_signature = upload_signature
            st.session_state.task4_blip_caption = ""
            st.session_state.task4_caption_editor = ""
            st.session_state.task4_manual_caption = ""
            st.session_state.task4_save_notice = ""

        img = Image.open(uploaded_file).convert("RGB")
        width, height = img.size
        min_dim = min(width, height)
        left, top = (width - min_dim) / 2, (height - min_dim) / 2
        right, bottom = (width + min_dim) / 2, (height + min_dim) / 2
        cropped_img = img.crop((left, top, right, bottom)).resize((512, 512), Image.LANCZOS)

        preview_col, editor_col = st.columns([1, 1])
        with preview_col:
            st.image(cropped_img, caption="Cropped 512x512", use_column_width=True)

        with editor_col:
            st.markdown("### Caption Controls")

            if st.button(
                "Generate BLIP Caption",
                key="task4_generate_blip",
                on_click=set_active_tab,
                args=(TAB_LABELS[3],),
            ):
                processor, blip_model = load_blip()
                inputs = processor(cropped_img, return_tensors="pt").to("mps")
                out = blip_model.generate(**inputs, max_new_tokens=20)
                blip_caption = processor.decode(out[0], skip_special_tokens=True)
                st.session_state.task4_blip_caption = blip_caption
                st.session_state.task4_caption_editor = blip_caption

            st.text_area(
                "Editable BLIP caption",
                key="task4_caption_editor",
                height=120,
                placeholder="Generate a BLIP caption, then edit it here before saving."
            )
            st.text_area(
                "Optional manual caption",
                key="task4_manual_caption",
                height=100,
                placeholder="Add extra details, style notes, or corrections."
            )

            if st.session_state.task4_blip_caption:
                st.caption(f"Original BLIP caption: {st.session_state.task4_blip_caption}")

            if st.button(
                "Save Image & Caption",
                key="task4_save_caption",
                on_click=set_active_tab,
                args=(TAB_LABELS[3],),
            ):
                user_caption_parts = [
                    st.session_state.task4_caption_editor.strip(),
                    st.session_state.task4_manual_caption.strip(),
                ]
                user_caption = ", ".join(part for part in user_caption_parts if part)

                if MANGA_TRIGGER_PHRASE.lower() in user_caption.lower():
                    final_caption = user_caption
                elif user_caption:
                    final_caption = f"{user_caption}, {MANGA_TRIGGER_PHRASE}"
                else:
                    final_caption = ""

                if not final_caption:
                    st.error("Generate/edit a BLIP caption or enter a manual caption before saving.")
                else:
                    filename = f"task4_{len(list(upload_dir.glob('*.png')))+1}.png"
                    cropped_img.save(upload_dir / filename)

                    metadata_path = upload_dir / "captions.csv"
                    file_exists = metadata_path.exists()
                    with open(metadata_path, "a", encoding="utf-8", newline="") as f:
                        writer = csv.writer(f)
                        if not file_exists:
                            writer.writerow(["filename", "caption"])
                        writer.writerow([filename, final_caption])

                    st.session_state.task4_save_notice = f"Dataset entry uploaded successfully: {filename}"
                    st.success("Saved cropped image + caption metadata")
                    if st.session_state.task4_blip_caption:
                        st.markdown(f"**Original BLIP Caption:** {st.session_state.task4_blip_caption}")
                    st.markdown(f"**Saved Caption:** {final_caption}")

    save_notice = st.session_state.get("task4_save_notice")
    if save_notice:
        st.markdown("---")
        st.success(save_notice)

    st.markdown("---")
    st.subheader("Task 4: Ablation Results & Caption Strategy Comparison")
    st.write("Compared BLIP-only vs Simple Manual vs Augmented caption strategies across 20 test prompts.")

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
            st.success(f"**Augmented vs BLIP Improvement: {improvement:.1f}%**")

        st.markdown("### Per-Metric Comparison Charts")
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 4))
            summary_stats["Prompt_Following"].plot(kind="bar", ax=ax, color="skyblue")
            ax.set_title("Prompt Following Score by Caption Strategy")
            ax.set_ylabel("CLIP Similarity")
            st.pyplot(fig)
            render_chart_tldr(
                "Table: This compares which captioning method helped the model follow the written prompt most closely. "
                "Higher bars mean the generated images matched the requested content better."
            )

        with col2:
            fig, ax = plt.subplots(figsize=(8, 4))
            summary_stats["Style_Consistency"].plot(kind="bar", ax=ax, color="salmon")
            ax.set_title("Style Consistency Score by Caption Strategy")
            ax.set_ylabel("CLIP Similarity")
            st.pyplot(fig)
            render_chart_tldr(
                "Table: This shows which captioning method preserved the intended visual style most consistently. "
                "Higher scores mean the outputs looked more stylistically aligned across prompts."
            )

        col3, col4 = st.columns(2)
        with col3:
            fig, ax = plt.subplots(figsize=(8, 4))
            summary_stats["Detail_Accuracy"].plot(kind="bar", ax=ax, color="lightgreen")
            ax.set_title("Detail Accuracy Score by Caption Strategy")
            ax.set_ylabel("CLIP Similarity")
            st.pyplot(fig)
            render_chart_tldr(
                "Table: This chart measures how well small requested details survived into the final image. "
                "Higher bars mean the model captured finer prompt details more accurately."
            )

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
            render_chart_tldr(
                "Table: This combines all three quality measures in one place so you can see each caption strategy's trade-offs. "
                "It helps answer whether a method is balanced overall or only strong in one area."
            )

        st.markdown("### Individual Sample Results (Top 10)")
        st.dataframe(metrics_df.head(10), use_container_width=True)

    elif metrics_file.parent.exists():
        st.info("Metrics directory exists but CSV not found. Run `python scripts/run_task4_final_metrics.py` to generate.")
    else:
        st.warning("No Task 4 metrics found. Run ablation study scripts: `python scripts/run_task4_experiment.py` and `python scripts/run_task4_final_metrics.py`")

    if master_report.exists():
        st.subheader("Master Report")
        report_text = master_report.read_text()
        st.text(report_text)

with tab5:
    st.header("Task 5: Real-time Style Interpolation and Blending")
    st.info("Enter only the base prompt text. Style trigger phrases are applied automatically from the selected styles.")
    
    from PIL import ImageChops, ImageStat
    
    style_dictionary = {
        "lora_manga": "a black and white manga drawing, highly detailed style",
        "lora_cubism": "a cubist painting, abstract geometric style",
        "lora_anime": "a colorful anime style illustration, vibrant studio ghibli style",
        "lora_oilpainting": "a classical oil painting, traditional canvas art style, masterpiece",
        "lora_watercolor": "a beautiful watercolor painting, vibrant wash style, translucent colors"
    }
    
    available_styles = list(style_dictionary.keys())
    
    with st.form("task5_controls"):
        col_a, col_b = st.columns(2)
        with col_a:
            style_a = st.selectbox(
                "Style A:",
                available_styles,
                index=2,
                key="task5_style_a",
            ) # Default Anime
        with col_b:
            style_b = st.selectbox(
                "Style B:",
                available_styles,
                index=3,
                key="task5_style_b",
            ) # Default Oil Painting
            
        base_prompt = st.text_input(
            "Subject Prompt",
            "A close up of a girl's face looking at the camera",
            key="task5_base_prompt",
        )
        interp_seed = st.number_input(
            "Fixed Seed (Critical for consistent blending)",
            value=42,
            key="task5_interp_seed",
        )
        combined_prompt = f"{base_prompt}, {style_dictionary[style_a]}, {style_dictionary[style_b]}"
        
        st.markdown("---")
        st.subheader("Manual Alpha Blend (α)")
        alpha = st.slider(
            "Blend factor α",
            0.0,
            1.0,
            0.5,
            step=0.01,
            key="task5_alpha",
        )
        st.latex(r"\alpha \cdot A + (1 - \alpha) \cdot B")
        st.write(f"Current interpolation: α = {alpha:.2f} -> {alpha*100:.0f}%·{style_a} + {(1-alpha)*100:.0f}%·{style_b}")

        single_submit = st.form_submit_button(
            "Generate Single Blended Image",
            on_click=set_active_tab,
            args=(TAB_LABELS[4],),
        )

    if single_submit:
        if style_a == style_b:
            st.error("Select two different styles for meaningful blending!")
        else:
            router = get_router()
            router.load_adapter(f"outputs/progressive_lora/{style_a}", style_a)
            router.load_adapter(f"outputs/progressive_lora/{style_b}", style_b)
            blend_name = f"single_alpha_{int(alpha*100)}"
            router.blend_adapters(style_a, style_b, float(alpha), blend_name)
            img, lat = router.generate_and_benchmark(combined_prompt, 512, blend_name, seed=int(interp_seed))
            st.session_state.task5_single_result = {
                "image": img,
                "alpha": alpha,
                "latency": lat,
            }

    if st.session_state.task5_single_result is not None:
        result = st.session_state.task5_single_result
        left_spacer, image_col, right_spacer = st.columns([1.2, 1.6, 1.2])
        with image_col:
            st.image(
                result["image"],
                caption=f"Single α-blend (α={result['alpha']:.2f}) | Latency {result['latency']:.2f}s",
                width=420
            )

    st.markdown("---")
    st.subheader("1. Generate 10-Frame Interpolation & Perceptual Metric")
    st.write("Generates the sequence and calculates the Adjacent Frame Pixel Shift (Smoothness Metric).")
    sequence_submit = st.button(
        "Generate Sequence & Calculate Metrics",
        on_click=set_active_tab,
        args=(TAB_LABELS[4],),
    )

    if sequence_submit:
        style_a_val = st.session_state.get("task5_style_a", available_styles[2])
        style_b_val = st.session_state.get("task5_style_b", available_styles[3])
        base_prompt_val = st.session_state.get("task5_base_prompt", "A close up of a girl's face looking at the camera")
        interp_seed_val = st.session_state.get("task5_interp_seed", 42)
        combined_prompt_val = f"{base_prompt_val}, {style_dictionary[style_a_val]}, {style_dictionary[style_b_val]}"
        
        if style_a_val == style_b_val:
            st.error("Select two different styles!")
        else:
            router = get_router()
            alphas = [x / 9.0 for x in range(10)] 
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            sequence_images = []
            
            router.load_adapter(f"outputs/progressive_lora/{style_a_val}", style_a_val)
            router.load_adapter(f"outputs/progressive_lora/{style_b_val}", style_b_val)
            
            cols = st.columns(5) 
            
            for i, current_alpha in enumerate(alphas):
                status_text.text(f"Generating Frame {i+1}/10 (α = {current_alpha:.2f})...")
                blend_name = f"seq_blend_{int(current_alpha * 100)}"
                router.blend_adapters(style_a_val, style_b_val, current_alpha, blend_name)
                
                img, _ = router.generate_and_benchmark(
                    combined_prompt_val, 512, blend_name, seed=int(interp_seed_val)
                )
                sequence_images.append(img)
                
                with cols[i % 5]:
                    st.image(img, caption=f"α = {current_alpha:.2f}")
                    
                progress_bar.progress((i + 1) / 10)
                
            status_text.success("Sequence Complete!")
            
            diffs = []
            for k in range(len(sequence_images)-1):
                diff = ImageChops.difference(sequence_images[k], sequence_images[k+1])
                stat = ImageStat.Stat(diff)
                mean_diff = sum(stat.mean) / len(stat.mean)
                diffs.append(mean_diff)

            st.session_state.task5_sequence_result = {
                "diffs": diffs,
            }

    if st.session_state.task5_sequence_result is not None:
        st.markdown("#### Interpolation Smoothness Metric")
        st.write("This graph measures the pixel-wise structural difference between consecutive frames.")
        chart_data = pd.DataFrame(
            st.session_state.task5_sequence_result["diffs"],
            columns=["Frame-to-Frame Shift Magnitude"]
        )
        st.line_chart(chart_data)
        st.caption("Lower, relatively flat lines indicate a smooth latent space transition. Sharp spikes indicate structural artifacts.")

    st.markdown("---")
    st.subheader("2. 2D Style Space Orbits (Pairwise Matrix)")
    st.write("Explore all pairwise interpolations (50/50 blend) between 4 selected styles.")
    
    orbit_styles = st.multiselect("Select exactly 4 Styles for the Orbit Matrix:", available_styles, default=available_styles[:4])
    
    if st.button("Generate 2D Style Space Matrix"):
        if len(orbit_styles) != 4:
            st.error("Please select exactly 4 styles from the dropdown above!")
        else:
            router = get_router()
            orbit_progress = st.progress(0)
            st.write("Generating 16 images... this will take a moment.")
            
            for i, row_style in enumerate(orbit_styles):
                cols = st.columns(4)
                for j, col_style in enumerate(orbit_styles):
                    orbit_prompt = f"{base_prompt}, {style_dictionary[row_style]}, {style_dictionary[col_style]}"
                    
                    if i == j:
                        # Diagonal: 100% of the single style
                        router.load_adapter(f"outputs/progressive_lora/{row_style}", row_style)
                        router.set_active_adapter(row_style)
                        img, _ = router.generate_and_benchmark(orbit_prompt, 512, row_style, seed=int(interp_seed))
                        caption = f"100% {row_style.replace('lora_', '')}"
                    else:
                        # Off-Diagonal: 50/50 Blend
                        router.load_adapter(f"outputs/progressive_lora/{row_style}", row_style)
                        router.load_adapter(f"outputs/progressive_lora/{col_style}", col_style)
                        blend_name = f"orbit_{row_style}_{col_style}"
                        router.blend_adapters(row_style, col_style, 0.5, blend_name)
                        img, _ = router.generate_and_benchmark(orbit_prompt, 512, blend_name, seed=int(interp_seed))
                        caption = f"{row_style.replace('lora_', '')} + {col_style.replace('lora_', '')}"
                    
                    with cols[j]:
                        st.image(img, caption=caption)
                        
                    orbit_progress.progress(((i * 4) + j + 1) / 16)
            st.success("2D Style Space Generated!")
