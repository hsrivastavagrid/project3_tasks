import streamlit as st
import torch
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
from peft import PeftModel
from PIL import Image
import os
from transformers import BlipProcessor, BlipForConditionalGeneration
import gc

# PAGE CONFIG
st.set_page_config(page_title="Manga LoRA Studio", layout="wide")
st.title(" Advanced LoRA Studio (Apple Silicon)")

# Initialize session state for memory management
if 'loaded_config' not in st.session_state:
    st.session_state.loaded_config = None
if 'pipe' not in st.session_state:
    st.session_state.pipe = None

# Helper to route paths based on exact folder structure
def get_lora_dir(model, injection):
    if model == "SD 1.5 (Fast)":
        return "output_lora" if "Attention" in injection else "sweep_weights_ffn/lora_R8_LR0.0001_S1000"
    else:
        return "output_lora_sdxl" if "Attention" in injection else "sweep_weights_sdxl_ffn/lora_R8_LR0.0001_S1000"

# UI TABS
tab1, tab2, tab3, tab4 = st.tabs([" Generate Art", " Dataset Helper", " Evaluation Report", " A/B Playground"])

with tab1:
    st.header("Model Setup & Generation")
    
    col1, col2 = st.columns(2)
    with col1:
        model_choice = st.radio("1. Select Base Architecture:", ["SD 1.5 (Fast)", "SDXL (High Detail)"])
    with col2:
        injection_choice = st.radio("2. Select LoRA Target:", ["Attention Layers (Style)", "FFN Layers (Concepts)"])
    
    current_selection = f"{model_choice} + {injection_choice}"
    lora_dir = get_lora_dir(model_choice, injection_choice)
    
    if st.button(" Load Model into Mac Memory", type="primary"):
        if not os.path.exists(lora_dir):
            st.error(f" Weights not found at '{lora_dir}'.")
        else:
            with st.spinner(f"Loading {current_selection}..."):
                if st.session_state.pipe is not None:
                    del st.session_state.pipe
                    gc.collect()
                    torch.mps.empty_cache()
                
                base_id = "runwayml/stable-diffusion-v1-5" if model_choice == "SD 1.5 (Fast)" else "stabilityai/stable-diffusion-xl-base-1.0"
                
                if model_choice == "SD 1.5 (Fast)":
                    pipe = StableDiffusionPipeline.from_pretrained(base_id, torch_dtype=torch.float16).to("mps")
                else:
                    pipe = StableDiffusionXLPipeline.from_pretrained(base_id, torch_dtype=torch.float16).to("mps")
                
                try:
                    pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_dir)
                    st.session_state.pipe = pipe
                    st.session_state.loaded_config = current_selection
                    st.success(f" Successfully loaded weights from {lora_dir}!")
                except Exception as e:
                    st.error(f"Error loading weights: {e}")

    st.markdown("---")
    
    if st.session_state.pipe is not None:
        st.info(f" **Currently Active:** {st.session_state.loaded_config}")
        default_prompt = "A close up of a girl's face, looking at the camera, a black and white manga drawing, highly detailed style"
        prompt = st.text_area("Prompt", default_prompt)
        
        col_steps, col_cfg = st.columns(2)
        with col_steps:
            steps = st.slider("Inference Steps", 20, 50, 30)
        with col_cfg:
            guidance = st.slider("Guidance Scale (CFG)", 1.0, 15.0, 7.5)
        
        if st.button(" Generate Image"):
            with st.spinner("Generating..."):
                generator = torch.Generator("mps").manual_seed(torch.randint(0, 1000000, (1,)).item())
                image = st.session_state.pipe(prompt, num_inference_steps=steps, guidance_scale=guidance, generator=generator).images[0]
                
                spacer_left, img_col, spacer_right = st.columns([1, 2, 1])
                with img_col:
                    st.image(image, caption=f"{st.session_state.loaded_config} | CFG: {guidance} | Steps: {steps}", use_container_width=True)
    else:
        st.warning("Please select and load a model above before generating.")


with tab2:
    st.header("Auto-Crop & BLIP Caption Helper")
    st.write("Upload an image to square-crop it to 512x512 and generate an AI caption.")
    
    @st.cache_resource(show_spinner=False)
    def load_blip():
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to("mps")
        return processor, blip_model

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        width, height = img.size
        min_dim = min(width, height)
        left, top = (width - min_dim) / 2, (height - min_dim) / 2
        right, bottom = (width + min_dim) / 2, (height + min_dim) / 2
        
        cropped_img = img.crop((left, top, right, bottom)).resize((512, 512), Image.LANCZOS)
        
        col1_img, col2_cap = st.columns(2)
        with col1_img:
            st.image(cropped_img, caption="Cropped 512x512", use_container_width=True)
            
        with col2_cap:
            st.markdown("### Generate Caption")
            trigger_phrase = "a black and white manga drawing, highly detailed style"
            
            if st.button(" Auto-Caption with BLIP"):
                with st.spinner("BLIP is looking at the image..."):
                    processor, blip_model = load_blip()
                    inputs = processor(cropped_img, return_tensors="pt").to("mps")
                    out = blip_model.generate(**inputs, max_new_tokens=20)
                    base_caption = processor.decode(out[0], skip_special_tokens=True)
                    
                    final_caption = f"{base_caption}, {trigger_phrase}"
                    st.session_state['generated_caption'] = final_caption
            
            current_cap = st.session_state.get('generated_caption', trigger_phrase)
            st.text_area("Final Caption:", value=current_cap, height=100)

with tab3:
    report_path = "evaluation_metrics_report.md"
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report_content = f.read()
        st.markdown(report_content)
        st.download_button(" Download Report (.md)", data=report_content, file_name="evaluation_metrics_report.md", mime="text/markdown")
    else:
        st.info(" Evaluation report not found.")

with tab4:
    st.header(" Model A/B Playground")
    st.write("Compare the output of any two models side-by-side using the exact same generation parameters and seed.")
    st.info(" *Note: To prevent Mac memory crashes, models are loaded and run sequentially.*")

    model_options = [
        "SD 1.5 (Attention)", 
        "SD 1.5 (FFN)", 
        "SDXL (Attention)", 
        "SDXL (FFN)"
    ]

    col_a, col_b = st.columns(2)
    with col_a:
        model_a = st.selectbox("Select Model A:", model_options, index=0)
    with col_b:
        model_b = st.selectbox("Select Model B:", model_options, index=2)

    st.markdown("### Shared Parameters")
    comp_prompt = st.text_area("Prompt (Shared)", "A close up of a girl's face, looking at the camera, a black and white manga drawing, highly detailed style", key="comp_prompt")
    
    c_steps, c_cfg, c_seed = st.columns(3)
    with c_steps:
        comp_steps = st.slider("Inference Steps", 20, 50, 30, key="comp_steps")
    with c_cfg:
        comp_cfg = st.slider("CFG Scale", 1.0, 15.0, 7.5, key="comp_cfg")
    with c_seed:
        comp_seed = st.number_input("Random Seed (Forces identical composition)", value=42, key="comp_seed")

    if st.button(" Compare Models", type="primary"):
        if model_a == model_b:
            st.warning("Please select two different models to compare.")
        else:
            # Memory Safe Generation Helper Function
            def generate_for_comparison(model_name):
                engine = "SD 1.5 (Fast)" if "1.5" in model_name else "SDXL (High Detail)"
                injection = "Attention" if "Attention" in model_name else "FFN"
                target_dir = get_lora_dir(engine, injection)
                base_id = "runwayml/stable-diffusion-v1-5" if engine == "SD 1.5 (Fast)" else "stabilityai/stable-diffusion-xl-base-1.0"

                # 1. Purge memory completely
                if st.session_state.pipe is not None:
                    del st.session_state.pipe
                    st.session_state.pipe = None
                    st.session_state.loaded_config = None
                gc.collect()
                torch.mps.empty_cache()

                # 2. Load the specific model for comparison
                if engine == "SD 1.5 (Fast)":
                    temp_pipe = StableDiffusionPipeline.from_pretrained(base_id, torch_dtype=torch.float16).to("mps")
                else:
                    temp_pipe = StableDiffusionXLPipeline.from_pretrained(base_id, torch_dtype=torch.float16).to("mps")
                
                temp_pipe.unet = PeftModel.from_pretrained(temp_pipe.unet, target_dir)

                # 3. Generate image
                generator = torch.Generator("mps").manual_seed(int(comp_seed))
                img = temp_pipe(comp_prompt, num_inference_steps=comp_steps, guidance_scale=comp_cfg, generator=generator).images[0]

                # 4. Cleanup
                del temp_pipe
                gc.collect()
                torch.mps.empty_cache()
                
                return img

            status_text = st.empty()
            try:
                # Sequential Generation to protect RAM
                status_text.info(f"Step 1/2: Generating image for {model_a}...")
                img_a = generate_for_comparison(model_a)

                status_text.info(f"Step 2/2: Generating image for {model_b}...")
                img_b = generate_for_comparison(model_b)

                status_text.empty()

                # Display Results
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    st.image(img_a, caption=f"Model A: {model_a}", use_container_width=True)
                with res_col2:
                    st.image(img_b, caption=f"Model B: {model_b}", use_container_width=True)
                    
                st.success(" Comparison complete!")
            
            except Exception as e:
                status_text.empty()
                st.error(f"Failed to generate comparison. Error: {e}")