import os
import time
import torch
import pandas as pd
from pathlib import Path
from diffusers import StableDiffusionPipeline
from transformers import CLIPProcessor, CLIPModel
from peft import PeftModel

def get_dir_size_mb(path):
    """Calculates the true file size of the adapter directory in MB."""
    if not os.path.exists(path): return 0
    total_size = sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())
    return round(total_size / (1024 * 1024), 2)

def main():
    print("🔬 Task 3: Full Ablation Audit & Cross-Layer Interference Test")
    
    strategies = ["attention-only", "ffn-only", "attention-ffn", "all-layers"]
    # Update these paths if you named your ablation outputs differently!
    base_lora_path = "outputs/ablation_study/lora_" 
    
    print("\nLoading Base SD 1.5 & CLIP Evaluator...")
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float32, safety_checker=None).to("mps")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("mps")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    prompt = "A majestic fantasy landscape, highly detailed style"
    generator_seed = 42
    
    metrics = []
    generated_images = {}

    for strat in strategies:
        lora_path = f"{base_lora_path}{strat}"
        
        # 1. Measure File Size
        size_mb = get_dir_size_mb(lora_path)
        if size_mb == 0:
            print(f"⚠️ Skipping {strat} - Adapter not found at {lora_path}")
            continue
            
        print(f"\n⚙️ Auditing Strategy: {strat} ({size_mb} MB)")
        
        # 2. Measure Inference Latency
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
        
        start_time = time.time()
        img = pipe(prompt, num_inference_steps=20, generator=torch.Generator("mps").manual_seed(generator_seed)).images[0]
        latency = time.time() - start_time
        
        generated_images[strat] = img
        
        metrics.append({
            "Injection_Strategy": strat,
            "Adapter_Size_MB": size_mb,
            "Inference_Latency_Sec": round(latency, 2)
        })
        
        pipe.unet = pipe.unet.unload()

    # --- CROSS-LAYER INTERFERENCE MATH ---
    print("\n🚨 Calculating Cross-Layer Interference...")
    if "attention-only" in generated_images and "all-layers" in generated_images:
        inputs_attn = clip_processor(images=generated_images["attention-only"], return_tensors="pt").to("mps")
        inputs_all = clip_processor(images=generated_images["all-layers"], return_tensors="pt").to("mps")
        
        # Safely extract the embeddings
        embed_attn = clip_model.get_image_features(pixel_values=inputs_attn.pixel_values)
        embed_all = clip_model.get_image_features(pixel_values=inputs_all.pixel_values)
        
        # Fail-safe: If transformers returned an object instead of a tensor, extract the tensor!
        if getattr(embed_attn, "pooler_output", None) is not None:
            embed_attn = embed_attn.pooler_output
        elif not isinstance(embed_attn, torch.Tensor):
            embed_attn = embed_attn[0]
            
        if getattr(embed_all, "pooler_output", None) is not None:
            embed_all = embed_all.pooler_output
        elif not isinstance(embed_all, torch.Tensor):
            embed_all = embed_all[0]
        
        # Calculate Cosine Similarity. If it's low, FFN layers are severely interfering with Attn layers.
        cos_sim = torch.nn.functional.cosine_similarity(embed_attn, embed_all).item()
        interference_penalty = round((1.0 - cos_sim) * 100, 2)
        
        print(f"   -> Attention-Only vs All-Layers Similarity: {cos_sim:.4f}")
        print(f"   -> FFN Interference Penalty: {interference_penalty}% divergence")
        if interference_penalty > 10.0:
            print("   -> ⚠️ High Cross-Layer Interference Detected! FFN layers are contradicting the Attention pathways.")
    else:
        print("   -> Missing required adapters to calculate interference. Make sure you have 'attention-only' and 'all-layers' trained.")

    # Save and display the dashboard
    df = pd.DataFrame(metrics)
    dashboard_path = Path("outputs/task3_ablation_dashboard.csv")
    dashboard_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dashboard_path, index=False)
    print("\n✅ Task 3 Dashboard Generated:")
    print(df)

    # Persist interference metrics for Streamlit display
    interference_path = Path("outputs/task3_interference_metrics.json")
    interference_data = {
        "attention_all_similarity": None,
        "interference_penalty": None
    }

    if "cos_sim" in locals():
        interference_data["attention_all_similarity"] = float(cos_sim)
        interference_data["interference_penalty"] = float(interference_penalty)

    import json
    with open(interference_path, "w", encoding="utf-8") as f:
        json.dump(interference_data, f, indent=2)

    print(f"\n✅ Interference metrics saved to {interference_path}")

if __name__ == "__main__":
    main()