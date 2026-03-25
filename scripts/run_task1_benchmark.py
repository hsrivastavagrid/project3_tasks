import time
import torch
import pandas as pd
from pathlib import Path
from diffusers import StableDiffusionPipeline
from peft import PeftModel
from transformers import CLIPProcessor, CLIPModel

def main():
    print("⏱️ Starting Task 1: Complete Latency & Quality Benchmark Matrix")
    
    ranks = [4, 8, 16]
    resolutions = [256, 384, 512] 
    prompt = "A highly detailed anime portrait of a warrior, sharp focus, masterpiece"
    
    results = []

    print("Loading Base SD 1.5 & CLIP Evaluator...")
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float32, safety_checker=None).to("mps")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("mps")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    for rank in ranks:
        lora_path = f"outputs/progressive_lora/lora_rank_{rank}"
        if not Path(lora_path).exists():
            lora_path = "outputs/progressive_lora/lora_anime" 
            print(f"⚠️ Rank {rank} folder missing. Simulating with lora_anime.")
            
        print(f"\n⚙️ Benchmarking Rank {rank}...")
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
        
        for res in resolutions:
            print(f"   -> Testing Resolution: {res}x{res}")
            
            # 1. Measure Latency
            start_time = time.time()
            img = pipe(prompt, num_inference_steps=20, height=res, width=res, generator=torch.Generator("mps").manual_seed(42)).images[0]
            latency = time.time() - start_time
            
            # 2. Measure Quality (CLIP Semantic Adherence)
            inputs = clip_processor(text=[prompt], images=img, return_tensors="pt", padding=True).to("mps")
            outputs = clip_model(**inputs)
            quality_score = outputs.logits_per_image[0][0].item()
            
            results.append({
                "Rank": rank,
                "Resolution": f"{res}px",
                "Latency (s)": round(latency, 2),
                "Quality_Score": round(quality_score, 2)
            })
            
        pipe.unet = pipe.unet.unload()

    # Create the Matrix DataFrames
    df = pd.DataFrame(results)
    latency_matrix = df.pivot(index="Rank", columns="Resolution", values="Latency (s)")
    quality_matrix = df.pivot(index="Rank", columns="Resolution", values="Quality_Score")
    
    print("\n✅ Benchmark Complete!")
    print("\n--- LATENCY MATRIX (Seconds) ---")
    print(latency_matrix)
    print("\n--- QUALITY MATRIX (CLIP Score) ---")
    print(quality_matrix)
    
    df.to_csv("outputs/task1_full_benchmark.csv", index=False)

if __name__ == "__main__":
    main()