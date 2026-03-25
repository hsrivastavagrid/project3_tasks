import torch
import pandas as pd
from pathlib import Path
from diffusers import StableDiffusionPipeline
from transformers import CLIPProcessor, CLIPModel
from peft import PeftModel

def main():
    print("🚨 Starting Task 2: Style Leakage Detector & Before/After Comparison")
    
    out_dir = Path("outputs/task2_leakage")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Base SD 1.5 & CLIP Models...")
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", 
        torch_dtype=torch.float32, 
        safety_checker=None
    ).to("mps")
    
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("mps")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # OUT-OF-DOMAIN PROMPTS: Testing concepts the LoRA was NEVER trained on.
    # If the LoRA is overfitted, it will "bleed" the anime style onto these realistic prompts, 
    # causing a massive drop in the semantic accuracy score.
    out_of_domain_prompts = [
        "A sleek modern sports car driving on a highway, highly detailed photography",
        "A plate of spaghetti with meatballs, photorealistic",
        "A futuristic space station orbiting a planet, 3d render",
        "A golden retriever playing fetch in a park, national geographic photo"
    ]
    
    # We will test your main Anime adapter
    lora_path = "outputs/progressive_lora/lora_anime"
    if not Path(lora_path).exists():
        # Fallback just in case you named it differently
        lora_path = "outputs/progressive_lora/lora_task4_augmented" 
        print(f"⚠️ lora_anime not found. Falling back to {lora_path}")

    results = []

    for idx, prompt in enumerate(out_of_domain_prompts):
        print(f"\n🧪 Testing Out-of-Domain Prompt {idx+1}/4: '{prompt}'")
        
        generator = torch.Generator(device="mps").manual_seed(42)
        
        # --- BEFORE: Base Model Generation ---
        print("   -> Generating Base Model (Before)...")
        img_base = pipe(prompt, num_inference_steps=20, generator=generator).images[0]
        img_base.save(out_dir / f"before_{idx}.png")
        
        # Calculate Base Semantic Score
        inputs_base = clip_processor(text=[prompt], images=img_base, return_tensors="pt", padding=True).to("mps")
        score_base = clip_model(**inputs_base).logits_per_image[0][0].item()
        
        # --- AFTER: LoRA Injection ---
        print("   -> Injecting LoRA & Generating (After)...")
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
        
        # We prompt the exact same thing, but the LoRA's weights are active!
        img_lora = pipe(prompt, num_inference_steps=20, generator=torch.Generator("mps").manual_seed(42)).images[0]
        img_lora.save(out_dir / f"after_{idx}.png")
        
        # Calculate LoRA Semantic Score
        inputs_lora = clip_processor(text=[prompt], images=img_lora, return_tensors="pt", padding=True).to("mps")
        score_lora = clip_model(**inputs_lora).logits_per_image[0][0].item()
        
        # Calculate Leakage Drop (How much did the LoRA ruin the original prompt's accuracy?)
        leakage_drop = score_base - score_lora
        
        results.append({
            "Prompt": prompt[:30] + "...", # Truncate for clean table printing
            "Base_Score": round(score_base, 2),
            "LoRA_Score": round(score_lora, 2),
            "Leakage_Penalty": round(leakage_drop, 2)
        })
        
        # Unload adapter for next prompt so we always start clean
        pipe.unet = pipe.unet.unload()

    # Surface the Failure Cases (Sort by worst penalty)
    df = pd.DataFrame(results)
    df = df.sort_values(by="Leakage_Penalty", ascending=False)
    df.to_csv(out_dir / "task2_leakage_report.csv", index=False)
    
    print("\n✅ Leakage Detection Complete! Here are the sorted results (Highest Penalty = Worst Concept Bleed):")
    print(df.to_string(index=False))
    print("\n📸 Check outputs/task2_leakage/ to see the Before/After comparison images!")

if __name__ == "__main__":
    main()