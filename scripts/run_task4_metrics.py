import torch
import pandas as pd
from pathlib import Path
from diffusers import StableDiffusionPipeline
from transformers import CLIPProcessor, CLIPModel
from peft import PeftModel

def main():
    print("📊 Starting Task 4: 20-Prompt Metric & CLIP Embedding Analysis")
    
    # Initialize Models
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float32, safety_checker=None).to("mps")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("mps")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    # 20 Test Prompts testing different subjects, lighting, and actions
    test_prompts = [
        "A close up of a girl's face", "A cat sitting on a windowsill", "A sprawling futuristic city",
        "A warrior holding a sword", "A cup of coffee on a wooden table", "A mechanical robot",
        "A lush green forest with a river", "A vintage car driving down a road", "An astronaut in space",
        "A magical castle on a hill", "A detailed eye looking at the viewer", "A dog playing in the park",
        "A plate of delicious food", "A wise old man with a beard", "A beautiful sunset over the ocean",
        "A fierce dragon breathing fire", "A quiet library with tall bookshelves", "A glowing mushroom in a dark cave",
        "A musician playing a guitar", "A busy street market at night"
    ]
    
    tracks = ["blip_only", "simple_manual", "augmented"]
    style_trigger = ", anime drawing, studio ghibli style"
    
    results = []

    for track in tracks:
        lora_path = f"outputs/progressive_lora/lora_task4_{track}"
        if not Path(lora_path).exists():
            continue
            
        print(f"\n⚙️ Evaluating Adapter: {track}")
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
        
        for idx, base_prompt in enumerate(test_prompts):
            full_prompt = base_prompt + style_trigger
            
            # Generate Image
            generator = torch.Generator(device="mps").manual_seed(42)
            img = pipe(full_prompt, num_inference_steps=20, generator=generator).images[0]
            
            # CLIP Evaluation: Prompt Following & Embedding Extraction
            inputs = clip_processor(text=[full_prompt], images=img, return_tensors="pt", padding=True).to("mps")
            outputs = clip_model(**inputs)
            
            # Image-Text Similarity (Prompt Following)
            prompt_score = outputs.logits_per_image[0][0].item()
            
            # Extract Text Embedding Vector Norm (to analyze patterns)
            text_embeds = outputs.text_embeds[0]
            embedding_magnitude = torch.norm(text_embeds).item()
            
            results.append({
                "Track": track,
                "Prompt": base_prompt,
                "Prompt_Adherence_Score": prompt_score,
                "Text_Embedding_Magnitude": embedding_magnitude
            })
            
            if (idx + 1) % 5 == 0:
                print(f"   Processed {idx + 1}/20 prompts...")
                
        pipe.unet = pipe.unet.unload()

    # Save Results
    df = pd.DataFrame(results)
    df.to_csv("outputs/task4_clip_analysis.csv", index=False)
    
    print("\n✅ Evaluation complete! Summary of average scores:")
    print(df.groupby("Track")[["Prompt_Adherence_Score", "Text_Embedding_Magnitude"]].mean())

if __name__ == "__main__":
    main()