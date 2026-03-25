import os
import torch
from pathlib import Path
from diffusers import StableDiffusionPipeline
from peft import PeftModel

def main():
    print("🔍 Generating Task 4 Comparison Images using direct PEFT injection...")
    out_dir = Path("outputs/task4_comparison")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Base SD 1.5 Model...")
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", 
        torch_dtype=torch.float32,
        safety_checker=None
    ).to("mps")

    # The prompt now properly contains the style triggers!
    prompt = "A close up of a girl's face looking at the camera, anime drawing, studio ghibli style"
    seed = 42
    tracks = ["blip_only", "simple_manual", "augmented"]

    for track in tracks:
        lora_path = f"outputs/progressive_lora/lora_task4_{track}"
        if not os.path.exists(lora_path):
            print(f"⚠️ Skipping {track}, adapter path not found.")
            continue
            
        print(f"🎨 Injecting PEFT adapter mathematically for: {track}...")
        
        # 1. Directly wrap the U-Net with the PEFT LoRA adapter
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
        
        # 2. Generate the image
        generator = torch.Generator(device="mps").manual_seed(seed)
        image = pipe(prompt, num_inference_steps=30, generator=generator).images[0]
        
        # 3. Save the result
        image.save(out_dir / f"comparison_{track}.png")
        print(f"   -> Saved comparison_{track}.png")
        
        # 4. CRITICAL: Unload the adapter so the next track starts with a clean base U-Net
        pipe.unet = pipe.unet.unload()

    print("\n✅ All comparison images saved to outputs/task4_comparison/ !")

if __name__ == "__main__":
    main()