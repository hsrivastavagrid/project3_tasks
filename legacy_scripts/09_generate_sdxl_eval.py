import torch
import os
import gc
from diffusers import StableDiffusionXLPipeline
from peft import PeftModel

# CONFIGURATION
MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
LORA_DIR = "output_lora_sdxl"
OUTPUT_DIR = "sweep_eval_sdxl"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

PROMPT = "A close up of a girl's face, looking at the camera, a black and white manga drawing, highly detailed style"

def generate_eval_image():
    print(f"Creating directory: '{OUTPUT_DIR}'...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading SDXL Base Model into Mac Memory...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID, 
        torch_dtype=torch.float16
    ).to(DEVICE)

    print(f"Injecting LoRA weights from '{LORA_DIR}'...")
    if not os.path.exists(LORA_DIR):
        print(f" Error: Could not find the folder '{LORA_DIR}'. Please double-check your folder names.")
        return

    pipe.unet = PeftModel.from_pretrained(pipe.unet, LORA_DIR)

    print("Generating evaluation image...")
    # Using a manual seed ensures the composition is consistent if ever run it again
    generator = torch.Generator(device=DEVICE).manual_seed(42)
    
    image = pipe(
        prompt=PROMPT, 
        num_inference_steps=30, 
        guidance_scale=7.5,
        generator=generator
    ).images[0]

    output_path = os.path.join(OUTPUT_DIR, "R8_LR0.0001_S1000.png")
    image.save(output_path)
    print(f" Success! Evaluation image saved to: {output_path}")

    # Aggressive memory cleanup
    del pipe
    gc.collect()
    torch.mps.empty_cache()

if __name__ == "__main__":
    generate_eval_image()