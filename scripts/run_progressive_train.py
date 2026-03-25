import argparse
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import CLIPTextModel, CLIPTokenizer
from tqdm import tqdm

from src.data.progressive_loader import ProgressiveStyleDataset

def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Progressive LoRA Training for Apple Silicon")
    parser.add_argument("--model_id", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--metadata_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/progressive_lora")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--total_steps", type=int, default=1000)
    return parser.parse_args()

def train_loop(
    unet: Any,
    vae: Any,
    text_encoder: Any,
    tokenizer: Any,
    noise_scheduler: Any,
    dataloader: DataLoader, 
    optimizer: torch.optim.Optimizer, 
    device: torch.device, 
    steps: int, 
    phase_name: str
) -> None:
    """Executes the mathematical training loop for a specific resolution phase."""
    print(f"\n🚀 Starting {phase_name} ({steps} steps)...")
    unet.train()
    
    progress_bar = tqdm(total=steps, desc=phase_name)
    step = 0
    
    while step < steps:
        for batch in dataloader:
            if step >= steps:
                break
                
            # 1. Load Images & Prompts to Mac Memory
            pixel_values = batch["pixel_values"].to(device, dtype=torch.float16)
            prompts = batch["prompt"]

            # 2. Convert pixels to Latents via VAE
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

            # 3. Sample random noise and timesteps
            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device)
            timesteps = timesteps.long()

            # Add noise to latents (Forward Diffusion Process)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # 4. Get Text Embeddings
            with torch.no_grad():
                text_inputs = tokenizer(prompts, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
                encoder_hidden_states = text_encoder(text_inputs.input_ids.to(device))[0]

            # 5. Predict the noise residual via U-Net
            # FIX: Mac MPS strictly requires input precision to match U-Net precision (float32)
            noisy_latents = noisy_latents.to(dtype=torch.float32)
            encoder_hidden_states = encoder_hidden_states.to(dtype=torch.float32)
            
            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

            # 6. Calculate Loss (Mean Squared Error) & Backpropagate
            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            progress_bar.update(1)
            progress_bar.set_postfix({"loss": loss.item()})
            step += 1
            
    progress_bar.close()
    print(f"✅ Finished {phase_name}.")

def main() -> None:
    args = get_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    weight_dtype = torch.float16 # Saves memory on MPS
    
    print(f"Hardware: Initializing on {device}...")

    # 1. Load the Core Stable Diffusion Components
    print("Loading base models (VAE, Text Encoder, Tokenizer, Scheduler)...")
    tokenizer = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder").to(device, dtype=weight_dtype)
    vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae").to(device, dtype=weight_dtype)
    unet = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet").to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

    # Freeze VAE and Text Encoder (we only train the U-Net LoRA)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False) # Freeze base UNet
    unet.enable_gradient_checkpointing() # CRITICAL for Mac memory safety

    # 2. Inject LoRA into the U-Net Attention Layers
    print(f"Injecting LoRA (Rank {args.rank}) into U-Net...")
    lora_config = LoraConfig(
        r=args.rank, lora_alpha=args.rank, target_modules=["to_k", "to_q", "to_v", "to_out.0"], lora_dropout=0.1
    )
    unet = get_peft_model(unet, lora_config)
    unet.to(device)
    
    # 3. Setup Optimizer
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, unet.parameters()), lr=args.learning_rate)

    # 4. Initialize Dataset
    dataset = ProgressiveStyleDataset(image_dir=args.image_dir, metadata_path=args.metadata_path, target_resolution=256)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    # 5. Execute Progressive Training
    half_steps = args.total_steps // 2
    train_loop(unet, vae, text_encoder, tokenizer, noise_scheduler, dataloader, optimizer, device, half_steps, "Phase 1 (256px Structural)")

    # Hot-Swap to 512px
    dataset.set_resolution(512)
    if device.type == "mps":
        torch.mps.empty_cache()

    train_loop(unet, vae, text_encoder, tokenizer, noise_scheduler, dataloader, optimizer, device, half_steps, "Phase 2 (512px Textural)")

    # 6. Save Weights
    output_path = Path(args.output_dir) / f"lora_rank_{args.rank}"
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"\n💾 Saving progressive LoRA weights to {output_path}")
    unet.save_pretrained(output_path)

if __name__ == "__main__":
    main()