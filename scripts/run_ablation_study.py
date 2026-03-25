import argparse
import gc
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import get_peft_model
from torch.utils.data import DataLoader
from transformers import CLIPTextModel, CLIPTokenizer
from tqdm import tqdm

# Import our custom Data Loader and the new LoRA Configurator!
from src.data.progressive_loader import ProgressiveStyleDataset
from src.models.lora_targets import get_lora_config

def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated LoRA Ablation Study Orchestrator")
    parser.add_argument("--model_id", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--image_dir", type=str, required=True, help="Path to training images")
    parser.add_argument("--metadata_path", type=str, required=True, help="Path to JSONL metadata")
    parser.add_argument("--output_dir", type=str, default="outputs/ablation_study")
    parser.add_argument("--rank", type=int, default=8, help="Locked variable: LoRA Rank")
    parser.add_argument("--steps", type=int, default=1000, help="Locked variable: Total Steps")
    parser.add_argument("--seed", type=int, default=42, help="Locked variable: Random Seed")
    return parser.parse_args()

def execute_ablation_run(
    strategy: str,
    args: argparse.Namespace,
    device: torch.device,
    vae: Any,
    text_encoder: Any,
    tokenizer: Any,
    noise_scheduler: Any,
    dataloader: DataLoader
) -> None:
    """Executes a single isolated training run for a specific U-Net layer strategy."""
    print(f"\n{'='*50}\n🧪 STARTING ABLATION RUN: {strategy.upper()}\n{'='*50}")
    
    # 1. ALWAYS load a fresh U-Net to prevent weight contamination between runs!
    unet = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet").to(device)
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    
    # 2. Get the specific LoRA configuration for this strategy
    lora_config = get_lora_config(injection_strategy=strategy, rank=args.rank)
    unet = get_peft_model(unet, lora_config)
    unet.to(device)
    
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, unet.parameters()), lr=1e-4)
    unet.train()
    
    # 3. Training Loop (Standardized to 512px for the ablation study)
    progress_bar = tqdm(total=args.steps, desc=f"Training {strategy}")
    step = 0
    weight_dtype = torch.float16 if device.type == "mps" else torch.float32
    
    while step < args.steps:
        for batch in dataloader:
            if step >= args.steps:
                break
                
            pixel_values = batch["pixel_values"].to(device, dtype=weight_dtype)
            prompts = batch["prompt"]

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                text_inputs = tokenizer(prompts, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
                encoder_hidden_states = text_encoder(text_inputs.input_ids.to(device))[0]

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            noisy_latents = noisy_latents.to(dtype=torch.float32)
            encoder_hidden_states = encoder_hidden_states.to(dtype=torch.float32)
            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
            
            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            progress_bar.update(1)
            progress_bar.set_postfix({"loss": loss.item()})
            step += 1
            
    progress_bar.close()
    
    # 4. Save isolated weights
    output_path = Path(args.output_dir) / f"lora_{strategy}"
    output_path.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(output_path)
    print(f"✅ Saved {strategy} weights to {output_path}")
    
    # 5. Purge memory completely before the next strategy starts
    del unet
    del optimizer
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

def main() -> None:
    args = get_args()
    
    # Lock the scientific seed!
    torch.manual_seed(args.seed)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    weight_dtype = torch.float16 if device.type == "mps" else torch.float32
    print(f"Hardware: Initializing on {device}...")

    # Load shared, frozen models exactly once to save time
    print("Loading frozen VAE and Text Encoder...")
    tokenizer = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder").to(device, dtype=weight_dtype)
    vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae").to(device, dtype=weight_dtype)
    noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
    
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # Initialize fixed 512px dataset for the ablation
    dataset = ProgressiveStyleDataset(image_dir=args.image_dir, metadata_path=args.metadata_path, target_resolution=512)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    # The Core Ablation Matrix
    strategies = ["attention-only", "ffn-only", "attention-ffn", "all-layers"]
    
    for strategy in strategies:
        execute_ablation_run(strategy, args, device, vae, text_encoder, tokenizer, noise_scheduler, dataloader)

    print("\n🎉 Ablation Study Complete! All 4 models are successfully isolated and saved.")

if __name__ == "__main__":
    main()