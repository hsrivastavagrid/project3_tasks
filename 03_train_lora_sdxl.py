import torch
import torch.nn.functional as F
from diffusers import StableDiffusionXLPipeline, DDPMScheduler
from peft import LoraConfig, get_peft_model
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# 1. CONFIGURATION
MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DATA_DIR = "data"
OUTPUT_DIR = "output_lora_sdxl"
DEVICE = "mps"
BATCH_SIZE = 1
STEPS = 1000
LEARNING_RATE = 1e-4
RANK = 8
RESOLUTION = 512

# 2. DATASET CLASS FOR SDXL
class SDXLStyleDataset(Dataset):
    def __init__(self, data_dir, tokenizer_1, tokenizer_2):
        self.data_dir = data_dir
        self.tokenizer_1 = tokenizer_1
        self.tokenizer_2 = tokenizer_2
        self.image_paths = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.jpg')]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        txt_path = img_path.replace('.jpg', '.txt')
        
        # Load Image
        image = Image.open(img_path).convert("RGB")
        image = torch.from_numpy(import_numpy(image)).float() / 127.5 - 1.0
        image = image.permute(2, 0, 1)
        
        # Load Text
        with open(txt_path, 'r') as f:
            prompt = f.read().strip()
            
        # SDXL requires tokenizing for BOTH text encoders
        inputs_1 = self.tokenizer_1(prompt, padding="max_length", max_length=self.tokenizer_1.model_max_length, truncation=True, return_tensors="pt")
        inputs_2 = self.tokenizer_2(prompt, padding="max_length", max_length=self.tokenizer_2.model_max_length, truncation=True, return_tensors="pt")
        
        return {
            "pixel_values": image, 
            "input_ids_1": inputs_1.input_ids.squeeze(),
            "input_ids_2": inputs_2.input_ids.squeeze()
        }

def import_numpy(img):
    import numpy as np
    return np.array(img)

# 3. TRAINING LOOP
def train():
    print("Loading SDXL models... (This might take a minute and use a lot of RAM)")
    
    # Load tokenizers
    tokenizer_1 = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer_2")
    
    # Load text encoders
    text_encoder_1 = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder").to(DEVICE, dtype=torch.float16)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(MODEL_ID, subfolder="text_encoder_2").to(DEVICE, dtype=torch.float16)
    
    # Load VAE and UNet
    pipe = StableDiffusionXLPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    vae = pipe.vae
    unet = pipe.unet
    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
    
    # Freeze Base Models
    vae.requires_grad_(False)
    text_encoder_1.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    unet.requires_grad_(False)
    
    # Enable gradient checkpointing to survive on Mac
    unet.enable_gradient_checkpointing()

    # Inject LoRA
    lora_config = LoraConfig(
        r=RANK,
        lora_alpha=RANK,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_config)
    unet.to(DEVICE, dtype=torch.float32)
    unet.train()

    optimizer = torch.optim.AdamW(unet.parameters(), lr=LEARNING_RATE)
    dataset = SDXLStyleDataset(DATA_DIR, tokenizer_1, tokenizer_2)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # SDXL specific time embeddings (original size, crops, target size)
    add_time_ids = torch.tensor([[RESOLUTION, RESOLUTION, 0, 0, RESOLUTION, RESOLUTION]]).to(DEVICE, dtype=torch.float32)

    print(f"Starting SDXL training for {STEPS} steps...")
    step = 0
    while step < STEPS:
        for batch in dataloader:
            if step >= STEPS: break
            
            # 1. Latents (Kept VAE in fp32 to prevent NaNs on Mac)
            pixel_values = batch["pixel_values"].to(DEVICE, dtype=torch.float32)
            vae.to(dtype=torch.float32)
            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * vae.config.scaling_factor
            latents = latents.to(dtype=torch.float32) 
            
            # 2. Add noise
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (BATCH_SIZE,), device=DEVICE).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            
            # 3. Get text embeddings from BOTH encoders (Using penultimate hidden layers)
            prompt_embeds_1_out = text_encoder_1(batch["input_ids_1"].to(DEVICE), output_hidden_states=True)
            prompt_embeds_1 = prompt_embeds_1_out.hidden_states[-2]
            
            prompt_embeds_2_out = text_encoder_2(batch["input_ids_2"].to(DEVICE), output_hidden_states=True)
            prompt_embeds_2 = prompt_embeds_2_out.hidden_states[-2]
            
            # The pooled 2D embeddings for SDXL's special kwargs
            pooled_prompt_embeds = prompt_embeds_2_out[0]
            
            # Concatenate the 3D embeddings (768 + 1280 = 2048 dimensions)
            prompt_embeds = torch.concat([prompt_embeds_1, prompt_embeds_2], dim=-1).to(dtype=torch.float32)
            pooled_prompt_embeds = pooled_prompt_embeds.to(dtype=torch.float32)
            
            # SDXL specifically needs these kwargs
            added_cond_kwargs = {"text_embeds": pooled_prompt_embeds, "time_ids": add_time_ids}
            
            # 4. Predict noise
            noise_pred = unet(noisy_latents, timesteps, prompt_embeds, added_cond_kwargs=added_cond_kwargs).sample
            
            # 5. Calculate loss
            loss = F.mse_loss(noise_pred, noise)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            if step % 50 == 0:
                print(f"Step {step}/{STEPS} - Loss: {loss.item():.4f}")
            step += 1

    print("Training complete! Saving SDXL LoRA weights...")
    unet.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    train()