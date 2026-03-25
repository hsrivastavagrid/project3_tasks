import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline, DDPMScheduler
from peft import LoraConfig, get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader

#  1. CONFIGURATION
MODEL_ID = "runwayml/stable-diffusion-v1-5"
DATA_DIR = "data"
OUTPUT_DIR = "output_lora"
DEVICE = "mps" 
BATCH_SIZE = 1
STEPS = 1000
LEARNING_RATE = 1e-4
RANK = 8

# 2. DATASET CLASS
class StyleDataset(Dataset):
    def __init__(self, data_dir, tokenizer):
        self.data_dir = data_dir
        self.tokenizer = tokenizer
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
            
        inputs = self.tokenizer(prompt, padding="max_length", max_length=self.tokenizer.model_max_length, truncation=True, return_tensors="pt")
        return {"pixel_values": image, "input_ids": inputs.input_ids.squeeze()}

def import_numpy(img):
    import numpy as np
    return np.array(img)

# 3. TRAINING LOOP
def train():
    print("Loading models...")
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder").to(DEVICE, dtype=torch.float16)
    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
    
    # Load pipeline just to grab the VAE and UNet
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    vae = pipe.vae
    unet = pipe.unet
    
    # Freeze VAE and Text Encoder
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    
    # Enable gradient checkpointing for memory
    unet.enable_gradient_checkpointing()

    # Inject LoRA into UNet Attention layers
    lora_config = LoraConfig(
        r=RANK,
        lora_alpha=RANK,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_config)
    unet.to(DEVICE, dtype=torch.float32) # Keep UNet in fp32 for stable training gradients on MPS
    unet.train()

    # Optimizer & DataLoader
    optimizer = torch.optim.AdamW(unet.parameters(), lr=LEARNING_RATE)
    dataset = StyleDataset(DATA_DIR, tokenizer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    print(f"Starting training for {STEPS} steps...")
    step = 0
    while step < STEPS:
        for batch in dataloader:
            if step >= STEPS: break
            
            # 1. Prepare latents
            pixel_values = batch["pixel_values"].to(DEVICE, dtype=torch.float16)
            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * vae.config.scaling_factor
            
            # 2. Add noise
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (BATCH_SIZE,), device=DEVICE).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            
            # 3. Get text embeddings
            encoder_hidden_states = text_encoder(batch["input_ids"].to(DEVICE))[0]
            
            # 4. Predict noise
            noise_pred = unet(noisy_latents.to(torch.float32), timesteps, encoder_hidden_states.to(torch.float32)).sample
            
            # 5. Calculate loss
            loss = F.mse_loss(noise_pred, noise.to(torch.float32))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            if step % 50 == 0:
                print(f"Step {step}/{STEPS} - Loss: {loss.item():.4f}")
            step += 1

    print("Training complete! Saving LoRA weights...")
    unet.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    train()