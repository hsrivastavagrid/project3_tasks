import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline, DDPMScheduler
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import CLIPTextModel, CLIPTokenizer
import os
import argparse
from PIL import Image
from torch.utils.data import Dataset, DataLoader

#  1. ARGUMENT PARSER
parser = argparse.ArgumentParser(description="LoRA Hyperparameter Sweep")
parser.add_argument("--rank", type=int, required=True)
parser.add_argument("--lr", type=float, required=True)
parser.add_argument("--steps", type=int, required=True)
args = parser.parse_args()

MODEL_ID = "runwayml/stable-diffusion-v1-5"
DATA_DIR = "data"

RUN_NAME = f"R{args.rank}_LR{args.lr}_S{args.steps}"
OUTPUT_DIR = f"sweep_weights/lora_{RUN_NAME}"
EVAL_DIR = "sweep_eval"
DEVICE = "mps"
BATCH_SIZE = 1

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

# 2. DATASET CLASS
class StyleDataset(Dataset):
    def __init__(self, data_dir, tokenizer):
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.image_paths = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.jpg')]

    def __len__(self): return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        txt_path = img_path.replace('.jpg', '.txt')
        image = Image.open(img_path).convert("RGB")
        
        import numpy as np
        image = torch.from_numpy(np.array(image)).float() / 127.5 - 1.0
        image = image.permute(2, 0, 1)
        
        with open(txt_path, 'r') as f: prompt = f.read().strip()
        inputs = self.tokenizer(prompt, padding="max_length", max_length=self.tokenizer.model_max_length, truncation=True, return_tensors="pt")
        return {"pixel_values": image, "input_ids": inputs.input_ids.squeeze()}

# 3. TRAINING LOOP
def train():
    print(f"\n{'='*50}")
    print(f"🚀 STARTING RUN: Rank={args.rank} | LR={args.lr} | Steps={args.steps}")
    print(f"{'='*50}\n")
    
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder").to(DEVICE, dtype=torch.float16)
    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
    
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    vae = pipe.vae
    unet = pipe.unet
    
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()

    lora_config = LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=["to_q", "to_k", "to_v", "to_out.0"])
    unet = get_peft_model(unet, lora_config).to(DEVICE, dtype=torch.float32)
    unet.train()

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr)
    dataset = StyleDataset(DATA_DIR, tokenizer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    step = 0
    while step < args.steps:
        for batch in dataloader:
            if step >= args.steps: break
            
            pixel_values = batch["pixel_values"].to(DEVICE, dtype=torch.float16)
            latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (BATCH_SIZE,), device=DEVICE).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            
            encoder_hidden_states = text_encoder(batch["input_ids"].to(DEVICE))[0]
            noise_pred = unet(noisy_latents.to(torch.float32), timesteps, encoder_hidden_states.to(torch.float32)).sample
            
            loss = F.mse_loss(noise_pred, noise.to(torch.float32))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            if step % 100 == 0:
                print(f"Run {RUN_NAME} - Step {step}/{args.steps} - Loss: {loss.item():.4f}")
            step += 1

    print(f"Saving weights to {OUTPUT_DIR}...")
    unet.save_pretrained(OUTPUT_DIR)

    # 4. AUTO-GENERATE EVAL IMAGE
    print("Generating evaluation image...")
    del unet, vae, text_encoder, optimizer, dataloader, dataset 
    
    eval_pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    eval_pipe.unet = PeftModel.from_pretrained(eval_pipe.unet, OUTPUT_DIR)
    
    prompt = "A close up of a girl's face, looking at the camera, a black and white manga drawing, highly detailed style"
    image = eval_pipe(prompt, num_inference_steps=30, guidance_scale=7.5).images[0]
    
    img_path = os.path.join(EVAL_DIR, f"{RUN_NAME}.png")
    image.save(img_path)
    print(f"Eval image saved to {img_path}")

if __name__ == "__main__":
    train()