import torch
import torch.nn.functional as F
from diffusers import StableDiffusionXLPipeline, DDPMScheduler
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import gc

# 1. HARDCODED PARAMETERS
RANK = 8
LR = 1e-4
STEPS = 1000

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DATA_DIR = "data"

RUN_NAME = f"R{RANK}_LR{LR}_S{STEPS}"
OUTPUT_DIR = f"sweep_weights_sdxl_ffn/lora_{RUN_NAME}"
EVAL_DIR = "sweep_eval_sdxl_ffn"
DEVICE = "mps"
BATCH_SIZE = 1
RESOLUTION = 512

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

#  2. DATASET CLASS
class SDXLStyleDataset(Dataset):
    def __init__(self, data_dir, tokenizer_1, tokenizer_2):
        self.data_dir = data_dir
        self.tokenizer_1 = tokenizer_1
        self.tokenizer_2 = tokenizer_2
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
            
        inputs_1 = self.tokenizer_1(prompt, padding="max_length", max_length=self.tokenizer_1.model_max_length, truncation=True, return_tensors="pt")
        inputs_2 = self.tokenizer_2(prompt, padding="max_length", max_length=self.tokenizer_2.model_max_length, truncation=True, return_tensors="pt")
        return {"pixel_values": image, "input_ids_1": inputs_1.input_ids.squeeze(), "input_ids_2": inputs_2.input_ids.squeeze()}

# 3. TRAINING LOOP
def train():
    print(f"\n{'='*50}")
    print(f" STARTING SDXL FFN (Single Run): Rank={RANK} | LR={LR} | Steps={STEPS}")
    print(f"{'='*50}\n")
    
    tokenizer_1 = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer_2")
    text_encoder_1 = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder").to(DEVICE, dtype=torch.float16)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(MODEL_ID, subfolder="text_encoder_2").to(DEVICE, dtype=torch.float16)
    
    pipe = StableDiffusionXLPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    vae = pipe.vae
    unet = pipe.unet
    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
    
    vae.requires_grad_(False)
    text_encoder_1.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()

    # Targeting the SDXL Feed-Forward Network
    lora_config = LoraConfig(
        r=RANK, 
        lora_alpha=RANK, 
        target_modules=["ff.net.0.proj", "ff.net.2"]
    )
    unet = get_peft_model(unet, lora_config).to(DEVICE, dtype=torch.float32)
    unet.train()

    optimizer = torch.optim.AdamW(unet.parameters(), lr=LR)
    dataset = SDXLStyleDataset(DATA_DIR, tokenizer_1, tokenizer_2)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    add_time_ids = torch.tensor([[RESOLUTION, RESOLUTION, 0, 0, RESOLUTION, RESOLUTION]]).to(DEVICE, dtype=torch.float32)

    step = 0
    while step < STEPS:
        for batch in dataloader:
            if step >= STEPS: break
            
            pixel_values = batch["pixel_values"].to(DEVICE, dtype=torch.float32)
            vae.to(dtype=torch.float32)
            latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
            latents = latents.to(dtype=torch.float32)
            
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (BATCH_SIZE,), device=DEVICE).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            
            prompt_embeds_1_out = text_encoder_1(batch["input_ids_1"].to(DEVICE), output_hidden_states=True)
            prompt_embeds_1 = prompt_embeds_1_out.hidden_states[-2]
            prompt_embeds_2_out = text_encoder_2(batch["input_ids_2"].to(DEVICE), output_hidden_states=True)
            prompt_embeds_2 = prompt_embeds_2_out.hidden_states[-2]
            pooled_prompt_embeds = prompt_embeds_2_out[0]
            
            prompt_embeds = torch.concat([prompt_embeds_1, prompt_embeds_2], dim=-1).to(dtype=torch.float32)
            added_cond_kwargs = {"text_embeds": pooled_prompt_embeds.to(dtype=torch.float32), "time_ids": add_time_ids}
            
            noise_pred = unet(noisy_latents, timesteps, prompt_embeds, added_cond_kwargs=added_cond_kwargs).sample
            loss = F.mse_loss(noise_pred, noise)
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            if step % 100 == 0:
                print(f"Step {step}/{STEPS} - Loss: {loss.item():.4f}")
            step += 1

    print(f"Saving SDXL FFN weights to {OUTPUT_DIR}...")
    unet.save_pretrained(OUTPUT_DIR)

    # 4. AUTO-GENERATE EVAL IMAGE
    print("Generating SDXL FFN evaluation image...")
    del unet, vae, text_encoder_1, text_encoder_2, optimizer, dataloader, dataset
    gc.collect()
    torch.mps.empty_cache()
    
    eval_pipe = StableDiffusionXLPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    eval_pipe.unet = PeftModel.from_pretrained(eval_pipe.unet, OUTPUT_DIR)
    
    prompt = "A close up of a girl's face, looking at the camera, a black and white manga drawing, highly detailed style"
    image = eval_pipe(prompt, num_inference_steps=30, guidance_scale=7.5).images[0]
    
    img_path = os.path.join(EVAL_DIR, f"{RUN_NAME}.png")
    image.save(img_path)
    print(f" SDXL FFN Eval image saved to {img_path}")

if __name__ == "__main__":
    train()