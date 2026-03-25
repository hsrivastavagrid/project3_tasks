import time
from peft import PeftModel
from typing import Any, Tuple, Optional

import torch
from diffusers import StableDiffusionPipeline

class DynamicLoRARouter:
    """
    Manages memory-safe loading and hot-swapping of LoRA adapters 
    on top of a frozen Stable Diffusion base model.
    """
    
    def __init__(self, base_model_id: str = "runwayml/stable-diffusion-v1-5") -> None:
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        
        # FIX 1: Force Float32 on Mac MPS. 
        # Float16 Attention layers frequently overflow into NaNs on Apple Silicon.
        self.weight_dtype = torch.float32 
        
        print(f"🧠 Initializing Base Pipeline ({base_model_id}) on {self.device} in {self.weight_dtype}...")
        
        from diffusers import StableDiffusionPipeline
        self.pipe = StableDiffusionPipeline.from_pretrained(
            base_model_id, 
            torch_dtype=self.weight_dtype,
            safety_checker=None
        ).to(self.device)
        
        self.pipe.enable_attention_slicing()
        
        self.active_adapter: Optional[str] = None
        self.loaded_adapters: list[str] = []

    def load_adapter(self, lora_dir: str, adapter_name: str) -> None:
        """
        Loads a LoRA adapter directly into the U-Net using PEFT.
        """
        if adapter_name in self.loaded_adapters:
            print(f"Adapter '{adapter_name}' is already loaded in memory.")
            return
            
        print(f"📥 Loading adapter '{adapter_name}' from {lora_dir}...")
        
        # FIX: Bypass diffusers and inject directly into the UNet using PEFT
        if not isinstance(self.pipe.unet, PeftModel):
            # First time loading an adapter: Wrap the base UNet
            self.pipe.unet = PeftModel.from_pretrained(
                self.pipe.unet, 
                lora_dir, 
                adapter_name=adapter_name
            )
        else:
            # Adding subsequent adapters to the already-wrapped UNet
            self.pipe.unet.load_adapter(lora_dir, adapter_name=adapter_name)
            
        self.loaded_adapters.append(adapter_name)

    def set_active_adapter(self, adapter_name: str) -> None:
        """
        Hot-swaps the active LoRA adapter directly inside the PEFT UNet.
        """
        if adapter_name not in self.loaded_adapters:
            raise ValueError(f"Adapter {adapter_name} not found. Load it first.")
            
        if self.active_adapter != adapter_name:
            print(f"🔄 Hot-swapping UNet memory to adapter: {adapter_name}")
            # Use PEFT's native router instead of the pipeline's router
            self.pipe.unet.set_adapter(adapter_name)
            self.active_adapter = adapter_name

    def blend_adapters(self, adapter_a: str, adapter_b: str, alpha: float, blended_name: str = "hybrid_blend") -> None:
        """
        Task 5: Real-time Latent Space Interpolation.
        Mathematically blends two LoRA adapters: alpha * A + (1 - alpha) * B.
        """
        if adapter_a not in self.loaded_adapters or adapter_b not in self.loaded_adapters:
            raise ValueError(f"Both '{adapter_a}' and '{adapter_b}' must be loaded first.")
            
        print(f"🧬 Blending {adapter_a} ({alpha*100:.0f}%) and {adapter_b} ({(1-alpha)*100:.0f}%) into {blended_name}...")
        
        # PEFT calculates the matrix interpolation natively
        self.pipe.unet.add_weighted_adapter(
            adapters=[adapter_a, adapter_b],
            weights=[alpha, 1.0 - alpha],
            adapter_name=blended_name,
            combination_type="linear"
        )
        
        self.loaded_adapters.append(blended_name)
        self.set_active_adapter(blended_name)

    def generate_and_benchmark(
        self, 
        prompt: str, 
        resolution: int, 
        adapter_name: str, 
        steps: int = 20,
        seed: int = 42
    ) -> Tuple[Any, float]:
        """
        Routes the prompt to the specified adapter and accurately 
        measures MPS latency, with a custom Float32 VAE decoder for Mac safety.
        """
        self.set_active_adapter(adapter_name)
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        if self.device.type == "mps":
            torch.mps.synchronize()
        start_time = time.time()
        
        # 1. Ask pipeline for raw latents ONLY (bypasses the internal VAE crash)
        latents = self.pipe(
            prompt=prompt,
            height=resolution,
            width=resolution,
            num_inference_steps=steps,
            generator=generator,
            output_type="latent" # Stop early!
        ).images
        
        # 2. Manual VAE Decode in float32
        if self.device.type == "mps":
            latents = latents.to(torch.float32)
            
        with torch.no_grad():
            image_tensor = self.pipe.vae.decode(latents / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
            
        # 3. Foolproof conversion from PyTorch Tensor to PIL Image
        image_tensor = (image_tensor / 2 + 0.5).clamp(0, 1) # Normalize to 0-1
        image_tensor = image_tensor.cpu().permute(0, 2, 3, 1).numpy()
        image_numpy = (image_tensor * 255).round().astype("uint8")[0]
        
        from PIL import Image
        image = Image.fromarray(image_numpy)
        
        if self.device.type == "mps":
            torch.mps.synchronize()
        latency = time.time() - start_time
        
        print(f"⏱️ Generated {resolution}px image in {latency:.2f} seconds.")
        return image, latency