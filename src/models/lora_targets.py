from typing import List
from peft import LoraConfig

def get_lora_config(injection_strategy: str, rank: int = 8, alpha: int = 8) -> LoraConfig:
    """
    Returns a PEFT LoraConfig object based on the requested U-Net injection strategy.
    
    Args:
        injection_strategy (str): One of 'attention-only', 'ffn-only', 'attention-ffn', 'all-layers'.
        rank (int): The bottleneck dimension for the LoRA adapter.
        alpha (int): The scaling factor for the LoRA weights.
        
    Returns:
        LoraConfig: The configured PEFT adapter settings.
    """
    
    # 1. Define the mathematical layer names inside the Diffusers U-Net
    attention_layers = ["to_k", "to_q", "to_v", "to_out.0"]
    ffn_layers = ["ff.net.0.proj", "ff.net.2"]
    
    # 2. Map the strategy to the layers
    if injection_strategy == "attention-only":
        target_modules = attention_layers
    elif injection_strategy == "ffn-only":
        target_modules = ffn_layers
    elif injection_strategy == "attention-ffn":
        target_modules = attention_layers + ffn_layers
    elif injection_strategy == "all-layers":
        # Using a regex to target every Linear and Conv2d layer in the U-Net
        target_modules = ".*(to_k|to_q|to_v|to_out.0|ff.net.0.proj|ff.net.2|proj_in|proj_out|conv1|conv2).*"
    else:
        raise ValueError(f"Unknown injection strategy: {injection_strategy}")
        
    print(f"🧬 Configuring LoRA for '{injection_strategy}' (Targeting {len(target_modules) if isinstance(target_modules, list) else 'ALL regex'} layer types)")

    # 3. Return the compiled configuration
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=0.1,
        bias="none"
    )