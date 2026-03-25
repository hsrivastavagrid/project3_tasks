import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from safetensors.torch import load_file

class LoRASVDAnalyzer:
    """
    Analyzes the learned weights of a trained LoRA model using 
    Singular Value Decomposition (SVD) to determine layer-wise importance.
    """
    def __init__(self, lora_path: str):
        self.lora_path = Path(lora_path)
        self.weights = self._load_weights()
        
    def _load_weights(self) -> Dict[str, torch.Tensor]:
        """Safely loads the PEFT safetensors file."""
        safetensor_path = self.lora_path / "adapter_model.safetensors"
        if not safetensor_path.exists():
            raise FileNotFoundError(f"Could not find adapter_model.safetensors at {self.lora_path}")
        return load_file(safetensor_path)

    def _parse_layer_name(self, key: str) -> Tuple[str, str]:
        """
        Extracts the U-Net Block (e.g., down_blocks.0) and the specific 
        layer type (e.g., to_q, ff.net) from the raw PEFT key.
        """
        # Example key: base_model.model.down_blocks.0.attentions.1.transformer_blocks.0.attn1.to_q.lora_A.weight
        
        # 1. Identify the macro-block
        if "down_blocks" in key:
            match = re.search(r"down_blocks\.(\d+)", key)
            block = f"Down Block {match.group(1)}" if match else "Down Blocks"
        elif "up_blocks" in key:
            match = re.search(r"up_blocks\.(\d+)", key)
            block = f"Up Block {match.group(1)}" if match else "Up Blocks"
        elif "mid_block" in key:
            block = "Mid Block"
        else:
            block = "Other"

        # 2. Identify the micro-layer
        if "to_q" in key: layer_type = "Attention (Query)"
        elif "to_k" in key: layer_type = "Attention (Key)"
        elif "to_v" in key: layer_type = "Attention (Value)"
        elif "to_out" in key: layer_type = "Attention (Out)"
        elif "ff.net" in key: layer_type = "Feed-Forward (FFN)"
        else: layer_type = "Other"

        return block, layer_type

    def analyze_svd_impact(self) -> pd.DataFrame:
        """
        Calculates W = B * A, performs SVD, and sums the singular values 
        to determine the mathematical 'importance' of each layer.
        """
        print(f"🧮 Performing SVD Analysis on {self.lora_path.name}...")
        
        # Pair up the A and B matrices for each layer
        layer_pairs = {}
        for key in self.weights.keys():
            if "lora_A" in key:
                base_name = key.replace(".lora_A.weight", "")
                layer_pairs.setdefault(base_name, {})['A'] = self.weights[key]
            elif "lora_B" in key:
                base_name = key.replace(".lora_B.weight", "")
                layer_pairs.setdefault(base_name, {})['B'] = self.weights[key]

        results = []
        
        for base_name, matrices in layer_pairs.items():
            if 'A' in matrices and 'B' in matrices:
                A = matrices['A'].float() # Cast to float32 for stable SVD math
                B = matrices['B'].float()
                
                # Reshape if necessary (Conv2d layers have extra dimensions)
                if len(A.shape) > 2: A = A.squeeze()
                if len(B.shape) > 2: B = B.squeeze()
                
                # Compute the full learned weight matrix: W = B * A
                W = torch.matmul(B, A)
                
                # Perform Singular Value Decomposition
                singular_values = torch.linalg.svdvals(W)
                
                # The sum of singular values represents the total magnitude of change
                importance_score = torch.sum(singular_values).item()
                
                block, layer_type = self._parse_layer_name(base_name)
                
                results.append({
                    "U-Net_Block": block,
                    "Layer_Type": layer_type,
                    "SVD_Importance": importance_score
                })

        return pd.DataFrame(results)

def main():
    parser = argparse.ArgumentParser(description="LoRA SVD Weight Analyzer")
    parser.add_argument("--lora_dir", type=str, default="outputs/ablation_study/lora_attention-ffn", help="Path to the trained LoRA")
    args = parser.parse_args()

    analyzer = LoRASVDAnalyzer(args.lora_dir)
    try:
        df = analyzer.analyze_svd_impact()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Make sure you run the ablation training script first!")
        return

    # Aggregate scores by Block and Layer Type
    agg_df = df.groupby(["U-Net_Block", "Layer_Type"])["SVD_Importance"].mean().reset_index()
    
    # Pivot the table for the Seaborn Heatmap
    heatmap_data = agg_df.pivot(index="U-Net_Block", columns="Layer_Type", values="SVD_Importance")
    heatmap_data = heatmap_data.fillna(0) # Fill missing combinations with 0

    # Ensure logical ordering of U-Net blocks (Down -> Mid -> Up)
    ordered_index = [idx for idx in heatmap_data.index if "Down" in idx] + \
                    [idx for idx in heatmap_data.index if "Mid" in idx] + \
                    [idx for idx in heatmap_data.index if "Up" in idx]
    heatmap_data = heatmap_data.reindex(ordered_index)

    print("\n📊 Generating SVD Heatmap...")
    sns.set_theme(style="darkgrid", context="paper", font_scale=1.1)
    plt.figure(figsize=(10, 6))
    
    ax = sns.heatmap(
        heatmap_data, 
        cmap="magma", 
        annot=True, 
        fmt=".1f", 
        linewidths=.5,
        cbar_kws={'label': 'Mean SVD Importance (Magnitude of Update)'}
    )
    
    plt.title(f"LoRA Layer Importance SVD Map: {Path(args.lora_dir).name}", pad=20, fontsize=14)
    plt.xlabel("Targeted Neural Network Layers", labelpad=10)
    plt.ylabel("U-Net Architecture Blocks", labelpad=10)
    plt.tight_layout()
    
    output_img = Path("outputs") / f"svd_heatmap_{Path(args.lora_dir).name}.png"
    plt.savefig(output_img, dpi=300)
    print(f"✅ Heatmap saved successfully to {output_img}")

if __name__ == "__main__":
    main()