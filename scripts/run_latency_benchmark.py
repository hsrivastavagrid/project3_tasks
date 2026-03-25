import argparse
import csv
from pathlib import Path
from typing import List

from src.models.peft_router import DynamicLoRARouter

def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MPS Latency Benchmark for LoRA Ranks & Resolutions")
    parser.add_argument("--lora_dir", type=str, default="outputs/progressive_lora", help="Base directory containing trained LoRAs")
    parser.add_argument("--output_csv", type=str, default="outputs/latency_benchmark_results.csv")
    parser.add_argument("--prompt", type=str, default="A highly detailed manga drawing of a futuristic city skyline")
    parser.add_argument("--steps", type=int, default=20, help="Inference steps per test")
    return parser.parse_args()

def main() -> None:
    args = get_args()
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. The Experimental Matrix defined in Task 1
    target_ranks: List[int] = [4, 8, 16]
    target_resolutions: List[int] = [256, 384, 512]
    
    # Initialize our custom Router
    router = DynamicLoRARouter()
    
    # 2. Pre-load all available adapters into Mac Memory 
    # (This prevents SSD read times from ruining our latency benchmarks)
    available_adapters = []
    for rank in target_ranks:
        adapter_path = Path(args.lora_dir) / f"lora_rank_{rank}"
        adapter_name = f"rank_{rank}"
        
        if adapter_path.exists():
            router.load_adapter(str(adapter_path), adapter_name=adapter_name)
            available_adapters.append(adapter_name)
        else:
            print(f"⚠️ Warning: Weights for Rank {rank} not found at {adapter_path}. Skipping.")

    if not available_adapters:
        print("❌ Error: No LoRA weights found. Please run the training script first!")
        return

    # 3. Execute the Matrix & Record Data
    results = []
    print("\n🔬 Starting Latency Benchmark Matrix...")
    
    for adapter_name in available_adapters:
        for res in target_resolutions:
            print(f"\n--- Testing: {adapter_name.upper()} at {res}x{res} ---")
            
            # Warm-up run (GPU first-run is always slow, we discard this time)
            _, _ = router.generate_and_benchmark(args.prompt, res, adapter_name, steps=5)
            
            # Actual recorded run
            image, latency = router.generate_and_benchmark(args.prompt, res, adapter_name, steps=args.steps)
            
            # Save the image for visual inspection later
            image_filename = f"outputs/benchmark_{adapter_name}_{res}px.jpg"
            image.save(image_filename)
            
            results.append({
                "Adapter_Rank": adapter_name.split("_")[1],
                "Resolution": res,
                "Latency_Seconds": round(latency, 4),
                "Steps": args.steps
            })

    # 4. Save results to CSV for Seaborn Plotting later
    with open(output_path, mode="w", newline="") as csv_file:
        fieldnames = ["Adapter_Rank", "Resolution", "Latency_Seconds", "Steps"]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        
        writer.writeheader()
        for row in results:
            writer.writerow(row)
            
    print(f"\n✅ Benchmark complete! Data saved to {output_path}")

if __name__ == "__main__":
    main()