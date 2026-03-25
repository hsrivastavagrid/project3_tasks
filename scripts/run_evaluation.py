import argparse
import csv
from pathlib import Path
from typing import List, Dict, Any
from PIL import Image
from tqdm import tqdm

# Import our custom MLOps modules
from src.models.peft_router import DynamicLoRARouter
from src.utils.metrics import CLIPEvaluator

def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated LoRA Evaluation & Scoring Pipeline")
    parser.add_argument("--lora_dir", type=str, required=True, help="Path to the trained LoRA folder (e.g., outputs/lora_rank_8)")
    parser.add_argument("--adapter_name", type=str, default="eval_target", help="Name to register in memory")
    parser.add_argument("--ref_dir", type=str, required=True, help="Directory containing your real Manga training images")
    parser.add_argument("--output_csv", type=str, default="outputs/evaluation_scores.csv")
    parser.add_argument("--resolution", type=int, default=512)
    return parser.parse_args()

def load_reference_images(ref_dir: str, max_images: int = 10) -> List[Image.Image]:
    """Loads a sample of real training images to act as the 'Style Ground Truth'."""
    path = Path(ref_dir)
    images = []
    valid_extensions = {".jpg", ".jpeg", ".png"}
    
    for file in path.iterdir():
        if file.suffix.lower() in valid_extensions:
            try:
                img = Image.open(file).convert("RGB")
                images.append(img)
                if len(images) >= max_images:
                    break
            except Exception as e:
                print(f"Skipping {file.name}: {e}")
                
    if not images:
        raise ValueError(f"No valid reference images found in {ref_dir}!")
    return images

def main() -> None:
    args = get_args()
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n⚙️ Initializing Evaluation Pipeline...")
    
    # 1. Load the Router & Evaluator
    router = DynamicLoRARouter()
    router.load_adapter(args.lora_dir, adapter_name=args.adapter_name)
    evaluator = CLIPEvaluator()
    
    # 2. Load Ground Truth Style Images
    print(f"Loading reference images from {args.ref_dir}...")
    ref_images = load_reference_images(args.ref_dir)

    # 3. Define the Diverse Prompt Matrix (Task 2 Requirement)
    test_prompts = [
        "A highly detailed portrait of a young warrior with spiky hair",
        "A close-up of a girl with large expressive eyes crying",
        "A sprawling futuristic city skyline with flying cars",
        "A tranquil Japanese garden with a koi pond and cherry blossoms",
        "An intense action scene with swords clashing and sparks flying",
        "A cozy interior of a messy bedroom with a computer desk",
        "A towering giant robot mecha standing in a desert",
        "A magical floating island in the sky",
        "An abstract swirl of dark energy and light magic",
        "A simple cup of coffee steaming on a wooden table"
    ]
    
    # We test each prompt across 5 seeds for statistical confidence intervals
    test_seeds = [42, 123, 456, 789, 1024]
    
    results: List[Dict[str, Any]] = []
    generated_images_for_diversity: List[Image.Image] = []

    print(f"\n🔬 Starting Automated Generation & Scoring ({len(test_prompts) * len(test_seeds)} total images)...")
    
    # 4. The Evaluation Loop
    for prompt_idx, prompt in enumerate(test_prompts):
        for seed in test_seeds:
            print(f"\n[Prompt {prompt_idx+1}/10 | Seed {seed}] Generating...")
            
            # Generate the image using our MPS-optimized router
            gen_image, latency = router.generate_and_benchmark(
                prompt=prompt, 
                resolution=args.resolution, 
                adapter_name=args.adapter_name, 
                seed=seed
            )
            generated_images_for_diversity.append(gen_image)
            
            # Save the image for the visual dashboard later
            img_filename = f"outputs/eval_p{prompt_idx}_s{seed}.png"
            gen_image.save(img_filename)
            
            # Calculate Automated Metrics!
            print("Grading with CLIP...")
            adherence_score = evaluator.calculate_prompt_adherence(gen_image, prompt)
            style_score = evaluator.calculate_style_consistency(gen_image, ref_images)
            
            print(f"↳ Adherence: {adherence_score:.4f} | Style: {style_score:.4f}")
            
            results.append({
                "Prompt_ID": prompt_idx,
                "Seed": seed,
                "Latency": round(latency, 4),
                "Prompt_Adherence": round(adherence_score, 4),
                "Style_Consistency": round(style_score, 4)
            })

    # 5. Calculate Global Diversity (Mode Collapse Check)
    print("\n🧮 Calculating Inter-Image Diversity Matrix...")
    diversity_score = evaluator.calculate_diversity(generated_images_for_diversity)
    print(f"Global Diversity Score (Lower is better): {diversity_score:.4f}")

    # 6. Save Data to CSV
    with open(output_path, mode="w", newline="") as csv_file:
        fieldnames = ["Prompt_ID", "Seed", "Latency", "Prompt_Adherence", "Style_Consistency"]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
            
    # Append the global diversity score to a separate log
    with open("outputs/global_metrics.txt", "w") as f:
        f.write(f"Adapter: {args.adapter_name}\n")
        f.write(f"Global Diversity (Inter-image similarity): {diversity_score:.4f}\n")

    print(f"\n✅ Evaluation complete! Data saved to {output_path}")

if __name__ == "__main__":
    main()