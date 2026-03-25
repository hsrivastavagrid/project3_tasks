import os
import json
import subprocess
import argparse
from pathlib import Path
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

def main():
    parser = argparse.ArgumentParser(description="End-to-End LoRA Training Pipeline")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing user images")
    parser.add_argument("--output_name", type=str, required=True, help="Name of the final LoRA adapter")
    parser.add_argument("--style_tag", type=str, default="masterpiece, highly detailed", help="Augmentation tags")
    args = parser.parse_args()

    input_path = Path(args.input_dir)
    processed_dir = Path(f"data/processed_{args.output_name}")
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"🚀 Starting End-to-End Pipeline for: {args.output_name}")

    # 1. AUTO-CROP
    print("✂️ Step 1: Auto-cropping images to 512x512...")
    
    valid_images = []
    for img_file in input_path.glob("*.*"):
        if img_file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            try:
                img = Image.open(img_file).convert("RGB")
                # Simple center crop to 512x512
                width, height = img.size
                min_dim = min(width, height)
                left = (width - min_dim) / 2
                top = (height - min_dim) / 2
                img_cropped = img.crop((left, top, left + min_dim, top + min_dim)).resize((512, 512))
                
                out_path = processed_dir / img_file.name
                img_cropped.save(out_path)
                valid_images.append(out_path)
            except Exception as e:
                print(f"Skipping {img_file.name}: {e}")

    # 2. CAPTION & AUGMENT
    print(f"📝 Step 2: Auto-captioning and augmenting {len(valid_images)} images...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to("mps")
    
    metadata_file = processed_dir / "metadata.jsonl"
    with open(metadata_file, "w") as f:
        for img_path in valid_images:
            img = Image.open(img_path)
            inputs = processor(img, return_tensors="pt").to("mps")
            out = model.generate(**inputs, max_new_tokens=20)
            blip_caption = processor.decode(out[0], skip_special_tokens=True)
            
            # AUGMENTATION HAPPENS HERE
            final_caption = f"{blip_caption}, {args.style_tag}"
            f.write(json.dumps({"file_name": img_path.name, "text": final_caption}) + "\n")

    # 3. TRAIN LoRA
    print("🧠 Step 3: Initiating LoRA Training...")
    cmd = [
        "python", "-m", "scripts.run_progressive_train",
        "--image_dir", str(processed_dir),
        "--metadata_path", str(metadata_file),
        "--rank", "8",
        "--total_steps", "1000"
    ]
    subprocess.run(cmd)

    # 4. RENAME OUTPUT
    if Path("outputs/progressive_lora/lora_rank_8").exists():
        os.rename("outputs/progressive_lora/lora_rank_8", f"outputs/progressive_lora/lora_{args.output_name}")
        
    print(f"✅ Pipeline Complete! Adapter saved to outputs/progressive_lora/lora_{args.output_name}")

if __name__ == "__main__":
    main()