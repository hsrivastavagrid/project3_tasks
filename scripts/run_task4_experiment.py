import os
import json
import shutil
import subprocess
from pathlib import Path
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

def main():
    print("🚀 Starting Task 4 Caption Ablation Study...")
    
    # We will use the Anime dataset you already downloaded
    raw_dir = Path("data/raw_anime")
    if not raw_dir.exists() or len(list(raw_dir.glob("*.jpg"))) == 0:
        print("❌ Error: data/raw_anime is empty. Please ensure you have images there!")
        return

    # Create the 3 distinct tracks
    tracks = {
        "blip_only": "data/task4_blip",
        "simple_manual": "data/task4_simple",
        "augmented": "data/task4_augmented"
    }

    # Setup directories
    for name, path in tracks.items():
        Path(path).mkdir(parents=True, exist_ok=True)
        # Copy images over so each track has its own isolated dataset
        for img_path in raw_dir.glob("*.jpg"):
            shutil.copy(img_path, Path(path) / img_path.name)

    print("🤖 Initializing BLIP for Track 1...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to("mps")

    # Generate the 3 distinct metadata files
    for img_path in raw_dir.glob("*.jpg"):
        img = Image.open(img_path).convert("RGB")
        filename = img_path.name
        
        # Track 1: BLIP Auto-Caption Only
        inputs = processor(img, return_tensors="pt").to("mps")
        out = model.generate(**inputs, max_new_tokens=20)
        blip_caption = processor.decode(out[0], skip_special_tokens=True)
        
        # Track 2: Simulated "Manual" Simple Tag
        simple_caption = "anime drawing of a character"
        
        # Track 3: Heavily Augmented / LLM-Style Prompt
        augmented_caption = f"{blip_caption}, masterpiece, highly detailed, vivid colors, 4k resolution, studio ghibli aesthetic, trending on artstation"

        # Save to respective JSONL files
        with open(Path(tracks["blip_only"]) / "metadata.jsonl", "a") as f:
            f.write(json.dumps({"file_name": filename, "text": blip_caption}) + "\n")
            
        with open(Path(tracks["simple_manual"]) / "metadata.jsonl", "a") as f:
            f.write(json.dumps({"file_name": filename, "text": simple_caption}) + "\n")
            
        with open(Path(tracks["augmented"]) / "metadata.jsonl", "a") as f:
            f.write(json.dumps({"file_name": filename, "text": augmented_caption}) + "\n")

    print("✅ Datasets generated! Initiating training sequence for all 3 models...")
    

    # Automatically train the 3 models sequentially (Rank 8, 500 steps to save time)
    for track_name, path in tracks.items():
        print(f"\n🔥 Training Adapter: {track_name}...")
        cmd = [
            "python", "-m", "scripts.run_progressive_train",
            "--image_dir", path,
            "--metadata_path", f"{path}/metadata.jsonl",
            "--rank", "8",
            "--total_steps", "500" # Reduced steps so you aren't waiting hours
        ]
        subprocess.run(cmd)
        
        # Rename the output folder so we know which is which
        if Path("outputs/progressive_lora/lora_rank_8").exists():
            os.rename("outputs/progressive_lora/lora_rank_8", f"outputs/progressive_lora/lora_task4_{track_name}")

    print("\n🎉 Task 4 Engineering Complete! You now have 3 adapters trained on 3 different caption strategies.")

if __name__ == "__main__":
    main()