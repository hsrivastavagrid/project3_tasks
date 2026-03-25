import argparse
import json
from pathlib import Path
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from tqdm import tqdm

def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated LoRA Data Preparation & Auto-Captioning")
    parser.add_argument("--raw_dir", type=str, required=True, help="Path to raw, uncropped images")
    parser.add_argument("--processed_dir", type=str, default="data/processed", help="Where to save the cropped images and JSONL")
    parser.add_argument("--resolution", type=int, default=512, help="Target resolution for cropping")
    parser.add_argument("--trigger_word", type=str, default="a black and white manga drawing, highly detailed style", help="Concept trigger phrase to append to all captions")
    return parser.parse_args()

def process_image(img_path: Path, resolution: int) -> Image.Image:
    """Opens an image, converts to RGB, and performs a center square crop."""
    try:
        img = Image.open(img_path).convert("RGB")
    except Exception as e:
        print(f"⚠️ Error opening {img_path.name}: {e}")
        return None

    # Calculate center crop
    width, height = img.size
    min_dim = min(width, height)
    left = (width - min_dim) / 2
    top = (height - min_dim) / 2
    right = (width + min_dim) / 2
    bottom = (height + min_dim) / 2
    
    # Crop and resize using high-quality Lanczos interpolation
    cropped_img = img.crop((left, top, right, bottom))
    return cropped_img.resize((resolution, resolution), Image.Resampling.LANCZOS)

def main():
    args = get_args()
    raw_path = Path(args.raw_dir)
    processed_path = Path(args.processed_dir)
    
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw image directory not found at {raw_path}")
        
    processed_path.mkdir(parents=True, exist_ok=True)
    
    # 1. Initialize BLIP AI Captioner
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f" Initializing BLIP Auto-Captioner on {device}...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
    
    valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    image_files = [f for f in raw_path.iterdir() if f.suffix.lower() in valid_extensions]
    
    if not image_files:
        print(f" No valid images found in {raw_path}")
        return

    print(f"\n Processing {len(image_files)} images...")
    metadata_entries = []
    
    # 2. Process Loop
    for idx, img_path in enumerate(tqdm(image_files, desc="Cropping & Captioning")):
        # Crop Image
        clean_img = process_image(img_path, args.resolution)
        if clean_img is None:
            continue
            
        # Standardize filename (e.g., manga_001.jpg)
        new_filename = f"manga_{idx:03d}.jpg"
        save_path = processed_path / new_filename
        clean_img.save(save_path, quality=95)
        
        # Generate AI Caption
        inputs = processor(clean_img, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=30)
        
        base_caption = processor.decode(out[0], skip_special_tokens=True)
        final_caption = f"{base_caption}, {args.trigger_word}"
        
        # Append to JSONL data
        metadata_entries.append({
            "file_name": new_filename,
            "text": final_caption
        })

    # 3. Save the JSONL Metadata
    jsonl_path = processed_path / "metadata.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for entry in metadata_entries:
            f.write(json.dumps(entry) + "\n")
            
    print(f"\n✅ Data Pipeline Complete!")
    print(f"Saved {len(metadata_entries)} processed images and metadata.jsonl to {processed_path}")
    print("\n YOU ARE NOW READY TO TRAIN!")

if __name__ == "__main__":
    main()