import os
from datasets import load_dataset
from PIL import Image

def prepare_dataset(save_dir="data", num_images=100):
    print("Downloading dataset...")
    # Load dataset for testing
    dataset = load_dataset("Chan-Y/Manga-Drawings", split=f"train[:{num_images}]")
    
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Processing {num_images} images...")
    for i, item in enumerate(dataset):
        if 'image' in item:
            img = item['image']
        else:
            continue
            
        img = img.convert("RGB")
        
        # Center crop and resize to 512x512
        width, height = img.size
        min_dim = min(width, height)
        left = (width - min_dim) / 2
        top = (height - min_dim) / 2
        right = (width + min_dim) / 2
        bottom = (height + min_dim) / 2
        
        img = img.crop((left, top, right, bottom))
        img = img.resize((512, 512), Image.LANCZOS)
        
        img.save(os.path.join(save_dir, f"manga_{i:03d}.jpg"))
        
        # Create a basic text caption file for each image
        with open(os.path.join(save_dir, f"manga_{i:03d}.txt"), "w") as f:
            f.write("a black and white manga drawing, highly detailed style")

    print(f"Done! Saved to {save_dir}/")

if __name__ == "__main__":
    prepare_dataset()