import argparse
from datasets import load_dataset
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id", type=str, required=True)
    parser.add_argument("--num_images", type=int, default=30)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📥 STREAMING dataset: {args.dataset_id} (Bypassing 70GB download!)")
    
    # MLOPS UPGRADE: streaming=True prevents downloading the whole dataset!
    dataset = load_dataset(args.dataset_id, split="train", streaming=True)

    # In streaming mode, we pull the first item to inspect the columns
    iterator = iter(dataset)
    first_item = next(iterator)
    
    image_col = None
    for col in first_item.keys():
        if col.lower() in ["image", "img", "picture","jpg", "jpeg", "png"]:
            image_col = col
            break
            
    if not image_col:
        print(f"❌ Could not find an image column. Available columns: {list(first_item.keys())}")
        return

    print(f"✅ Found image column: '{image_col}'. Extracting {args.num_images} images from the cloud stream...")

    saved = 0
    
    # Process the first item we already pulled
    try:
        img = first_item[image_col]
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(out_dir / f"image_{saved:03d}.jpg")
        saved += 1
    except Exception:
        pass

    # Stream the rest directly from the cloud
    for item in iterator:
        if saved >= args.num_images:
            break
        try:
            img = item[image_col]
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(out_dir / f"image_{saved:03d}.jpg")
            saved += 1
        except Exception:
            continue

    print(f"🎉 Successfully streamed and saved {saved} images to {args.output_dir}!")

if __name__ == "__main__":
    main()