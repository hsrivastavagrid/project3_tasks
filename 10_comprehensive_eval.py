import os
import torch
from PIL import Image
import torchvision.transforms as T
from transformers import CLIPProcessor, CLIPModel
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore

DATA_DIR = "data"
REPORT_FILE = "evaluation_metrics_report.md"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
PROMPT = "A close up of a girl's face, looking at the camera, a black and white manga drawing, highly detailed style"

IMAGE_NAME = "R8_LR0.0001_S1000.png" 

# Mapping exact folders
IMAGE_PATHS = {
    "SD 1.5 (Attention)": os.path.join("sweep_eval", IMAGE_NAME),
    "SD 1.5 (FFN)": os.path.join("sweep_eval_ffn", IMAGE_NAME),
    "SDXL (Attention)": os.path.join("sweep_eval_sdxl", IMAGE_NAME),
    "SDXL (FFN)": os.path.join("sweep_eval_sdxl_ffn", IMAGE_NAME)
}

def get_real_images_tensor(data_dir):
    """Loads real dataset images to act as the baseline for FID comparison."""
    transform = T.Compose([T.Resize((299, 299)), T.ToTensor()])
    image_paths = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_paths:
        raise ValueError(f"No images found in '{data_dir}' directory!")
        
    tensors = []
    # Cap at 50 to keep things extremely fast
    for path in image_paths[:50]:
        img = Image.open(path).convert("RGB")
        tensors.append((transform(img) * 255).byte())
    
    return torch.stack(tensors)

def calculate_metrics_for_single_image(img_path, real_images_tensor):
    """Calculates CLIP, FID, and IS for a single existing image."""
    METRIC_DEVICE = "cpu" 
    
    # Load the generated image
    img = Image.open(img_path).convert("RGB")
    transform = T.Compose([T.Resize((299, 299)), T.ToTensor()])
    
    base_tensor = (transform(img) * 255).byte()
    
    gen_tensor_metric = torch.stack([base_tensor, base_tensor]).to(METRIC_DEVICE)
    real_images_tensor_metric = real_images_tensor.to(METRIC_DEVICE)

    # 1. Calculate CLIP
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
    
    with torch.no_grad():
        inputs = clip_processor(text=[PROMPT], images=img, return_tensors="pt", padding=True).to(DEVICE)
        outputs = clip_model(**inputs)
        clip_score = torch.matmul(outputs.text_embeds, outputs.image_embeds.t()).item()

    # 2. Calculate FID
    fid = FrechetInceptionDistance(feature=64).to(METRIC_DEVICE)
    fid.update(real_images_tensor_metric, real=True)
    fid.update(gen_tensor_metric, real=False)
    fid_score = fid.compute().item()

    # 3. Calculate IS
    inception = InceptionScore().to(METRIC_DEVICE)
    inception.update(gen_tensor_metric)
    is_score, _ = inception.compute()
    is_score = is_score.item()

    # Algorithmic Overfitting Check
    overfit_status = " High Risk" if (clip_score > 0.35 and is_score <= 1.5) else " Pass"

    return clip_score, fid_score, is_score, overfit_status

def main():
    results = {}
    print("Loading baseline real images...")
    try:
        real_images_tensor = get_real_images_tensor(DATA_DIR)
    except Exception as e:
        print(f"Error: {e}")
        return

    for model_name, img_path in IMAGE_PATHS.items():
        print(f"\n🔍 Analyzing {model_name}...")
        
        if not os.path.exists(img_path):
            print(f"  -> Skipping: Could not find image at '{img_path}'")
            alt_path = img_path.replace("L0.0001", "LR0.0001")
            if os.path.exists(alt_path):
                print(f"  -> Found it under '{alt_path}' instead!")
                img_path = alt_path
            else:
                results[model_name] = {"CLIP": "N/A", "FID": "N/A", "IS": "N/A", "Overfit": "N/A"}
                continue
        
        clip, fid_score, is_score, overfit = calculate_metrics_for_single_image(img_path, real_images_tensor)
        
        results[model_name] = {
            "CLIP": f"{clip:.4f}",
            "FID": f"{fid_score:.2f}",
            "IS": f"{is_score:.2f}",
            "Overfit": overfit
        }

    # GENERATE MARKDOWN TABLE
    print("\nWriting Report to Markdown...")
    
    md_content = f"""# Architecture Evaluation Matrix

**Evaluation Target:** Single pre-generated images (`{IMAGE_NAME}`).

| Evaluation Metric | SD 1.5 (Attention) | SD 1.5 (FFN) | SDXL (Attention) | SDXL (FFN) |
| :--- | :--- | :--- | :--- | :--- |
| **CLIP Score** *(Target: ~0.25 - 0.35)* | {results.get('SD 1.5 (Attention)', {}).get('CLIP', 'N/A')} | {results.get('SD 1.5 (FFN)', {}).get('CLIP', 'N/A')} | {results.get('SDXL (Attention)', {}).get('CLIP', 'N/A')} | {results.get('SDXL (FFN)', {}).get('CLIP', 'N/A')} |
| **FID** *(Lower is better)* | {results.get('SD 1.5 (Attention)', {}).get('FID', 'N/A')} | {results.get('SD 1.5 (FFN)', {}).get('FID', 'N/A')} | {results.get('SDXL (Attention)', {}).get('FID', 'N/A')} | {results.get('SDXL (FFN)', {}).get('FID', 'N/A')} |
| **Human Evaluation** | Pending Input | Pending Input | Pending Input | Pending Input |
| **Overfitting Check** | {results.get('SD 1.5 (Attention)', {}).get('Overfit', 'N/A')} | {results.get('SD 1.5 (FFN)', {}).get('Overfit', 'N/A')} | {results.get('SDXL (Attention)', {}).get('Overfit', 'N/A')} | {results.get('SDXL (FFN)', {}).get('Overfit', 'N/A')} |

### 🔍 Metric Definitions & Nuances
* **CLIP Score:** Measures semantic alignment perfectly on single images. 
* **FID & IS Note:** Because these metrics are run against a single generated image rather than a batch of 1,000+, the scores are statistical approximations meant for *relative comparison* between these four models, not for absolute benchmark publishing.
"""

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(md_content)
        
    print(f"\n Done! The entire evaluation took seconds. Open '{REPORT_FILE}' to see your finalized metric table.")

if __name__ == "__main__":
    main()