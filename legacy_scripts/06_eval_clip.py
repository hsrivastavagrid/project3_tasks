import os
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# CONFIGURATION
EVAL_DIR = "sweep_eval"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL_ID = "openai/clip-vit-base-patch32"
PROMPT = "A close up of a girl's face, looking at the camera, a black and white manga drawing, highly detailed style"

def calculate_clip_scores():
    print("Loading CLIP Model into Mac memory...")
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(DEVICE)
    model.eval()

    if not os.path.exists(EVAL_DIR):
        print(f"Error: Could not find '{EVAL_DIR}' folder.")
        return
        
    image_files = [f for f in os.listdir(EVAL_DIR) if f.endswith(".png")]
    if not image_files:
        print(f"No PNG images found in '{EVAL_DIR}'.")
        return

    print(f"Found {len(image_files)} images. Calculating scores...\n")
    results = []

    with torch.no_grad():
        for img_name in image_files:
            img_path = os.path.join(EVAL_DIR, img_name)
            image = Image.open(img_path).convert("RGB")
            
            #Process text and image SIMULTANEOUSLY
            inputs = processor(text=[PROMPT], images=image, return_tensors="pt", padding=True).to(DEVICE)
            
            #Forward pass through the entire model
            outputs = model(**inputs)
            
            # The model automatically extracts, projects, and normalizes them
            text_embeds = outputs.text_embeds
            image_embeds = outputs.image_embeds
            
            # Calculate Cosine Similarity
            score = torch.matmul(text_embeds, image_embeds.t()).item()
            results.append((img_name, score))

    results.sort(key=lambda x: x[1], reverse=True)
    
    print("CLIP SCORE LEADERBOARD:")
    print("-" * 50)
    print(f"{'Rank':<5} | {'Model Parameters (Image)':<30} | {'Score'}")
    print("-" * 50)
    
    for i, (img_name, score) in enumerate(results):
        clean_name = img_name.replace(".png", "")
        if i == 0:
            print(f" {i+1:<2} | {clean_name:<30} | {score:.4f}  <-- BEST ALIGNMENT")
        else:
            print(f"   {i+1:<2} | {clean_name:<30} | {score:.4f}")

# Saving to JSON for streamlit
    import json
    score_dict = {name: round(score, 4) for name, score in results}
    with open(os.path.join(EVAL_DIR, "clip_scores.json"), "w") as f:
        json.dump(score_dict, f)
    print(" Scores saved to sweep_eval/clip_scores.json")

if __name__ == "__main__":
    calculate_clip_scores()