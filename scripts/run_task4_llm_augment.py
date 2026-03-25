import json
import shutil
from pathlib import Path
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

def main():
    print("🤖 Starting Task 4: True LLM Caption Paraphrasing & Augmentation")
    
    # We will use the base BLIP track as our starting point
    input_dir = Path("data/task4_blip")
    output_dir = Path("data/task4_llm_augmented")
    
    if not input_dir.exists() or not (input_dir / "metadata.jsonl").exists():
        print(f"⚠️ Could not find {input_dir}/metadata.jsonl. Make sure Task 4 base data exists.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy images over to the new isolated dataset
    print("📁 Copying image files to new track...")
    for img_path in input_dir.glob("*.jpg"):
        shutil.copy(img_path, output_dir / img_path.name)
        
    print("🧠 Loading Google Flan-T5 LLM to MPS (Apple Silicon)...")
    tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
    model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base").to("mps")

    augmented_metadata = []
    
    # Read the base BLIP captions
    with open(input_dir / "metadata.jsonl", "r") as f:
        lines = f.readlines()

    print("✍️ Synthetically rewriting captions with LLM...")
    
    for idx, line in enumerate(lines):
        data = json.loads(line)
        base_caption = data["text"]
        
        # PROMPT ENGINEERING: Force it to write a descriptive scene
        prompt = f"Describe a beautiful, highly detailed Studio Ghibli anime painting of {base_caption}. Include vivid lighting and rich aesthetic details."
        
        inputs = tokenizer(prompt, return_tensors="pt").to("mps")
        
        # Generation Tweaks: High temperature, no beams (forces creative hallucination)
        outputs = model.generate(
            **inputs,
            max_length=80,
            temperature=1.2,      # Cranked up for maximum creativity
            top_p=0.9,            # Nucleus sampling for better flow
            do_sample=True
        )
        
        new_caption = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        augmented_metadata.append({
            "file_name": data["file_name"],
            "text": new_caption
        })
        
        if (idx + 1) % 5 == 0:
            print(f"   -> Paraphrased {idx + 1}/{len(lines)} captions...")
            print(f"      Base: {base_caption}")
            print(f"      LLM : {new_caption}\n")

    # Save the new LLM-augmented metadata
    with open(output_dir / "metadata.jsonl", "w") as f:
        for entry in augmented_metadata:
            f.write(json.dumps(entry) + "\n")

    print(f"✅ True LLM Paraphrasing Complete! Saved to {output_dir}")
    print("The codebase now officially contains a real, synthetic NLP augmentation workflow.")

if __name__ == "__main__":
    main()