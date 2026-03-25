import torch
import torch.nn.functional as F
from PIL import Image
from typing import List, Union
from pathlib import Path
from transformers import CLIPProcessor, CLIPModel

class CLIPEvaluator:
    """
    An automated evaluation framework for calculating Prompt Adherence, 
    Style Consistency, and Image Diversity using OpenAI's CLIP model.
    """
    
    def __init__(self, model_id: str = "openai/clip-vit-base-patch32") -> None:
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"⚖️ Loading CLIP Evaluator ({model_id}) on {self.device}...")
        
        # Load the frozen CLIP model and its preprocessing pipeline
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        
        # We only use CLIP for inference/grading, never training
        self.model.eval()

    @torch.no_grad()
    def get_text_embedding(self, text: str) -> torch.Tensor:
        """Extracts the mathematical vector for a text prompt."""
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        outputs = self.model.get_text_features(**inputs)
        
        # FIX 2: Dynamically extract the tensor regardless of transformers version
        if hasattr(outputs, "text_embeds"):
            tensor = outputs.text_embeds
        elif hasattr(outputs, "pooler_output"):
            tensor = outputs.pooler_output
        elif isinstance(outputs, torch.Tensor):
            tensor = outputs
        else:
            tensor = outputs[0]
            
        return F.normalize(tensor, p=2, dim=-1)

    @torch.no_grad()
    def get_image_embedding(self, image: Image.Image) -> torch.Tensor:
        """Extracts the mathematical vector for a PIL Image."""
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model.get_image_features(**inputs)
        
        # FIX 2: Dynamically extract the tensor regardless of transformers version
        if hasattr(outputs, "image_embeds"):
            tensor = outputs.image_embeds
        elif hasattr(outputs, "pooler_output"):
            tensor = outputs.pooler_output
        elif isinstance(outputs, torch.Tensor):
            tensor = outputs
        else:
            tensor = outputs[0]
            
        return F.normalize(tensor, p=2, dim=-1)

    def calculate_prompt_adherence(self, image: Image.Image, prompt: str) -> float:
        """
        Metric 1: How well does the generated image match the text prompt?
        Returns a float between -1.0 and 1.0 (Higher is better).
        """
        image_emb = self.get_image_embedding(image)
        text_emb = self.get_text_embedding(prompt)
        
        # Cosine Similarity is simply the dot product of two normalized vectors
        similarity = torch.sum(image_emb * text_emb).item()
        return similarity

    def calculate_style_consistency(self, gen_image: Image.Image, ref_images: List[Image.Image]) -> float:
        """
        Metric 2: How well does the generated image match the training data style?
        Averages the similarity between the generated image and N reference images.
        """
        gen_emb = self.get_image_embedding(gen_image)
        
        scores = []
        for ref_img in ref_images:
            ref_emb = self.get_image_embedding(ref_img)
            score = torch.sum(gen_emb * ref_emb).item()
            scores.append(score)
            
        # Return the mean style similarity score
        return sum(scores) / len(scores) if scores else 0.0

    def calculate_diversity(self, gen_images: List[Image.Image]) -> float:
        """
        Metric 3: Is the model experiencing 'Mode Collapse'?
        Calculates the average similarity between all generated images.
        Lower is better (means the model is drawing diverse outputs).
        """
        if len(gen_images) < 2:
            return 0.0
            
        embeddings = [self.get_image_embedding(img) for img in gen_images]
        embeddings_tensor = torch.cat(embeddings) # Shape: [N, embedding_dim]
        
        # Calculate a similarity matrix for all images against all other images
        similarity_matrix = torch.matmul(embeddings_tensor, embeddings_tensor.T)
        
        # Extract the upper triangle (excluding the diagonal where an image matches itself)
        n = similarity_matrix.size(0)
        mask = torch.triu(torch.ones(n, n), diagonal=1).bool()
        inter_image_similarity = similarity_matrix[mask].mean().item()
        
        return inter_image_similarity