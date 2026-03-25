import os
import json
from pathlib import Path
from typing import Dict, List, Union

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class ProgressiveStyleDataset(Dataset):
    """
    A PyTorch Dataset designed for progressive LoRA training.
    
    This dataset dynamically resizes images to a target resolution using
    high-quality Lanczos interpolation. It features a hot-swap method 
    (`set_resolution`) allowing the training loop to scale from 256px 
    to 512px mid-training without reloading the dataset from memory.

    Args:
        image_dir (Union[str, Path]): Directory containing the training images.
        metadata_path (Union[str, Path]): Path to the JSONl file containing image captions.
        target_resolution (int): The initial spatial resolution (e.g., 256).
    """

    def __init__(self, image_dir: Union[str, Path], metadata_path: Union[str, Path], target_resolution: int) -> None:
        self.image_dir = Path(image_dir)
        self.metadata_path = Path(metadata_path)
        self.target_resolution = target_resolution
        
        # Load metadata (assuming a list of dicts: {"file_name": "img.jpg", "text": "a prompt"})
        self.image_data: List[Dict[str, str]] = self._load_metadata()
        
        # Initialize the image transformation pipeline
        self.transform = self._build_transform(self.target_resolution)

    def _load_metadata(self) -> List[Dict[str, str]]:
        """Reads the caption metadata file and returns a list of image-text pairs."""
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found at {self.metadata_path}")
            
        data = []
        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))
        return data

    def _build_transform(self, resolution: int) -> transforms.Compose:
        """Constructs the PyTorch transformation pipeline for the specified resolution."""
        return transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]) # Normalize to [-1, 1] for Diffusion models
        ])

    def set_resolution(self, new_resolution: int) -> None:
        """
        Hot-swaps the dataset's resolution. 
        
        Called by the progressive training loop to step up from 256px to 512px.
        """
        print(f"🔄 Scaling Dataset Resolution: {self.target_resolution}px -> {new_resolution}px")
        self.target_resolution = new_resolution
        self.transform = self._build_transform(new_resolution)

    def __len__(self) -> int:
        """Returns the total number of images in the dataset."""
        return len(self.image_data)

    def __getitem__(self, index: int) -> Dict[str, Union[torch.Tensor, str]]:
        """
        Fetches and transforms an image-caption pair by index.
        
        Returns:
            Dict containing 'pixel_values' (the image tensor) and 'prompt' (the text string).
        """
        item = self.image_data[index]
        img_path = self.image_dir / item["file_name"]
        
        # Convert to RGB to ensure 3 channels (handles black & white manga safely)
        image = Image.open(img_path).convert("RGB")
        pixel_values = self.transform(image)
        
        return {
            "pixel_values": pixel_values,
            "prompt": item["text"]
        }