import os
import re
from pathlib import Path
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm

# Constants
DATASET_DIR = Path("data/splits")
BEHAVIOURS = [
    "perching",
    "soaring",
    "ground_foraging",
    "diving_stooping",
    "scavenging",
    "kleptoparasitism"
]

# Text prompts for CLIP
PROMPTS = [
    "a bird perching sitting still on a branch or post",
    "a bird soaring gliding flying with wings fully spread",
    "a bird walking on the ground foraging for food",  
    "a bird diving stooping rapidly descending on prey",
    "a bird scavenging feeding on the ground near carrion",
    "two birds chasing fighting stealing food in the air"
]

def relabel_dataset():
    print("Loading CLIP model 'openai/clip-vit-base-patch32'...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Added use_safetensors=True to bypass security restrictions in older torch versions
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    print(f"Model loaded on {device}. Scanning dataset...")
    
    image_paths = []
    for split in ["train", "val", "test"]:
        split_dir = DATASET_DIR / split
        if not split_dir.exists():
            continue
        valid_exts = {".jpg", ".jpeg", ".png"}
        for root, _, files in os.walk(split_dir):
            for file in files:
                if Path(file).suffix.lower() in valid_exts:
                    image_paths.append(Path(root) / file)
                    
    print(f"Found {len(image_paths)} images to relabel.")
    
    renamed_count = 0
    # Process images in batches for speed (batch size 32)
    batch_size = 32
    
    for i in tqdm(range(0, len(image_paths), batch_size), desc="Relabeling Behaviours"):
        batch_paths = image_paths[i:i+batch_size]
        images = []
        valid_batch_paths = []
        
        for path in batch_paths:
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
                valid_batch_paths.append(path)
            except Exception as e:
                print(f"Error loading {path}: {e}")
                
        if not images:
            continue
            
        inputs = processor(text=PROMPTS, images=images, return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits_per_image = outputs.logits_per_image  # image-text similarity score
            probs = logits_per_image.softmax(dim=1)      # label probabilities
            
        # Get the best matching behaviour for each image
        best_indices = probs.argmax(dim=1).cpu().numpy()
        
        for path, best_idx in zip(valid_batch_paths, best_indices):
            best_behaviour = BEHAVIOURS[best_idx]
            
            # Extract species logic: assume filename format like Species_Name_behaviour_123.jpg or Species_Name_123.jpg
            # Find which behaviour is currently in the filename to replace it
            current_name = path.stem
            new_name = current_name
            found_existing_behaviour = False
            
            for b in BEHAVIOURS:
                if f"_{b}_" in current_name:
                    new_name = current_name.replace(f"_{b}_", f"_{best_behaviour}_")
                    found_existing_behaviour = True
                    break
                    
            if not found_existing_behaviour:
                # If no behaviour tag exists, insert it before the last underscore
                parts = current_name.rsplit('_', 1)
                if len(parts) == 2 and parts[1].isdigit():
                    new_name = f"{parts[0]}_{best_behaviour}_{parts[1]}"
                else:
                    new_name = f"{current_name}_{best_behaviour}"
                    
            if current_name != new_name:
                new_path = path.parent / f"{new_name}{path.suffix}"
                path.rename(new_path)
                renamed_count += 1
                
    print(f"\nSuccessfully relabeled {renamed_count} images based on CLIP visual features.")
    print("Ready to retrain PakshiBirdNet for improved behaviour accuracy!")

if __name__ == "__main__":
    relabel_dataset()
