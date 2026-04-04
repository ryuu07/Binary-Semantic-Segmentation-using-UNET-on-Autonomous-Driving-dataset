from pathlib import Path
import re

class DatasetPreparation():
    def __init__(self,images_path,masks_path):
        super().__init__()
        self.images_path = images_path
        self.masks_path = masks_path
    
    def normalize(self,text):
        return re.sub(r'[^a-zA-Z0-9]', '', text).lower()
    
    def get_valaid_pairs(self):
        img_base = Path(self.images_path)
        mask_base = Path(self.masks_path)

        valid_names= {f"{i}.png" for i in range(10)}
        exclude_dirs = {"CR", "SF", "tp", "clear"}

        image_lookup = {}
        for img_path in img_base.rglob("**/*.png"):
            if img_path.name.lower() in valid_names:
                weather = self.normalize(img_path.parts[-3])
                sequence = self.normalize(img_path.parts[-2])
                frame = img_path.name.lower()
                
                key = f"{weather}|{sequence}|{frame}"
                image_lookup[key] = img_path
        
        valid_pairs = []
        for mask_path in mask_base.rglob("**/*.png"):
            if mask_path.name.lower() not in valid_names:
                continue
            if any(part in exclude_dirs for part in mask_path.parts):
                continue
                
            weather = self.normalize(mask_path.parts[-3])
            sequence = self.normalize(mask_path.parts[-2])
            frame = mask_path.name.lower()
            
            mask_key = f"{weather}|{sequence}|{frame}"
            
            if mask_key in image_lookup:
                valid_pairs.append((str(image_lookup[mask_key]), str(mask_path)))
        
        
        return valid_pairs
        