import torch
from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image
import json
import os

class BrahmiClassifier:
    def __init__(self, model_path="models/vit_brahmi_classifier", labels_map_path="data/labels_map.json"):
        self.device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
 
        self.processor = ViTImageProcessor.from_pretrained(model_path)
        self.model = ViTForImageClassification.from_pretrained(model_path).to(self.device)
        self.model.eval()

        self.mapping = {}
        if os.path.exists(labels_map_path):
            with open(labels_map_path, "r", encoding="utf-8") as f:
                self.mapping = json.load(f)

    def predict_batch(self, image_crops):
        """
        Runs ViT classification across a batch of cropped glyph images.
        """
        predictions = []
        for crop in image_crops:
            pil_img = Image.fromarray(crop).convert("RGB")
            inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                pred_idx = outputs.logits.argmax(-1).item()
                label_key = str(pred_idx)
            
            pred_data = self.mapping.get(label_key, {"devanagari": "?", "iast": "?"})
            predictions.append(pred_data)
            
        return predictions