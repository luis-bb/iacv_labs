"""Batched DINOv2 facial-expression inference using the actual fine-tuned model.

The supplied fer_finetuned_infer.py is reused unchanged. A batch passes all
face crops through the DINOv2 encoder in a single forward call.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from fer_finetuned_infer import FineTunedFER


class ExpressionPredictor:
    def __init__(self, model_dir, device="auto"):
        self.model = FineTunedFER(model_dir, device=device)
        self.device = self.model.device
        self.classes = list(self.model.classes)

    def predict_batch(self, crops_bgr, top_k=3):
        """Returns a list of predictions for each input BGR face crop."""
        import torch

        if not crops_bgr:
            return []
        rgb_pil = [Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                   for crop in crops_bgr]
        with torch.inference_mode():
            inputs = self.model.processor(images=rgb_pil, return_tensors="pt")
            px = inputs["pixel_values"].to(self.model.device)
            cls = self.model.encoder(pixel_values=px).last_hidden_state[:, 0, :]
            probs = torch.softmax(self.model.head(cls).float(), dim=-1).cpu().numpy()
        k = max(1, min(int(top_k), len(self.classes)))
        output = []
        for row in probs:
            ids = np.argsort(row)[::-1][:k]
            output.append([
                {"expression": self.classes[int(i)], "probability": float(row[i])}
                for i in ids
            ])
        return output
