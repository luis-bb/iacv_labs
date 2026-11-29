"""Local age + dataset-defined gender inference from the user's UTKFace ResNet18 checkpoint.

A single shared ResNet18 backbone produces two useful outputs (age regression,
UTKFace gender-label logits). The saved model also has age-decade and race
heads, but the live application intentionally does not display race.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from PIL import Image

from models_cnn import MainModel


class AgeGenderPredictor:
    def __init__(self, checkpoint, device="auto"):
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access it")
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Age/gender checkpoint missing: {path}")
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(obj, dict) or "model_state_dict" not in obj:
            raise ValueError("Expected a checkpoint with model_state_dict; use resnet18_lr3e4.pt")
        backbone = obj.get("backbone")
        if backbone != "resnet18":
            raise ValueError(f"This checkpoint uses {backbone!r}, not ResNet18; refusing mismatched architecture")
        self.model = MainModel("resnet18", pretrained=False)
        self.model.load_state_dict(obj["model_state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.preprocess = self.model.preprocess
        self.gender_labels = ("male", "female")  # UTKFace annotation, NOT personal identity
        self.checkpoint = path

    @torch.inference_mode()
    def predict_batch(self, pil_faces: list[Image.Image]) -> list[dict]:
        if not pil_faces:
            return []
        inputs = torch.stack([self.preprocess(im.convert("RGB")) for im in pil_faces]).to(self.device)
        outputs = self.model(inputs)
        ages = outputs["age_reg"].float().cpu().numpy()
        gender_prob = torch.softmax(outputs["gender"].float(), dim=-1).cpu().numpy()
        age_bin_prob = torch.softmax(outputs["age_class"].float(), dim=-1).cpu().numpy()
        result = []
        for age, probs, b_probs in zip(ages, gender_prob, age_bin_prob):
            g = int(np.argmax(probs))
            age_years = float(np.clip(age, 0, 119))
            decade = int(np.argmax(b_probs))
            result.append({
                "age_years": age_years,
                "age_range": f"{decade*10}-{decade*10+9}",
                "age_decade_confidence": float(b_probs[decade]),
                "gender_label": self.gender_labels[g],
                "gender_confidence": float(probs[g]),
            })
        return result
