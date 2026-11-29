#!/usr/bin/env python3
"""Predict an OBSERVABLE facial-expression label on a cropped face using a fine-tuned DINOv2 model.

Usage:
  python fer_finetuned_infer.py --model-dir finetuned_fer --image face_crop.jpg

This does not find faces: pass a cropped/aligned face from your SCRFD pipeline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn


class ExpressionHead(nn.Module):
    def __init__(self, embedding_dim, hidden=256, dropout=0.25):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(embedding_dim),
                                    nn.Linear(embedding_dim, hidden), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(hidden, 7))

    def forward(self, cls_token):
        return self.layers(cls_token)


class FineTunedFER:
    def __init__(self, model_dir, device="auto"):
        from transformers import AutoImageProcessor, AutoModel
        root = Path(model_dir)
        info = json.loads((root / "model_info.json").read_text(encoding="utf-8"))
        self.classes = info["classes"]
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("GPU CUDA indisponível neste computador")
        self.processor = AutoImageProcessor.from_pretrained(root / "processor", local_files_only=True)
        self.encoder = AutoModel.from_pretrained(root / "encoder", local_files_only=True).to(self.device).eval()
        self.head = ExpressionHead(self.encoder.config.hidden_size,
                                   info["head_hidden"], info["head_dropout"])
        self.head.load_state_dict(torch.load(root / "head.pt", map_location="cpu", weights_only=True))
        self.head = self.head.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, pil_face, top_k=3):
        """pil_face must be a cropped (ideally aligned) PIL RGB face, NOT a full frame."""
        pil_face = ImageOps.exif_transpose(pil_face).convert("RGB")
        pixels = self.processor(images=pil_face, return_tensors="pt")["pixel_values"].to(self.device)
        cls = self.encoder(pixel_values=pixels).last_hidden_state[:, 0, :]
        scores = torch.softmax(self.head(cls).float(), dim=-1)[0].cpu().numpy()
        order = scores.argsort()[::-1][:top_k]
        return [{"expression": self.classes[int(i)], "probability": float(scores[i])} for i in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="finetuned_fer")
    parser.add_argument("--image", required=True, help="Imagem de rosto recortado/alinhado")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    recognizer = FineTunedFER(args.model_dir, args.device)
    with Image.open(args.image) as image:
        results = recognizer.predict(image, args.top_k)
    for result in results:
        print(f"{result['expression']}: {result['probability']:.2%}")


if __name__ == "__main__":
    main()
