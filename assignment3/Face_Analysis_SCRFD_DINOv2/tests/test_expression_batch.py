"""Validate the DINOv2 multi-face batch adapter without HF downloads."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import expression_dinov2


class FakeProcessor:
    def __call__(self, images, return_tensors):
        assert return_tensors == 'pt'
        return {'pixel_values': torch.zeros((len(images),3,224,224))}


class FakeEncoder:
    def __call__(self, pixel_values):
        n = len(pixel_values)
        return SimpleNamespace(last_hidden_state=torch.ones((n,1,384)))


class FakeHead:
    def __call__(self, cls):
        x=torch.zeros((len(cls),7))
        x[:,1]=4.0
        return x


class FakeFineTunedFER:
    def __init__(self, model_dir, device):
        self.device='cpu'
        self.classes=['neutral','happy','sad','surprise','fear','disgust','angry']
        self.processor=FakeProcessor()
        self.encoder=FakeEncoder()
        self.head=FakeHead()


def test_predict_batch_two_faces(monkeypatch):
    monkeypatch.setattr(expression_dinov2,'FineTunedFER',FakeFineTunedFER)
    net=expression_dinov2.ExpressionPredictor('dummy',device='cpu')
    crops=[np.zeros((112,112,3),np.uint8),np.ones((112,112,3),np.uint8)]
    results=net.predict_batch(crops,top_k=3)
    assert len(results)==2 and len(results[0])==3
    assert results[0][0]['expression']=='happy'
    assert results[1][0]['probability'] > .8
    assert results[0][0]['probability'] < 1
    assert net.predict_batch([])==[]
