"""Fine-tuning parcial de YOLO11s-OBB com caixas horizontais. Correr na raiz."""

import copy
import csv
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

os.environ.update(
    YOLO_CONFIG_DIR=str(Path(".ultralytics").resolve()),
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
)
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

torch.manual_seed(427)
torch.set_num_threads(5)
cv.setNumThreads(2)
D = Path("data/study")
OUT = Path("results/finetune")
BASE = Path("models/yolo11s-obb.pt")


def records():
    return json.loads((D / "samples.json").read_text(encoding="utf-8"))


def image(r):
    frame = cv.imread(str(D / r["split"] / r["name"]))
    if frame is None:
        raise OSError(r["name"])
    return frame


def ious(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    wh = np.maximum(0, np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2]))
    inter = wh.prod(2)
    return inter / np.maximum(
        (a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1) - inter, 1.0e-6
    )


def inputs(r, size):
    im = image(r)
    h, w = im.shape[:2]
    ratio = size / max(h, w)
    x = LetterBox((size, size), auto=True, stride=32)(image=im)
    dy, dx = [round((a - round(b * ratio)) / 2 - 0.1) for a, b in zip(x.shape[:2], (h, w))]
    gt = np.asarray(r["boxes"], np.float32).reshape(-1, 4) * ratio + [dx, dy, dx, dy]
    return torch.from_numpy(x[:, :, ::-1].copy()).permute(2, 0, 1).float().unsqueeze(0) / 255, gt


def assign(pred, gt):
    # Projeção horizontal de cada OBB, sem inventar ângulos de referência.
    c = pred[:, :2]
    wh = pred[:, 2:4]
    theta = pred[:, -1:]
    extent = (abs(np.cos(theta)) * wh + abs(np.sin(theta)) * wh[:, ::-1]) / 2
    boxes = np.hstack([c - extent, c + extent])
    score = pred[:, 13:15].max(1)
    candidates = np.where(score > 0.002)[0]
    ov = ious(boxes[candidates], gt)
    best = ov.max(1, initial=0)
    # Exemplos positivos com boa localização e negativos difíceis.
    keep = (best >= 0.5) | (best <= 0.25)
    return candidates[keep], best[keep].astype("float32")


def cache(net):
    # Só as duas linhas finais da convolução 1x1 em cada escala mudam.
    # As ativações antes dessas convoluções são constantes em todas as épocas.
    heads = net.model[-1].cv3
    feats = []
    hooks = [
        s[-1].register_forward_pre_hook(lambda module, x: feats.append(x[0].detach()))
        for s in heads
    ]
    bank = {}
    for step, r in enumerate(records()):
        if r["split"] not in ["ra_train", "b3d_train", "ra_val", "b3d_val"]:
            continue
        feats.clear()
        size = 960 if r["split"].startswith("ra") else 640
        x, gt = inputs(r, size)
        with torch.no_grad():
            pred = net(x)[0][0].T.numpy()
        idx, iou = assign(pred, gt)
        start = 0
        for level, f in enumerate(feats):
            values = f[0].flatten(1).T
            select = (idx >= start) & (idx < start + len(values))
            if select.any():
                xx = values[idx[select] - start].clone()
                layer = heads[level][-1]
                logits = F.linear(xx, layer.weight[9:11, :, 0, 0], layer.bias[9:11])
                assert np.allclose(logits.sigmoid().numpy(), pred[idx[select], 13:15], atol=2e-5)
                bank.setdefault((r["split"], level), []).append((xx, torch.tensor(iou[select])))
            start += len(values)
        assert start == len(pred)
        if step % 50 == 0:
            print("features", step, flush=True)
    for h in hooks:
        h.remove()
    return {k: tuple(torch.cat(a) for a in zip(*v)) for k, v in bank.items()}


def loss(layer, batch, ref):
    # Supervisão unificada da categoria veículo. A classe DOTA dominante recebe
    # o gradiente. A penalização conserva a escala dos logits originais.
    x, iou = batch

    def linear(m):
        return F.linear(x, m.weight[9:11, :, 0, 0], m.bias[9:11])

    anchor = linear(ref)
    z = linear(layer)
    score = z.max(1).values
    positive = iou >= 0.5
    target = torch.where(positive, iou.clamp(0.55, 0.93), 0.0)
    error = F.binary_cross_entropy_with_logits(score, target, reduction="none")
    return (error + 0.20 * (z - anchor).square().mean(1)).mean()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    y = YOLO(str(BASE))
    net = y.model.eval().requires_grad_(False)
    head = net.model[-1].cv3
    assert [net.names[i] for i in [9, 10]] == ["large vehicle", "small vehicle"]
    bank = cache(net)
    for key, (x, gt) in bank.items():
        print(key, len(x), int((gt >= 0.5).sum()), flush=True)
    history = []
    for tag, sources in [("ra", ["ra_train"]), ("mix", ["ra_train", "b3d_train"])]:
        adapted = copy.deepcopy(net)
        layers = [s[-1] for s in adapted.model[-1].cv3]
        for m in layers:
            m.requires_grad_(True)
        opt = torch.optim.Adam([p for m in layers for p in m.parameters()], lr=0.003)

        def objective(src):
            return sum(
                loss(m, bank[src, i], head[i][-1]) * len(bank[src, i][0])
                for i, m in enumerate(layers)
                if (src, i) in bank
            ) / sum(len(b[0]) for (s, _), b in bank.items() if src == s)

        best = float("inf")
        for epoch in range(41):
            opt.zero_grad()
            train = sum(objective(s) for s in sources) / len(sources)
            with torch.no_grad():
                rv, bv = float(objective("ra_val")), float(objective("b3d_val"))
                val = 0.5 * (rv + bv)
                history.append((tag, epoch, float(train), rv, bv, val))
                if epoch > 0 and val < best:
                    best = val
                    chosen = epoch
                    state = [copy.deepcopy(m.state_dict()) for m in layers]
            if epoch < 40:
                train.backward()
                opt.step()
        for m, sd in zip(layers, state):
            m.load_state_dict(sd)
        for i, m in enumerate(layers):
            for name in ["weight", "bias"]:
                a, b = getattr(head[i][-1], name), getattr(m, name)
                assert torch.equal(a[:9], b[:9]) and torch.equal(a[11:], b[11:])
        print(tag, chosen, best, flush=True)
        ckpt = {
            k: v
            for k, v in y.ckpt.items()
            if k not in ("model", "train_results", "train_metrics", "ema", "optimizer")
        }
        ckpt["model"] = adapted.eval().requires_grad_(False).half()
        ckpt["adaptation"] = dict(data=sources, seed=427, epoch=chosen, validation=best)
        ckpt["train_args"] = dict(ckpt["train_args"], data="+".join(sources), task="obb")
        path = Path(f"models/yolo11s-obb-{tag}.pt")
        torch.save(ckpt, path)
        assert YOLO(str(path)).task == "obb"
    with open(OUT / "loss.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [["variant", "epoch", "train", "ra_val", "b3d_val", "val"], *history]
        )


if __name__ == "__main__":
    run()
