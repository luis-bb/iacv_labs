"""Métricas de referência iguais às da avaliação inicial."""

import csv
import math
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from roundabout.detection import Detection
from roundabout.tracking import rotated_iou


def envelope(d):
    x, y = np.ptp(d.corners(), axis=0)
    return Detection(d.cx, d.cy, float(x), float(y), 0.0, d.score, d.class_id, d.label)


def match(gt, pred, oriented=False):
    a, b = (gt, pred) if oriented else (list(map(envelope, gt)), list(map(envelope, pred)))
    ious = np.array([[rotated_iou(x, y) for y in b] for x in a]).reshape(len(a), len(b))
    # Maximizar primeiro o número de pares válidos, depois a soma das IoUs.
    valid = ious >= 0.5
    i, j = linear_sum_assignment(np.where(valid, 1 + ious / (len(a) + 1), 0), maximize=True)
    pairs = [(r, c) for r, c in zip(i, j) if valid[r, c]]
    tp = len(pairs)
    errors = [math.hypot(a[r].cx - b[c].cx, a[r].cy - b[c].cy) for r, c in pairs]
    return np.array([tp, len(b) - tp, len(a) - tp, sum(errors)]), pairs


def read_labels(path):
    labels = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8") as file:
        for r in csv.DictReader(file):
            labels[r["video"]][int(r["frame"])].append(
                Detection(
                    *[float(r[k]) for k in ("cx", "cy", "w", "h")],
                    math.radians(float(r["angle_deg"])),
                    1.0,
                    -1,
                    "vehicle",
                )
            )
    return labels
