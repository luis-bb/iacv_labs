"""Geometria da cena. Todas as regiões são definidas no primeiro fotograma."""

from dataclasses import replace
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np


def transform(points, matrix):
    return np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]


def project(box, matrix):
    """Transformação de semelhança, da imagem para a referência (ou inversa)."""
    x, y = transform((box.cx, box.cy), matrix)
    a, b = matrix[:, 0]
    scale = math.hypot(a, b)
    return replace(box, cx=float(x), cy=float(y), w=box.w * scale, h=box.h * scale,
                   angle=(box.angle + math.atan2(b, a)) % math.pi)


class Scene:
    def __init__(self, path, frame):
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        self.config = config
        if list(frame.shape[1::-1]) != config["size"]:
            raise ValueError(f"Resolução incompatível com {path}. Verifica a cena e o recorte.")
        self.roi = np.array(config["roi"], np.float32)
        self.island = config["island"]
        self.gates = config["gates"]
        if len(self.roi) < 3 or cv.contourArea(self.roi) < 1:
            raise ValueError("A ROI deve ser um polígono com área positiva.")
        for gate in self.gates.values():
            for kind in ("entry", "exit"):
                if np.shape(gate[kind]) != (2, 2) or gate[kind][0] == gate[kind][1]:
                    raise ValueError("Cada linha precisa de dois pontos distintos.")
        self.matrix = np.eye(2, 3)
        self.failed = 0
        self.stabilize = config["stabilize"]
        if self.stabilize:
            self.scale = min(1., 800 / max(frame.shape[:2]))
            self.ref = self._gray(frame)
            self.points = cv.goodFeaturesToTrack(self.ref, 450, .009, 10)
            if self.points is None or len(self.points) < 20:
                raise ValueError("Faltam pontos de referência para estabilizar a cena.")

    def contains(self, box):
        x, y, r = self.island
        return (cv.pointPolygonTest(self.roi, (box.cx, box.cy), False) >= 0
                and math.hypot(box.cx - x, box.cy - y) > r)

    def _gray(self, frame):
        return cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), None,
                         fx=self.scale, fy=self.scale, interpolation=cv.INTER_AREA)

    def align(self, frame):
        """Lucas-Kanade direto contra o frame 0, sem acumular erros entre frames."""
        if not self.stabilize:
            return self.matrix
        now, status, error = cv.calcOpticalFlowPyrLK(
            self.ref, self._gray(frame), self.points, None, winSize=(23, 23), maxLevel=4)
        good = (status.ravel() > 0) & (error.ravel() < 30)
        if good.sum() >= 20:
            matrix, inliers = cv.estimateAffinePartial2D(
                now[good] / self.scale, self.points[good] / self.scale,
                method=cv.RANSAC, ransacReprojThreshold=3.0)
            if (matrix is not None and inliers.sum() >= max(18, good.sum() * .35)
                    and .85 < np.linalg.norm(matrix[:, 0]) < 1.15):
                self.matrix = matrix
                return matrix
        self.failed += 1
        return self.matrix
