"""Fluxo ótico local para orientar o Kalman quando falta uma deteção."""
import math
import cv2 as cv
import numpy as np
from .scene import project


class Motion:
    def __init__(self):
        self.current = None
        self.matrix = None

    def begin(self, frame, matrix):
        self.previous = self.current
        self.inverse = cv.invertAffineTransform(self.matrix) if self.matrix is not None else None
        self.current = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        self.matrix = matrix

    def advance(self, box, predicted):
        if self.previous is None:
            return None
        old = project(box, self.inverse)
        # Trabalhar na vizinhança da caixa, preservando a resolução dos veículos pequenos.
        radius = int(old.w * 1.2 + 20)
        x, y = round(old.cx), round(old.cy)
        x0, y0 = max(x-radius, 0), max(y-radius, 0)
        roi = np.s_[y0:y+radius, x0:x+radius]
        before, after = self.previous[roi], self.current[roi]
        mask = np.zeros_like(before)
        corners = old.corners()
        inner = .82 * (corners - [old.cx, old.cy]) + [old.cx-x0, old.cy-y0]
        cv.fillConvexPoly(mask, np.rint(inner).astype(np.int32), 255)
        p = cv.goodFeaturesToTrack(before, 35, .01, 3, mask=mask)
        if p is None or len(p) < 5:
            return None
        params = dict(winSize=(15, 15), maxLevel=2)
        q, ok, err = cv.calcOpticalFlowPyrLK(before, after, p, None, **params)
        back, back_ok, _ = cv.calcOpticalFlowPyrLK(after, before, q, None, **params)
        valid = ((ok > 0) & (back_ok > 0) & (err < 28)
                 & (np.linalg.norm(back-p, axis=2) < 1.25)).ravel()
        if valid.sum() < max(4, .45 * len(p)):
            return None
        matrix, inliers = cv.estimateAffinePartial2D(
            p[valid], q[valid], method=cv.RANSAC, ransacReprojThreshold=1.8)
        if (matrix is None or inliers.sum() < max(4, .6*valid.sum())
                or not .9 < np.linalg.norm(matrix[:, 0]) < 1.1):
            return None
        matrix[:, 2] += [x0, y0] - matrix[:, :2] @ [x0, y0]
        new = project(project(old, matrix), self.matrix)
        if (math.hypot(new.cx-predicted[0], new.cy-predicted[1]) > .28 * box.w
                or math.hypot(new.cx-box.cx, new.cy-box.cy) > .65 * box.w):
            return None
        return new
