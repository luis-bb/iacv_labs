"""MOT por movimento e geometria, com associação em dois níveis de confiança."""

from dataclasses import dataclass, replace
import math

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from .detection import Detection


def rotated_iou(a: Detection, b: Detection):
    _, polygon = cv.rotatedRectangleIntersection(a.rect(), b.rect())
    area = abs(cv.contourArea(polygon)) if polygon is not None else 0.
    return area / max(1e-8, a.w * a.h + b.w * b.h - area)


def color(frame, box):
    # Cor mediana no centro da carroçaria, sem os cantos exteriores da caixa.
    x, y = round(box.cx), round(box.cy)
    r = max(1, round(box.h * .24))
    patch = frame[max(0, y-r):y+r+1, max(0, x-r):x+r+1]
    return np.median(patch.reshape(-1, 3), axis=0) if patch.size else np.zeros(3)


@dataclass
class Sample:
    frame: int
    box: Detection  # no referencial da cena
    observed: bool = True


class Track:
    """Estado [x, y, vx, vy], em píxeis e píxeis por frame."""

    F = np.eye(4)
    F[0, 2] = F[1, 3] = 1.
    G = np.vstack((.5 * np.eye(2), np.eye(2)))

    def __init__(self, track_id, index, box, appearance):
        self.id = track_id
        self.x = np.array([box.cx, box.cy, 0., 0.])
        self.P = np.diag([.04, .04, .20, .20]) ** 2 * box.w ** 2
        self.samples = [Sample(index, box)]
        self.appearance = appearance
        self.hits = 1
        self.flow = []

    @property
    def last(self):
        return self.samples[-1]

    def reliable(self, fps, n_frames):
        """Rejeitar reflexos e marcas rodoviárias breves, sem excluir filas persistentes."""
        if self.hits >= min(round(.6 * fps), n_frames) and self.hits >= min(6, n_frames):
            return True
        obs = [s.box for s in self.samples if s.observed]
        span = np.linalg.norm(np.ptp([(b.cx, b.cy) for b in obs], axis=0))
        length = np.median([b.w for b in obs])
        # Veículos já a sair no início do vídeo ou a entrar mesmo no fim.
        if (self.samples[0].frame == 0 or self.last.frame == n_frames - 1) and self.hits >= 2:
            if all(b.score >= .55 for b in obs[:2]) and span >= .10 * length:
                return True
        return self.hits >= min(6, n_frames) and span >= .5 * length

    def predict(self):
        self.x = self.F @ self.x
        noise = (.014 * self.last.box.w) ** 2
        self.P = self.F @ self.P @ self.F.T + noise * self.G @ self.G.T

    def follow(self, index, motion):
        # As previsões ficam pendentes. Só se exportam se o ID voltar a ser observado.
        if self.hits < 6 or self.last.frame + len(self.flow) + 1 != index:
            return
        prev = self.flow[-1] if self.flow else self.last.box
        new = motion.advance(prev, self.x[:2])
        if new is not None:
            self.flow.append(new)
            velocity = np.array([new.cx-prev.cx, new.cy-prev.cy])
            self.x[:2] = [new.cx, new.cy]
            self.x[2:] = .35*self.x[2:] + .65*velocity

    def cost(self, index, box, appearance):
        prev = self.flow[-1] if self.flow else self.last.box
        length = max(prev.w, box.w)
        gap = index - self.last.frame - 1 - len(self.flow)
        dist = math.hypot(box.cx - self.x[0], box.cy - self.x[1]) / length
        ratio = max(prev.w / box.w, box.w / prev.w)
        radius = min(1.35, .50 + gap * .085)
        if dist > radius or ratio > 2.2:
            return 1e4
        predicted = replace(prev, cx=float(self.x[0]), cy=float(self.x[1]))
        overlap = rotated_iou(predicted, box)
        tone = min(1., np.linalg.norm(self.appearance - appearance) / 210.)
        return (.45 * dist / radius + .32 * (1. - overlap) + .13 * tone
                + .06 * (ratio - 1.) + .04 * abs(math.sin(prev.angle - box.angle))
                + min(.10, gap * .012))

    def update(self, index, box, appearance):
        # H = [I 0]. O ruído da medição acompanha a escala do veículo.
        S = self.P[:2, :2] + np.eye(2) * (.038 * box.w) ** 2
        K = np.linalg.solve(S, self.P[:2, :]).T
        self.x += K @ (np.array([box.cx, box.cy]) - self.x[:2])
        self.P -= K @ self.P[:2, :]
        self.appearance = .8 * self.appearance + .2 * appearance
        start = self.last
        a = start.box
        # Só interpolar lacunas fechadas por uma observação posterior.
        delta = (box.angle - a.angle + math.pi / 2) % math.pi - math.pi / 2
        for k in range(start.frame + 1, index):
            t = (k - start.frame) / (index - start.frame)
            mid = replace(a, cx=a.cx+t*(box.cx-a.cx), cy=a.cy+t*(box.cy-a.cy),
                          w=a.w+t*(box.w-a.w), h=a.h+t*(box.h-a.h),
                          angle=(a.angle+t*delta) % math.pi, score=0.)
            j = k - start.frame - 1
            if j < len(self.flow):
                flow = self.flow[j]
                mid = replace(mid, cx=flow.cx, cy=flow.cy, angle=flow.angle, origin="flow")
            else:
                mid = replace(mid, origin="interpolated")
            self.samples.append(Sample(k, mid, False))
        self.flow.clear()
        self.samples.append(Sample(index, box))
        self.hits += 1


def assign(tracks, candidates, index, limit):
    """Emparelhamento um-para-um. Inviáveis são excluídos antes da otimização."""
    if not tracks or not candidates:
        return [], tracks, candidates
    costs = np.array([[t.cost(index, *item) for item in candidates] for t in tracks])
    costs[costs > limit] = 1e4
    rows, cols = linear_sum_assignment(costs)
    pairs = [(i, j) for i, j in zip(rows, cols) if costs[i, j] <= limit]
    used_rows = {i for i, _ in pairs}
    used_cols = {j for _, j in pairs}
    return ([(tracks[i], candidates[j]) for i, j in pairs],
            [t for i, t in enumerate(tracks) if i not in used_rows],
            [c for j, c in enumerate(candidates) if j not in used_cols])


def reconnect(tracks, max_gap, contains):
    """Juntar fragmentos só com uma continuação inequívoca nos dois sentidos."""
    def xy(s):
        return np.array([s.box.cx, s.box.cy])

    def bridge(a, b):
        left, right = a.samples[-1], b.samples[0]
        dt = right.frame - left.frame
        if not 2 <= dt <= max_gap+1 or min(a.hits, b.hits) < 7:
            return None
        l, r = left.box, right.box
        if max(l.w/r.w, r.w/l.w, l.h/r.h, r.h/l.h) > 1.4:
            return None
        start, end = xy(left), xy(right)
        v = (start - xy(a.samples[-7])) / 6
        w = (xy(b.samples[6]) - end) / 6
        speed = np.linalg.norm(v) * np.linalg.norm(w)
        if speed < 1 or v @ w < .6 * speed:
            return None
        if np.linalg.norm(start + dt*(v+w)/2 - end) > .4 * min(l.w, r.w):
            return None
        # Interpolação cúbica de Hermite para admitir curvas suaves.
        arc = (r.angle-l.angle+math.pi/2) % math.pi - math.pi/2
        samples = []
        for i in range(1, dt):
            t = i/dt
            p = (start + (3*t**2-2*t**3)*(end-start)
                 + dt*t*(1-t)*((1-t)*v-t*w))
            d = replace(l, cx=float(p[0]), cy=float(p[1]), w=l.w+t*(r.w-l.w),
                        h=l.h+t*(r.h-l.h), angle=(l.angle+t*arc) % math.pi,
                        score=0., origin="interpolated")
            if not contains(d):
                return None
            samples.append(Sample(left.frame + i, d, False))
        return samples

    ordered = sorted(tracks, key=lambda a: a.samples[0].frame)
    links, incoming = {}, {}
    for a in ordered:
        for b in ordered:
            if b.samples[0].frame > a.last.frame + max_gap + 1:
                break
            gap = bridge(a, b)
            if gap:
                links.setdefault(a, []).append((b, gap))
                incoming[b] = incoming.get(b, 0) + 1
    joined = set()
    for a in reversed(ordered):
        if len(links.get(a, [])) == 1:
            b, gap = links[a][0]
            if incoming[b] == 1:
                a.samples.extend(gap)
                a.samples.extend(b.samples)
                a.hits += b.hits
                joined.add(b)
    return [t for t in tracks if t not in joined]


class Tracker:
    def __init__(self, fps, high=.30, max_gap_s=.5):
        self.high = high
        self.max_gap = round(fps * max_gap_s)
        self.active = []
        self.confirmed = []
        self.next_id = 1

    def alive(self, track, index):
        gap = index - track.last.frame - 1
        if track.hits < 2:
            return gap <= min(1, self.max_gap)
        if gap <= self.max_gap:
            return True
        return gap <= 1.5 * self.max_gap and len(track.flow) == gap

    def step(self, index, candidates, motion=None):
        strong, weak = [], []
        for candidate in candidates:
            box = candidate[0]
            supported = box.origin == "both" and box.score >= .5 * self.high
            (strong if box.score >= self.high or supported else weak).append(candidate)
        self.active = [t for t in self.active if self.alive(t, index)]
        for t in self.active:
            t.predict()
        pairs, missing, new = assign(self.active, strong, index, .79)
        recovered, lost, _ = assign(missing, weak, index, .68)
        if motion is not None:
            for t in lost:
                t.follow(index, motion)
        for t, item in pairs + recovered:
            t.update(index, *item)
            if t.hits == 2:
                self.confirmed.append(t)
        for item in new:
            self.active.append(Track(self.next_id, index, *item))
            self.next_id += 1
