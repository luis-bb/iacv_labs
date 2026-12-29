"""Validação das propostas por escala, aspeto e fundo temporal estabilizado."""
from dataclasses import replace
import math

import cv2 as cv
import numpy as np

from .detection import Detection
from .scene import project
from .tracking import rotated_iou


def background(video, matrices):
    """Mediana de até 31 imagens alinhadas. Evita assumir que o frame 0 está vazio."""
    if len(matrices) < 30:
        return None
    ids = set(np.linspace(0, len(matrices)-1, 31).round().astype(int))
    cap = cv.VideoCapture(str(video))
    samples = []
    try:
        for i, matrix in enumerate(matrices):
            if not cap.grab():
                raise OSError(f"Falha ao ler {video}, fotograma {i}")
            if i in ids:
                ok, frame = cap.retrieve()
                if not ok:
                    raise OSError(f"Falha a descodificar o fotograma {i}")
                samples.append(cv.warpAffine(frame, matrix, frame.shape[1::-1],
                                             borderMode=cv.BORDER_REPLICATE))
    finally:
        cap.release()
    stack = np.stack(samples)
    stack.partition(len(samples)//2, axis=0)
    return stack[len(samples)//2].copy()


def patch(frame, d):
    """Normaliza a caixa orientada para comparar a mesma região no fundo."""
    src = np.float32([[0, 15], [0, 0], [31, 0]])
    matrix = cv.getAffineTransform(src, d.corners()[:3])
    return cv.warpAffine(frame, matrix, (32, 16), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                         borderMode=cv.BORDER_REPLICATE)[2:-2, 4:-4]


def duplicate(a, b):
    # Uma segunda escala pode detetar só a cabine ou a traseira de um pesado.
    if math.hypot(a.cx-b.cx, a.cy-b.cy) > .65 * max(a.w, b.w):
        return False
    if rotated_iou(a, b) > .35:
        return True
    outer, inner = (a, b) if a.w > b.w else (b, a)
    if outer.w > 1.7 * inner.w and rotated_iou(a,b) > .12:
        return True
    return cv.pointPolygonTest(outer.corners(), (inner.cx, inner.cy), False) >= 0


def fuse(boxes):
    """Escolher uma única medição por veículo sem somar confianças."""
    result = []
    for d in sorted(boxes, key=lambda a: a.score, reverse=True):
        for i, kept in enumerate(result):
            if not duplicate(d, kept):
                continue
            if (d.origin != kept.origin and "foreground" not in (d.origin, kept.origin)
                    and rotated_iou(d, kept) > .50):
                result[i] = replace(kept, origin="both")
            break
        else:
            result.append(d)
    return result


def truck_boxes(frame, bg, length):
    """Propostas para veículos pesados de teto claro que o YOLO omitiu."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    ref = cv.cvtColor(bg, cv.COLOR_BGR2GRAY)
    brighter = cv.subtract(gray, ref)
    mask = ((brighter > 43) & (gray > 145)).astype(np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    side = int(.36 * length) | 1
    joined = cv.morphologyEx(mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (side, side)))
    candidates = []
    for contour in cv.findContours(joined, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        area = cv.contourArea(contour)
        if area < .42 * length ** 2:
            continue
        (x, y), (a, b), angle = cv.minAreaRect(contour)
        if b > a:
            a, b, angle = b, a, angle + 90
        if not (1.78*length < a < 4.8*length and .27*length < b < .97*length
                and a > 2.45*b and area > .27*a*b):
            continue
        candidates.append(Detection(x, y, a + .15*length, max(.54*length, b),
                                    math.radians(angle) % math.pi, min(.95, area/(a*b)),
                                    9, "large vehicle", "foreground"))
    return candidates


def shadow_like(pixels, road):
    """Uma sombra escurece a via de forma relativamente uniforme."""
    y = cv.cvtColor(pixels, cv.COLOR_BGR2GRAY).astype(np.int16)
    baseline = cv.cvtColor(road, cv.COLOR_BGR2GRAY)
    diff = y - baseline
    return (np.percentile(diff, 90) < -22 or
            (np.median(diff) < -32 and (np.std(y) < 18 or np.std(diff) < 21)))


def downstream(a, b, unit, length):
    """O centro de a fica na direção da sombra projetada por b?"""
    dx, dy = a.cx - b.cx, a.cy - b.cy
    ux, uy = unit
    return (.28 * length < ux * dx + uy * dy < 1.35 * length
            and abs(dx * uy - dy * ux) < .41 * length)


def refine(frame, matrix, bg, scene, boxes):
    cfg = scene.config
    length = cfg.get("car_length", 0)
    valid = []
    for d in boxes:
        ref = project(d, matrix)
        if not (scene.contains(ref) and ref.w >= cfg.get("min_length", 0)
                and ref.h >= cfg.get("min_width", 0)):
            continue
        if length and (ref.h < .26 * length or ref.w / ref.h > 8 or ref.h > 1.25 * length):
            continue
        valid.append(d)
    if bg is None:
        return fuse(valid)
    road = cv.warpAffine(bg, matrix, frame.shape[1::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                         borderMode=cv.BORDER_REPLICATE) if scene.stabilize else bg
    direction = cfg.get("shadow_direction")
    if direction:
        unit = np.array(direction, dtype=float) / math.hypot(*direction)
    selected, shadows = [], []
    for d in fuse(valid):
        pixels, base = patch(frame, d), patch(road, d)
        changed = np.max(cv.absdiff(pixels, base), axis=2) > 20
        if changed.mean() < .39 and d.score < .65 and np.median(base) > 68:
            continue
        if direction and d.w < 1.6*length and shadow_like(pixels, base):
            shadows.append(d)
        else:
            selected.append(d)
    if direction:
        # Começar pelo lado iluminado. Um carro escuro também projeta sombra.
        for s in sorted(shadows, key=lambda a: a.cx * unit[0] + a.cy * unit[1]):
            if not any(downstream(s, d, unit, length) and d.score + .10 >= s.score for d in selected):
                selected.append(s)
    if cfg.get("long_vehicles"):
        for t in truck_boxes(frame, road, length):
            if not scene.contains(project(t, matrix)):
                continue
            # Rejeitar componentes que fundem dois carros adjacentes.
            inside = [d for d in selected if duplicate(d, t)]
            if len(inside) >= 2 or any(d.w > .85*t.w and d.score >= .35 for d in inside):
                continue
            selected = [d for d in selected if d not in inside]
            selected.append(t)
    return selected


def remove_shadow_tracks(tracks, direction, length):
    """Descartar uma trajetória fraca que acompanha outra na direção da sombra.

    Contam também as posições interpoladas, para uma lacuna não esconder a
    relação espacial. A proximidade, por si só, não exclui filas de trânsito.
    """
    if not direction or not length:
        return tracks
    unit = np.asarray(direction, dtype=float) / math.hypot(*direction)
    timeline = {}
    for track in tracks:
        for sample in track.samples:
            timeline.setdefault(sample.frame, []).append(sample.box)
    kept = []
    for track in tracks:
        matches = 0
        for s in track.samples:
            if any(d.score > s.box.score + .12 and downstream(s.box, d, unit, length)
                   for d in timeline[s.frame]):
                matches += 1
        if matches / len(track.samples) < .55:
            kept.append(track)
    return kept
