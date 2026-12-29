"""Sobreposições em coordenadas da imagem original."""

from collections import defaultdict, deque
from contextlib import contextmanager

import cv2 as cv
import imageio_ffmpeg
import numpy as np

from .scene import project, transform


INK = (31, 24, 15)
WHITE = (244, 246, 245)
ENTRY, EXIT = (144, 240, 56), (46, 156, 255)
PALETTE = [(0, 224, 255), (255, 164, 90), (135, 245, 76), (207, 123, 255),
           (220, 247, 66), (41, 143, 254), (248, 135, 166), (98, 212, 255)]
AA = cv.LINE_AA


def points(arr):
    return np.rint(arr).astype(np.int32)


def label(frame, text, xy, color=WHITE, scale=.52):
    w, h = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, scale, 1)[0]
    x = max(0, min(int(xy[0]), frame.shape[1] - w - 12))
    y = max(h + 9, min(int(xy[1]), frame.shape[0] - 6))
    cv.rectangle(frame, (x, y-h-8), (x+w+11, y+5), INK, -1)
    cv.putText(frame, text, (x+5, y-1), cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, AA)


def scene_image(frame, scene):
    view = frame.copy()
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv.fillPoly(mask, [points(scene.roi)], 255)
    x, y, radius = scene.island
    cv.circle(mask, (x, y), radius, 0, -1)
    view[mask == 0] = view[mask == 0] * .46
    cv.polylines(view, [points(scene.roi)], True, WHITE, 2, AA)
    cv.circle(view, (x, y), radius, WHITE, 2, AA)
    for name, lanes in scene.gates.items():
        for k, color, prefix in [("entry", ENTRY, "IN"), ("exit", EXIT, "OUT")]:
            a, b = lanes[k]
            cv.line(view, a, b, INK, 8, AA)
            cv.line(view, a, b, color, 4, AA)
            for tip in (a, b):
                cv.circle(view, tip, 5, color, -1, AA)
            cx, cy = np.mean([a, b], axis=0)
            label(view, f"{name} {prefix}", (cx-31, cy-12), color)
    label(view, "ENTRADA", (x-42, y-5), ENTRY)
    label(view, "SAIDA", (x-30, y+23), EXIT)
    return view


def header(frame, name, i, fps):
    scale = .58 if frame.shape[0] < 1600 else .8
    label(frame, f"{name}   /   {i:04d}   {i/fps:05.2f} s", (13, 37), WHITE, scale)


def draw_detections(frame, detections, index, fps, high):
    header(frame, "YOLO", index, fps)
    for d in detections:
        box = points(d.corners())
        col = (99, 242, 255) if d.score >= high else (130, 170, 198)
        cv.polylines(frame, [box], True, col, 2, AA)
        label(frame, "FG" if d.origin == "foreground" else f"{d.score:.2f}", (d.cx-20, box[:, 1].min()-5), col, .46)
    return frame


def timeline(tracks):
    rows = defaultdict(list)
    for track in tracks:
        for sample in track.samples:
            rows[sample.frame].append((track.id, sample))
    return rows


class Trails:
    def __init__(self, fps):
        self.fps = fps
        self.history = defaultdict(lambda: deque(maxlen=round(2.5 * fps)))

    def draw(self, frame, rows, inverse, index):
        header(frame, "MOT", index, self.fps)
        for tid, sample in rows:
            hist = self.history[tid]
            hist.append([sample.box.cx, sample.box.cy])
            trail = points(transform(hist, inverse))
            col = PALETTE[(tid-1) % len(PALETTE)]
            cv.polylines(frame, [trail], False, INK, 4, AA)
            cv.polylines(frame, [trail], False, col, 2, AA)
        for tid, sample in rows:
            col = PALETTE[(tid-1) % len(PALETTE)]
            d = project(sample.box, inverse)
            box = points(d.corners())
            cv.polylines(frame, [box], True, INK, 4, AA)
            cv.polylines(frame, [box], True, col, 2 if sample.observed else 1, AA)
            tag = f"#{tid}" + ("" if sample.observed else " ~")
            label(frame, tag, (d.cx-17, box[:, 1].min()-5), col, .55)
        return frame


def map_tracks(frame, tracks):
    canvas = (frame * .45).astype(np.uint8)
    for t in tracks:
        path = points([[s.box.cx, s.box.cy] for s in t.samples])
        col = PALETTE[(t.id-1) % len(PALETTE)]
        cv.polylines(canvas, [path], False, col, 2, AA)
        cv.circle(canvas, path[0], 4, WHITE, -1, AA)
        if len(path) > 4:
            cv.arrowedLine(canvas, path[max(-len(path), -4)], path[-1], col, 2, AA, tipLength=.30)
    label(canvas, "TRAJETORIAS   /   referencia 0", (13, 37))
    return canvas


@contextmanager
def encoder(path, size, fps):
    writer = imageio_ffmpeg.write_frames(
        str(path), size, fps=fps, pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
        codec="libx264", quality=None, macro_block_size=1, ffmpeg_log_level="error",
        output_params=["-preset", "veryfast", "-crf", "19", "-threads", "3", "-movflags", "+faststart"])
    writer.send(None)
    try:
        yield writer
    finally:
        writer.close()
    check = cv.VideoCapture(str(path))
    try:
        if not check.isOpened() or not check.read()[0]:
            raise OSError(f"Falha ao criar o vídeo {path}")
    finally:
        check.release()
