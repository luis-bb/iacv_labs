"""Interface comum para modelos YOLO de deteção e de caixas orientadas."""

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Detection:
    cx: float
    cy: float
    w: float
    h: float
    angle: float  # radianos no sentido horário na imagem, módulo pi
    score: float
    class_id: int
    label: str
    origin: str = "yolo"

    def rect(self):
        return ((self.cx, self.cy), (self.w, self.h), math.degrees(self.angle))

    def corners(self):
        return cv.boxPoints(self.rect())


class Detector:
    def __init__(self, weights, size=1024, device=None, low=0.10):
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / ".ultralytics"))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        from ultralytics import YOLO
        import torch

        if not Path(weights).is_file():
            raise FileNotFoundError(f"Modelo em falta em {weights}. Verifica a pasta models.")
        self.device = device or ("0" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(min(6, torch.get_num_threads()))
        self.model = YOLO(str(weights))
        self.obb = self.model.task == "obb"
        if self.model.task not in ("obb", "detect"):
            raise ValueError("É necessário um modelo YOLO de deteção ou OBB.")
        labels = {"small-vehicle", "large-vehicle", "car", "bus", "truck", "van", "motorcycle"}
        self.classes = [i for i, name in self.model.names.items() if name.replace(" ", "-") in labels]
        if not self.classes:
            raise ValueError(f"O modelo não contém classes de veículos conhecidas: {self.model.names}")
        self.size, self.low = size, low

    def __call__(self, frame):
        result = self.model.predict(frame, imgsz=self.size, device=self.device, conf=self.low,
                                    classes=self.classes, agnostic_nms=True, iou=0.5,
                                    rect=True, verbose=False)[0]
        boxes = (result.obb if self.obb else result.boxes).cpu().numpy()
        coords = boxes.xywhr if self.obb else boxes.xywh
        detections = []
        for box, score, cls in zip(coords, boxes.conf, boxes.cls):
            x, y, w, h = map(float, box[:4])
            a = float(box[4]) if self.obb else 0.
            # Eixo longo primeiro. A orientação não indica o sentido de circulação.
            if h > w:
                w, h, a = h, w, a + math.pi / 2
            if h > 0:
                detections.append(Detection(x, y, w, h, a % math.pi, float(score),
                                            int(cls), result.names[int(cls)]))
        return detections


def detect_video(video: Path, folder: Path, detector: Detector, limit=None, gamma=1.):
    """JSONL inclui frames vazios. Permite repetir o MOT sem nova inferência."""
    cap = cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Falha ao abrir {video}")
    fps = cap.get(cv.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("FPS inválido")
    total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    lut = np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "detections.jsonl.part"
    start = time.perf_counter()
    n = 0
    try:
        with tmp.open("w", encoding="utf-8") as out:
            while limit is None or n < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                if gamma != 1.:
                    frame = cv.LUT(frame, lut)
                rows = [asdict(d) for d in detector(frame)]
                out.write(json.dumps(dict(frame=n, time_s=n / fps, detections=rows)) + "\n")
                n += 1
                if n == 1 or n % 50 == 0:
                    print(f"{video.name}: {n}/{total} ({n/(time.perf_counter()-start):.2f} fps)", flush=True)
                if n == 1:
                    height, width = frame.shape[:2]
    finally:
        cap.release()
    if not n:
        raise ValueError(f"Sem frames válidos em {video}")
    elapsed = time.perf_counter() - start
    info = dict(video=video.name, width=width, height=height, fps=fps, frames=n,
                reported_frames=total, duration_s=n / fps, weights=Path(detector.model.ckpt_path).name,
                size=detector.size, gamma=gamma, low=detector.low, device=detector.device, detection_s=elapsed)
    tmp.replace(folder / "detections.jsonl")
    (folder / "video.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{n} frames guardados em {folder}", flush=True)
    return info
