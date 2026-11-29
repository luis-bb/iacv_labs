"""SCRFD face detection/alignment + optional ArcFace recognition in ONE detection pass.

Recognition uses the buffalo_l ArcFace embedding head and the same SCRFD boxes.
No tracking or external inference is performed.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FaceDetection:
    bbox: tuple[int, int, int, int]
    confidence: float
    landmarks: np.ndarray | None
    crop_bgr: np.ndarray | None
    aligned: bool
    embedding: np.ndarray | None = None


class SCRFDDetector:
    def __init__(self, *, device: str = "auto", det_size: int = 640,
                 threshold: float = 0.5, align_size: int = 224,
                 min_face_size: int = 48, include_recognition: bool = False):
        if align_size % 112:
            raise ValueError("align_size must be a multiple of 112 (e.g. 112 or 224)")
        if det_size < 128:
            raise ValueError("det_size must be >= 128")
        from insightface.app import FaceAnalysis
        from insightface.utils import face_align
        import onnxruntime as ort

        self.face_align = face_align
        self.align_size = align_size
        self.min_face_size = min_face_size
        self.include_recognition = include_recognition
        self.available_providers = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" not in self.available_providers:
            raise RuntimeError(
                "CUDAExecutionProvider indisponível no ONNX Runtime. "
                f"Providers: {self.available_providers}. "
                "Experimenta --detector-device cpu."
            )
        prefer_cuda = device != "cpu" and "CUDAExecutionProvider" in self.available_providers

        def create_app(use_cuda):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
            app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"] if include_recognition else ["detection"],
                               providers=providers)
            app.prepare(ctx_id=0 if use_cuda else -1,
                        det_size=(det_size, det_size), det_thresh=threshold)
            return app

        try:
            self.app = create_app(prefer_cuda)
            # Detect broken Windows GPU provider early, not on the first frame.
            if prefer_cuda:
                self.app.get(np.zeros((det_size, det_size, 3), dtype=np.uint8))
        except Exception as exc:
            if device == "auto" and prefer_cuda:
                print(f"[SCRFD] GPU provider failed ({exc}); using CPU instead", flush=True)
                self.app = create_app(False)
            else:
                raise

        if include_recognition and "recognition" not in self.app.models:
            raise RuntimeError("buffalo_l recognition model unavailable; identity disabled")
        detector_model = self.app.models.get("detection")
        if detector_model is None or not getattr(detector_model, "use_kps", False):
            raise RuntimeError("Selected SCRFD detector does not provide the required 5 landmarks")
        self.providers = detector_model.session.get_providers()

    def get(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        h, w = frame_bgr.shape[:2]
        faces = self.app.get(frame_bgr)
        results = []
        for face in faces:
            x1, y1, x2, y2 = np.rint(face.bbox).astype(int).tolist()
            x1, x2 = max(x1, 0), min(x2, w - 1)
            y1, y2 = max(y1, 0), min(y2, h - 1)
            if x2 <= x1 or y2 <= y1:
                continue

            landmarks = getattr(face, "kps", None)
            crop = None
            aligned = False
            if min(x2 - x1, y2 - y1) >= self.min_face_size:
                if landmarks is not None and np.isfinite(landmarks).all():
                    try:
                        # Important: do this for EACH face, on the raw frame.
                        crop = self.face_align.norm_crop(
                            frame_bgr, landmark=landmarks, image_size=self.align_size
                        )
                        aligned = True
                    except (ValueError, cv2.error, AssertionError):
                        pass
                if crop is None:
                    # Visible fallback only, used if landmark alignment fails.
                    pad = round(0.10 * max(x2 - x1, y2 - y1))
                    a, b = max(0, x1 - pad), min(w, x2 + pad)
                    c, d = max(0, y1 - pad), min(h, y2 + pad)
                    crop = frame_bgr[c:d, a:b].copy()
            if crop is not None and crop.size == 0:
                crop = None
            embedding = None
            if self.include_recognition:
                try:
                    value = getattr(face, "normed_embedding", None)
                    if value is not None:
                        emb = np.asarray(value, dtype=np.float32).reshape(-1)
                        norm = float(np.linalg.norm(emb))
                        if emb.shape == (512,) and np.isfinite(emb).all() and norm > 0:
                            embedding = emb / norm
                except (ValueError, TypeError, AttributeError):
                    pass
            results.append(FaceDetection(
                bbox=(x1, y1, x2, y2),
                confidence=float(face.det_score),
                landmarks=landmarks,
                crop_bgr=crop,
                aligned=aligned,
                embedding=embedding,
            ))
        return results
