#!/usr/bin/env python3
"""CVC Assignment 3 — SCRFD + FER DINOv2 + UTKFace age/gender + ArcFace gallery.

Readable live dashboard: numbered face boxes on the video and the three most
likely facial expressions for each face on a dedicated side panel.



Uses one SCRFD detection for all models, and one ArcFace recognition pass for
identity when enabled. No tracking, cloud inference, or video/crop recording.

Example (from the app directory):
  python face_analysis_webcam.py --source 0 --identity-threshold 0.5

The identity threshold is NOT universally calibrated; determine a proper
threshold using held-out examples before relying on identity labels.
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
WINDOW_TITLE = "CVC Assignment 3 | SCRFD + FER + Age/Gender + Identity"


@dataclass
class RuntimeState:
    expression_enabled: bool = True
    age_enabled: bool = True
    gender_enabled: bool = True
    identity_enabled: bool = True
    show_landmarks: bool = False
    show_help: bool = True
    paused: bool = False
    face_page: int = 0  # Display-only pagination; NOT tracking or identity association.


class PredictionDisplayCache:
    """Brief display-only snapshot; NOT a face tracker or identity association.

    Previous predictions are reused ONLY while the current detections match the
    last analysed frame one-to-one by box overlap. If the scene changes, the
    cache is rejected and the models run again. Face numbers remain per-frame.
    """

    def __init__(self, min_iou=0.35):
        self.min_iou = float(min_iou)
        self.records = []

    @staticmethod
    def _iou(a, b):
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0., x2-x1) * max(0., y2-y1)
        aa = max(0., a[2]-a[0]) * max(0., a[3]-a[1])
        bb = max(0., b[2]-b[0]) * max(0., b[3]-b[1])
        return inter / max(aa + bb - inter, 1e-8)

    def clear(self):
        self.records.clear()

    def save(self, faces, expressions, attributes, identities):
        self.records = [
            {
                "box": tuple(map(float, face.bbox)),
                "expression": expressions.get(i),
                "attributes": attributes.get(i),
                "identity": identities.get(i),
            }
            for i, face in enumerate(faces)
        ]

    def matching_results(self, faces):
        """Return current-indexed predictions, or None if display reuse is unsafe."""
        if len(faces) != len(self.records) or not faces:
            return None
        possible = []
        for i, face in enumerate(faces):
            box = tuple(map(float, face.bbox))
            for j, prior in enumerate(self.records):
                overlap = self._iou(box, prior["box"])
                if overlap >= self.min_iou:
                    possible.append((overlap, i, j))
        # Largest overlap first, with one-to-one assignment. This is a local
        # visual correspondence check, not persistent identification/tracking.
        matched = {}
        used = set()
        for _, i, j in sorted(possible, reverse=True):
            if i not in matched and j not in used:
                matched[i] = self.records[j]
                used.add(j)
        if len(matched) != len(faces):
            return None
        return (
            {i: value["expression"] for i, value in matched.items() if value["expression"] is not None},
            {i: value["attributes"] for i, value in matched.items() if value["attributes"] is not None},
            {i: value["identity"] for i, value in matched.items() if value["identity"] is not None},
        )


def parse_source(value):
    s = str(value)
    return int(s) if s.isdecimal() else s


def resolve_local_path(value):
    p = Path(value)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (ROOT / p).resolve()


def default_gallery_dir():
    # The user's assignment3/gallery/embeddings folder is alongside the app.
    candidates = [ROOT.parent / "galeria_privada" / "embeddings", ROOT.parent / "gallery" / "embeddings", ROOT / "gallery" / "embeddings"]
    return next((p for p in candidates if p.is_dir()), candidates[-1])


def open_capture(source, width, height):
    src = parse_source(source)
    if isinstance(src, int) and platform.system() == "Windows":
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(src)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir camera/video {source!r}")
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def draw_text(canvas, content, x, y, *, scale=.49, bg=(20, 20, 20), color=(255, 255, 255)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), base = cv2.getTextSize(str(content), font, scale, thickness)
    h, w = canvas.shape[:2]
    x = max(0, min(int(x), max(0, w - tw - 6)))
    y = max(th + 6, min(int(y), h - base - 4))
    cv2.rectangle(canvas, (x, y - th - 5), (min(w-1, x+tw+5), min(h-1, y+base+3)), bg, -1)
    cv2.putText(canvas, str(content), (x+2, y), font, scale, color, thickness, cv2.LINE_AA)


def face_overlay(frame, face, label_lines, landmarks=False):
    x1, y1, x2, y2 = face.bbox
    col = (20, 190, 60) if face.crop_bgr is not None else (0, 165, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
    if landmarks and face.landmarks is not None:
        for pt in np.asarray(face.landmarks):
            cv2.circle(frame, tuple(np.rint(pt).astype(int)), 2, (0, 210, 255), -1)
    top = y1 - 8 - 19 * (len(label_lines) - 1)
    if top < 60:
        top = y1 + 20
    for index, line in enumerate(label_lines):
        draw_text(frame, line, x1, top+index*19)


def format_labels(face, *, expression=None, attributes=None, identity=None, state=None,
                  expr_threshold=.4, gender_threshold=.6, show_top_k=1,
                  expression_available=True, attributes_available=True,
                  identity_available=True):
    state = state or RuntimeState()
    name = identity.get("name", "Unknown") if identity else "Unknown"
    sim = identity.get("similarity") if identity else None
    if state.identity_enabled and identity_available:
        head = f"{name} | SCRFD {face.confidence:.0%}"
        if sim is not None:
            head += f" | sim {sim:.2f}"
    else:
        head = f"SCRFD {face.confidence:.0%}"
    lines = [head]
    if state.expression_enabled and expression_available:
        if face.crop_bgr is None:
            lines.append("Expression: face too small")
        elif expression:
            e = expression[0]
            label, conf = str(e["expression"]), float(e["probability"])
            if conf < expr_threshold:
                lines.append(f"Expression: uncertain ({label} {conf:.0%})")
            else:
                lines.append(f"Expression: {label} {conf:.0%}")
            for e in expression[1:show_top_k]:
                lines.append(f"  {e['expression']} {float(e['probability']):.0%}")
        else:
            lines.append("Expression: not analysed")
    if attributes_available and attributes is not None:
        if state.age_enabled:
            age = attributes.get("age_years")
            decade = attributes.get("age_range")
            if age is not None:
                lines.append(f"Apparent age: ~{age:.0f} y ({decade})")
            else:
                lines.append("Apparent age: unavailable")
        if state.gender_enabled:
            label = attributes.get("gender_label", "unavailable")
            confidence = float(attributes.get("gender_confidence", 0))
            if confidence < gender_threshold:
                lines.append(f"Gender label: uncertain ({label} {confidence:.0%})")
            else:
                lines.append(f"Gender label: {label} {confidence:.0%}")
    elif attributes_available and (state.age_enabled or state.gender_enabled):
        lines.append("Age/Gender: not analysed")
    return lines


def analyse_frame(frame_bgr, detector, expr_predictor=None, age_gender_predictor=None,
                  identity_matcher=None, state=None, analysis_this_frame=True,
                  top_k=3, expression_threshold=.4, gender_threshold=.6,
                  *, return_details=False, compact_overlay=False, display_cache=None):
    """Returns a per-frame detection image, predictions and timing stats."""
    state = state or RuntimeState()
    t0 = time.perf_counter()
    faces = detector.get(frame_bgr)
    t1 = time.perf_counter()
    face_indices = [i for i, face in enumerate(faces) if face.crop_bgr is not None]
    crops = [faces[i].crop_bgr for i in face_indices]
    exprs, attrs, identities = {}, {}, {}
    expr_ms = attr_ms = identity_ms = 0.0
    cached = None
    if display_cache is not None:
        if not faces:
            display_cache.clear()
        elif not analysis_this_frame:
            cached = display_cache.matching_results(faces)
            if cached is None:
                # New/moved/changed face(s): never display values from a
                # different face. Recompute immediately instead of waiting.
                analysis_this_frame = True

    if analysis_this_frame:
        if crops and state.expression_enabled and expr_predictor is not None:
            start = time.perf_counter()
            results = expr_predictor.predict_batch(crops, top_k=top_k)
            if len(results) != len(crops):
                raise RuntimeError("Expression predictor batch size mismatch")
            exprs = dict(zip(face_indices, results))
            expr_ms = 1000*(time.perf_counter()-start)
        if crops and (state.age_enabled or state.gender_enabled) and age_gender_predictor is not None:
            start = time.perf_counter()
            pil_faces = [Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)) for crop in crops]
            results = age_gender_predictor.predict_batch(pil_faces)  # ONE forward pass for both tasks
            if len(results) != len(crops):
                raise RuntimeError("Age/gender multitask predictor batch size mismatch")
            attrs = dict(zip(face_indices, results))
            attr_ms = 1000*(time.perf_counter()-start)
        if state.identity_enabled and identity_matcher is not None:
            start = time.perf_counter()
            identities = {
                i: identity_matcher.match(face.embedding if face.crop_bgr is not None else None)
                for i, face in enumerate(faces)
            }
            identity_ms = 1000*(time.perf_counter()-start)
        if display_cache is not None:
            display_cache.save(faces, exprs, attrs, identities)
    elif cached is not None:
        exprs, attrs, identities = cached

    annotated = frame_bgr.copy()
    for i, face in enumerate(faces):
        lines = format_labels(
            face, expression=exprs.get(i), attributes=attrs.get(i),
            identity=identities.get(i), state=state,
            expr_threshold=expression_threshold, gender_threshold=gender_threshold,
            show_top_k=top_k, expression_available=expr_predictor is not None,
            attributes_available=age_gender_predictor is not None,
            identity_available=identity_matcher is not None,
        )
        if compact_overlay:
            face_box_number(annotated, face, i + 1, landmarks=state.show_landmarks)
        else:
            face_overlay(annotated, face, lines, landmarks=state.show_landmarks)

    timings = {
        "detection_ms": 1000*(t1-t0), "fer_ms": expr_ms, "age_gender_ms": attr_ms,
        "identity_ms": identity_ms,
        "pipeline_ms": 1000*(time.perf_counter()-t0),
        "n_faces": len(faces), "n_analysed": len(crops) if analysis_this_frame else 0,
        "predictions_refreshed": bool(analysis_this_frame),
    }
    if return_details:
        return annotated, faces, timings, {
            "expressions": exprs, "attributes": attrs, "identities": identities,
            "analysed": analysis_this_frame,
        }
    return annotated, faces, timings


# Presentation-only utilities. All model inference remains in analyse_frame().
# Colors use OpenCV BGR order.
PALETTE = (
    (240, 181, 85),    # light blue
    (92, 207, 142),    # green
    (185, 143, 251),   # violet
    (95, 190, 245),    # orange
    (235, 174, 193),   # pink
)
PANEL_BG = (29, 32, 39)
CARD_BG = (43, 48, 57)
WHITE = (247, 248, 250)
MUTED = (184, 190, 199)
PANEL_HEIGHT_MIN = 480
PANEL_HEADER = 68
PANEL_FOOTER = 26
CARD_HEIGHT = 190
CARD_GAP = 6


def _panel_text(image, content, x, y, scale=.54, color=WHITE, thickness=1):
    """Draw clipped, anti-aliased text without scaling the webcam image."""
    cv2.putText(image, str(content), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                float(scale), color, int(thickness), cv2.LINE_AA)


def _fit_text(text, max_width, scale=.55, thickness=1):
    """Elide names/labels so they cannot overflow into the next panel."""
    value = str(text)
    width = lambda t: cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
    if width(value) <= max_width:
        return value
    while value and width(value + "...") > max_width:
        value = value[:-1]
    return value + "..."


def face_box_number(frame, face, number, landmarks=False):
    """Readable numbered boxes; detailed attributes live in the side panel."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(t) for t in face.bbox)
    x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
    x2, y2 = max(0, min(w - 1, x2)), max(0, min(h - 1, y2))
    color = PALETTE[(number - 1) % len(PALETTE)]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"FACE {number}"
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .57, 2)
    label_y = max(th + 10, y1 - 6)
    label_x = min(x1, max(0, w - tw - 12))
    cv2.rectangle(frame, (label_x, label_y - th - 7),
                  (min(w - 1, label_x + tw + 10), min(h - 1, label_y + baseline + 5)), color, -1)
    _panel_text(frame, label, label_x + 5, label_y, scale=.57,
                color=(16, 20, 26), thickness=2)
    if landmarks and face.landmarks is not None:
        for pt in np.asarray(face.landmarks):
            x, y = np.rint(pt).astype(int)
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(frame, (int(x), int(y)), 2, (0, 230, 255), -1)


def _card(canvas, x, y, width, face, face_number, expressions, attributes,
          identity, state, has_expression, has_attributes, has_identity,
          expression_threshold, gender_threshold):
    """Draw a compact 190px face card, including 3 independent probability bars."""
    color = PALETTE[(face_number - 1) % len(PALETTE)]
    cv2.rectangle(canvas, (x, y), (x + width - 1, y + CARD_HEIGHT - 1), CARD_BG, -1)
    cv2.rectangle(canvas, (x, y), (x + 5, y + CARD_HEIGHT - 1), color, -1)
    t = x + 17
    name = identity.get("name", "Unknown") if identity else "Unknown"
    if not state.identity_enabled or not has_identity:
        name = "ID disabled"
    title = f"FACE {face_number}  |  {name}"
    _panel_text(canvas, _fit_text(title, width - 36, .63, 2), t, y + 23,
                .63, WHITE, 2)

    sub = f"SCRFD {face.confidence:.0%}"
    if identity and state.identity_enabled and has_identity and identity.get("similarity") is not None:
        sub += f"  |  ID similarity {identity['similarity']:.2f}"
    _panel_text(canvas, _fit_text(sub, width - 38, .47), t, y + 45, .47, MUTED)

    if not has_attributes or not (state.age_enabled or state.gender_enabled):
        age_txt, gender_txt = "Age: off", "Gender: off"
    elif attributes is None:
        age_txt, gender_txt = "Age: not analysed", "Gender: not analysed"
    else:
        if state.age_enabled and attributes.get("age_years") is not None:
            age_txt = f"Apparent age: ~{float(attributes['age_years']):.0f} years"
        else:
            age_txt = "Age: off" if not state.age_enabled else "Age: unavailable"
        if state.gender_enabled:
            g = str(attributes.get("gender_label", "unavailable")).capitalize()
            gc = float(attributes.get("gender_confidence", 0.))
            gender_txt = (f"Gender label: {g} {gc:.0%}" if gc >= gender_threshold
                          else f"Gender label: uncertain ({g} {gc:.0%})")
        else:
            gender_txt = "Gender: off"
    _panel_text(canvas, _fit_text(age_txt, width - 38, .53), t, y + 66, .53, WHITE)
    _panel_text(canvas, _fit_text(gender_txt, width - 38, .53), t, y + 87, .53, WHITE)

    heading = "TOP 3 FACIAL EXPRESSIONS"
    if not state.expression_enabled or not has_expression:
        heading = "EXPRESSIONS: OFF"
    elif face.crop_bgr is None:
        heading = "EXPRESSIONS: FACE TOO SMALL"
    elif not expressions:
        heading = "EXPRESSIONS: NOT ANALYSED"
    elif float(expressions[0]["probability"]) < expression_threshold:
        heading = "TOP 3 EXPRESSIONS (LOW CONFIDENCE)"
    _panel_text(canvas, _fit_text(heading, width - 34, .43, 1), t, y + 108,
                .43, color, 1)

    if not state.expression_enabled or not has_expression or not expressions:
        if heading == "EXPRESSIONS: NOT ANALYSED":
            _panel_text(canvas, "No prediction on this frame", t, y + 143, .48, MUTED)
        return

    bar_x = t + 117
    bar_right = x + width - 61
    bar_len = max(40, bar_right - bar_x)
    for i, pred in enumerate(expressions[:3]):
        cy = y + 129 + i * 19
        label = str(pred.get("expression", "?")).capitalize()
        probability = float(np.clip(float(pred.get("probability", 0.)), 0., 1.))
        _panel_text(canvas, _fit_text(f"{i + 1}. {label}", 112, .49),
                    t, cy + 2, .49, WHITE if i == 0 else MUTED)
        cv2.rectangle(canvas, (bar_x, cy - 9), (bar_right, cy + 3), (75, 81, 92), -1)
        if probability > 0:
            filled = max(1, int(round(bar_len * probability)))
            cv2.rectangle(canvas, (bar_x, cy - 9), (bar_x + filled, cy + 3),
                          color if i == 0 else (139, 151, 164), -1)
        _panel_text(canvas, f"{probability * 100:.0f}%", x + width - 53,
                    cy + 2, .48, WHITE)


def render_dashboard(frame, faces, details, metrics, *, fps, state,
                     panel_width=475, resource_text="", expression_threshold=.4,
                     gender_threshold=.6, has_expression=True, has_attributes=True,
                     has_identity=True, prediction_interval=.5):
    """Place full-size video beside a high-contrast, pageable per-face dashboard.

    This is only presentation: face numbers are per frame (NOT persistent IDs).
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("render_dashboard requires a BGR color frame")
    h, w = frame.shape[:2]
    panel_width = max(405, int(panel_width))
    display_h = max(PANEL_HEIGHT_MIN, h)
    canvas = np.full((display_h, w + panel_width, 3), PANEL_BG, dtype=np.uint8)
    canvas[:h, :w] = frame
    # Subtle divider between the video and the information panel.
    cv2.line(canvas, (w, 0), (w, display_h), (95, 101, 111), 2)
    x = w
    _panel_text(canvas, "LIVE FACE ANALYSIS", x + 13, 24, .69, WHITE, 2)
    refresh_label = (f"Predictions ~{1. / prediction_interval:.1f} Hz"
                     if prediction_interval > 0 else "Predictions every frame")
    info = f"{fps:.1f} FPS  |  {len(faces)} face(s)  |  {refresh_label}"
    _panel_text(canvas, _fit_text(info, panel_width - 26, .44), x + 13, 48, .44, MUTED)
    cv2.line(canvas, (x + 12, 57), (w + panel_width - 12, 57), (82, 88, 98), 1)

    available = display_h - PANEL_HEADER - PANEL_FOOTER
    page_size = max(1, (available + CARD_GAP) // (CARD_HEIGHT + CARD_GAP))
    max_page = max(0, (len(faces) - 1) // page_size)
    state.face_page = min(max(0, state.face_page), max_page)
    lo = state.face_page * page_size
    hi = min(len(faces), lo + page_size)
    if not faces:
        _panel_text(canvas, "No faces detected", x + 22, 126, .68, MUTED)
        _panel_text(canvas, "Keep your face inside the camera view.", x + 22, 155, .44, MUTED)
    else:
        for j, i in enumerate(range(lo, hi)):
            cy = PANEL_HEADER + j * (CARD_HEIGHT + CARD_GAP)
            _card(canvas, x + 12, cy, panel_width - 24, faces[i], i + 1,
                  details.get("expressions", {}).get(i),
                  details.get("attributes", {}).get(i),
                  details.get("identities", {}).get(i),
                  state, has_expression, has_attributes, has_identity,
                  expression_threshold, gender_threshold)

    if len(faces) > page_size:
        navigation = f"Faces {lo + 1}-{hi}/{len(faces)}  |  B: prev  N: next"
    elif state.show_help:
        navigation = "E: FER  A: age  G: gender  I: ID  Q: quit"
    else:
        navigation = "H: help  |  Q: quit"
    _panel_text(canvas, _fit_text(navigation, panel_width - 22, .45),
                x + 12, display_h - 8, .45, MUTED)
    if resource_text:
        # Resource stats in the unused bottom corner of the original video (optional).
        _panel_text(canvas, _fit_text(resource_text, w - 24, .42),
                    12, display_h - 11, .42, WHITE)
    return canvas, page_size


def draw_status(canvas, *, fps, metrics, state, expr_predictor,
                age_gender_predictor, identity_matcher, source, resource_text=""):
    h, _ = canvas.shape[:2]
    draw_text(canvas, f"FPS {fps:.1f} | Faces {metrics['n_faces']} | SCRFD {metrics['detection_ms']:.0f}ms "
              f"| FER {metrics['fer_ms']:.0f}ms | Age/G {metrics['age_gender_ms']:.0f}ms "
              f"| ID {metrics['identity_ms']:.0f}ms", 8, 24, scale=.46)
    flags = (
        f"FER {'ON' if state.expression_enabled and expr_predictor else 'OFF'} | "
        f"Age {'ON' if state.age_enabled and age_gender_predictor else 'OFF'} | "
        f"Gender {'ON' if state.gender_enabled and age_gender_predictor else 'OFF'} | "
        f"ID {'ON' if state.identity_enabled and identity_matcher else 'OFF'}"
    )
    draw_text(canvas, flags, 8, 46, scale=.47)
    if resource_text:
        draw_text(canvas, resource_text, 8, 68, scale=.43)
    if state.show_help:
        draw_text(canvas, "Q/Esc quit | P pause | E expression | A age | G gender | I identity | R reload gallery | K landmarks | H help", 8, h-10, scale=.40)
    return canvas


def resource_info(enabled, devices):
    if not enabled:
        return ""
    text = []
    try:
        import psutil
        text.append(f"RAM {psutil.Process(os.getpid()).memory_info().rss / 1024**2:.0f}MB")
    except ImportError:
        pass
    if "cuda" in devices:
        try:
            import torch
            text.append(f"VRAM reserved {torch.cuda.memory_reserved() / 1024**2:.0f}MB")
        except (ImportError, RuntimeError):
            pass
    return " | ".join(text)


def run(args):
    from scrfd_detector import SCRFDDetector
    from expression_dinov2 import ExpressionPredictor
    from age_gender_utk import AgeGenderPredictor
    from identity_gallery import GalleryMatcher

    identity_matcher = None
    gallery_dir = resolve_local_path(args.gallery_dir) if args.gallery_dir else default_gallery_dir()
    if not args.no_identity:
        if args.identity_threshold is None:
            print("[ID] Disabled: supply --identity-threshold calibrated from your own validation images.", flush=True)
        else:
            identity_matcher = GalleryMatcher(gallery_dir, threshold=args.identity_threshold,
                                              k=args.identity_k)
            print(f"[ID] Gallery: {gallery_dir} | {len(identity_matcher.matrix)} templates, "
                  f"{len(set(identity_matcher.names))} enrolled people", flush=True)
            print("[ID] Threshold is user-supplied; do not treat an uncalibrated value as validated.", flush=True)

    print("[Init] SCRFD...", flush=True)
    detector = SCRFDDetector(
        device=args.detector_device, det_size=args.det_size,
        threshold=args.det_threshold, align_size=args.align_size,
        min_face_size=args.min_face_size,
        include_recognition=identity_matcher is not None,
    )
    print("[Init] Detector providers:", detector.providers, flush=True)

    expr_predictor = None
    if not args.no_expression:
        model_dir = resolve_local_path(args.expression_model_dir)
        if not (model_dir / "model_info.json").is_file():
            raise FileNotFoundError(f"FER checkpoint not found at {model_dir}")
        print("[Init] DINOv2 FER...", flush=True)
        expr_predictor = ExpressionPredictor(model_dir, device=args.device)
        print("[Init] FER device:", expr_predictor.device, flush=True)

    age_gender_predictor = None
    if not args.no_age_gender:
        ckpt = resolve_local_path(args.age_gender_checkpoint)
        print("[Init] ResNet18 UTKFace multitask age + gender...", flush=True)
        age_gender_predictor = AgeGenderPredictor(ckpt, device=args.device)
        print("[Init] Age/Gender device:", age_gender_predictor.device, flush=True)

    state = RuntimeState(
        expression_enabled=expr_predictor is not None,
        age_enabled=age_gender_predictor is not None,
        gender_enabled=age_gender_predictor is not None,
        identity_enabled=identity_matcher is not None,
        show_landmarks=args.landmarks,
    )

    if args.prediction_interval > 0:
        print(f"[Config] Prediction refresh: about every {args.prediction_interval:.2f} s "
              f"({1.0 / args.prediction_interval:.1f} Hz); webcam/detection remain live.", flush=True)
    else:
        print("[Config] Predictions refresh every frame.", flush=True)
    print(f"[Init] Opening: {args.source}", flush=True)
    cap = open_capture(args.source, args.width, args.height)
    try:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        if args.display_style == "panel":
            # Start with enough width to read both the camera and the dashboard.
            cv2.resizeWindow(WINDOW_TITLE, args.width + max(405, args.panel_width),
                             max(PANEL_HEIGHT_MIN, args.height))
    except cv2.error as exc:
        cap.release()
        raise RuntimeError("OpenCV cannot open GUI windows. Uninstall *headless* wheels and install opencv-python.") from exc

    stats_handle, stats_writer = None, None
    count = 0
    fps_window = deque(maxlen=30)
    last_frame = None
    resources = ""
    # Predictions refresh less frequently than the live camera/detection.
    # Cache is kept for display ONLY, and discarded if faces change.
    display_cache = PredictionDisplayCache()
    last_prediction_at = float("-inf")
    try:
        if args.stats_csv:
            logpath = resolve_local_path(args.stats_csv)
            logpath.parent.mkdir(parents=True, exist_ok=True)
            stats_handle = logpath.open("w", encoding="utf-8", newline="")
            columns = ["frame", "unix_time", "faces_detected", "faces_analysed", "fps",
                       "capture_ms", "detection_ms", "fer_ms", "age_gender_ms",
                       "identity_ms", "pipeline_ms", "frame_total_ms"]
            stats_writer = csv.DictWriter(stats_handle, fieldnames=columns)
            stats_writer.writeheader()
        print("[Controls] Q/Esc quit, P pause, E FER, A age, G gender, I ID, R reload, K landmarks, H help, B/N previous/next face page")
        while True:
            elapsed_start = time.perf_counter()
            if not state.paused:
                t_capture = time.perf_counter()
                success, frame = cap.read()
                capture_ms = 1000*(time.perf_counter()-t_capture)
                if not success or frame is None:
                    print("[Info] End of video / camera read failure", flush=True)
                    break
                if args.mirror and isinstance(parse_source(args.source), int):
                    frame = cv2.flip(frame, 1)
                count += 1
                analysis_this_frame = (
                    count == 1 or
                    (count % args.analysis_every == 0 and
                     time.perf_counter() - last_prediction_at >= args.prediction_interval)
                )
                panel_mode = args.display_style == "panel"
                outcome = analyse_frame(
                    frame, detector, expr_predictor, age_gender_predictor,
                    identity_matcher, state, analysis_this_frame,
                    args.top_k, args.expression_threshold, args.gender_threshold,
                    return_details=panel_mode, compact_overlay=panel_mode,
                    display_cache=display_cache,
                )
                # Forced refresh also happens if face positions changed too much.
                metric_from_outcome = outcome[2]
                if metric_from_outcome["predictions_refreshed"]:
                    last_prediction_at = time.perf_counter()
                if panel_mode:
                    annotated, faces, metric, details = outcome
                else:
                    annotated, faces, metric = outcome
                elapsed = time.perf_counter()-elapsed_start
                fps_window.append(max(elapsed, 1e-8))
                fps = len(fps_window)/sum(fps_window)
                if count % 15 == 1:
                    resources = resource_info(args.resource_monitor,
                                              [p.device for p in (expr_predictor, age_gender_predictor) if p])
                if panel_mode:
                    last_frame, page_size = render_dashboard(
                        annotated, faces, details, metric, fps=fps, state=state,
                        panel_width=args.panel_width, resource_text=resources,
                        expression_threshold=args.expression_threshold,
                        gender_threshold=args.gender_threshold,
                        has_expression=expr_predictor is not None,
                        has_attributes=age_gender_predictor is not None,
                        has_identity=identity_matcher is not None,
                        prediction_interval=args.prediction_interval,
                    )
                else:
                    last_frame = draw_status(
                        annotated, fps=fps, metrics=metric, state=state,
                        expr_predictor=expr_predictor,
                        age_gender_predictor=age_gender_predictor,
                        identity_matcher=identity_matcher,
                        source=args.source, resource_text=resources,
                    )
                if stats_writer:
                    stats_writer.writerow({
                        "frame": count, "unix_time": f"{time.time():.3f}",
                        "faces_detected": metric["n_faces"],
                        "faces_analysed": metric["n_analysed"],
                        "fps": f"{fps:.3f}", "capture_ms": f"{capture_ms:.2f}",
                        "detection_ms": f"{metric['detection_ms']:.2f}",
                        "fer_ms": f"{metric['fer_ms']:.2f}",
                        "age_gender_ms": f"{metric['age_gender_ms']:.2f}",
                        "identity_ms": f"{metric['identity_ms']:.2f}",
                        "pipeline_ms": f"{metric['pipeline_ms']:.2f}",
                        "frame_total_ms": f"{1000*elapsed:.2f}",
                    })
                    if count % 60 == 0:
                        stats_handle.flush()
            if last_frame is not None:
                cv2.imshow(WINDOW_TITLE, last_frame)
            key = cv2.waitKey(35 if state.paused else 1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                state.paused = not state.paused
            elif key == ord("e") and expr_predictor is not None:
                state.expression_enabled = not state.expression_enabled
                display_cache.clear()
                last_prediction_at = float("-inf")
            elif key == ord("a") and age_gender_predictor is not None:
                state.age_enabled = not state.age_enabled
                display_cache.clear()
                last_prediction_at = float("-inf")
            elif key == ord("g") and age_gender_predictor is not None:
                state.gender_enabled = not state.gender_enabled
                display_cache.clear()
                last_prediction_at = float("-inf")
            elif key == ord("i") and identity_matcher is not None:
                state.identity_enabled = not state.identity_enabled
                display_cache.clear()
                last_prediction_at = float("-inf")
            elif key == ord("r") and identity_matcher is not None:
                n_templates, n_ids = identity_matcher.reload()
                display_cache.clear()
                last_prediction_at = float("-inf")
                print(f"[ID] Gallery reloaded: {n_templates} templates / {n_ids} people", flush=True)
            elif key == ord("k"):
                state.show_landmarks = not state.show_landmarks
            elif key == ord("h"):
                state.show_help = not state.show_help
            elif key == ord("n"):
                state.face_page += 1
            elif key == ord("b"):
                state.face_page = max(0, state.face_page - 1)
        if fps_window:
            print(f"[End] Frames: {count} | FPS: {len(fps_window)/sum(fps_window):.2f}", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if stats_handle:
            stats_handle.close()


def cli():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", default="0", help="Camera index or path to video file")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--detector-device", choices=("auto", "cpu", "cuda"), default="cpu")
    p.add_argument("--det-size", type=int, default=640)
    p.add_argument("--det-threshold", type=float, default=.5)
    p.add_argument("--align-size", choices=(112, 224), type=int, default=224)
    p.add_argument("--min-face-size", type=int, default=48)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="PyTorch device for DINOv2 FER and ResNet18 age/gender")
    p.add_argument("--expression-model-dir", default="models/finetuned_fer")
    p.add_argument("--age-gender-checkpoint", default="checkpoints/resnet18_lr3e4.pt")
    p.add_argument("--gallery-dir", default=None, help="Directory with existing consented 1_Name.npy templates")
    p.add_argument("--identity-threshold", type=float, default=None,
                   help="Required to enable ID. Calibrate with independent pairs; 0.5 is UNVALIDATED example.")
    p.add_argument("--identity-k", type=int, default=5)
    p.add_argument("--no-expression", action="store_true")
    p.add_argument("--no-age-gender", action="store_true")
    p.add_argument("--no-identity", action="store_true")
    p.add_argument("--expression-threshold", type=float, default=.4)
    p.add_argument("--gender-threshold", type=float, default=.6)
    p.add_argument("--top-k", type=int, choices=range(1, 8), default=3,
                   help="Number of top expressions to predict (panel displays up to 3)")
    p.add_argument("--display-style", choices=("panel", "overlay"), default="panel",
                   help="Readable side panel (default) or legacy labels drawn on video")
    p.add_argument("--panel-width", type=int, default=475,
                   help="Width in pixels of the information panel")
    p.add_argument("--analysis-every", type=int, default=1,
                   help="Minimum frame spacing for prediction refreshes (default 1)")
    p.add_argument("--prediction-interval", type=float, default=0.5,
                   help="Seconds between displayed prediction refreshes; default 0.5s (~2 Hz). "
                        "Set 0 to refresh each frame. New/changed faces force an immediate refresh.")
    p.add_argument("--stats-csv", default=None, help="Only runtime statistics, not biometric data")
    p.add_argument("--resource-monitor", action="store_true")
    p.add_argument("--landmarks", action="store_true")
    args = p.parse_args()
    if args.analysis_every < 1:
        p.error("--analysis-every must be >= 1")
    if not (0 <= args.prediction_interval <= 10):
        p.error("--prediction-interval must be in [0, 10] seconds")
    if args.identity_threshold is not None and not -1 <= args.identity_threshold <= 1:
        p.error("--identity-threshold must be in [-1,1]")
    if not 0 <= args.expression_threshold <= 1:
        p.error("--expression-threshold must be in [0,1]")
    if not 0 <= args.gender_threshold <= 1:
        p.error("--gender-threshold must be in [0,1]")
    run(args)


if __name__ == "__main__":
    cli()
