#!/usr/bin/env python3
"""Assignment 3: local webcam / video SCRFD + separate DINOv2 FER model.

Uses the user's existing SCRFD (InsightFace buffalo_l) and fine-tuned DINOv2.
Age and gender are separate optional plugins, not fabricated outputs.
No face tracking, identification, cloud inference, image or video recording.

Examples (from this directory):
    python face_analysis_webcam.py
    python face_analysis_webcam.py --source 1 --detector-device cpu
    python face_analysis_webcam.py --source demo.mp4 --stats-csv results/perf.csv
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

from attribute_plugins import check_plugin_results, format_attribute, load_plugin


@dataclass
class RuntimeState:
    expression_enabled: bool = True
    age_enabled: bool = False
    gender_enabled: bool = False
    show_landmarks: bool = False
    show_help: bool = True
    paused: bool = False


def parse_source(value: str):
    """0,1,... is a camera index; any other value is a local video filename."""
    return int(value) if value.isdecimal() else str(value)


def open_capture(source: str, width: int, height: int):
    src = parse_source(source)
    if isinstance(src, int) and platform.system() == "Windows":
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(src)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir a fonte de video: {source!r}. "
                           "Verifica a webcam/permissoes ou caminho do ficheiro.")
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _clamped_text(canvas, text, xy, *, bg=(0, 0, 0), fg=(255, 255, 255),
                  scale=0.52, thickness=1):
    """Draw legible labels within frame bounds, even for near-border faces."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    h, w = canvas.shape[:2]
    x = max(0, min(int(xy[0]), max(0, w - tw - 6)))
    y = max(th + 6, min(int(xy[1]), h - base - 4))
    cv2.rectangle(canvas, (x, y - th - 5), (min(w - 1, x + tw + 5),
                                          min(h - 1, y + base + 3)), bg, -1)
    cv2.putText(canvas, text, (x + 2, y), font, scale, fg, thickness,
                cv2.LINE_AA)


def visualise_face(frame, face, label_lines, show_landmarks=False):
    x1, y1, x2, y2 = face.bbox
    color = (0, 195, 86) if face.crop_bgr is not None else (0, 165, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if show_landmarks and face.landmarks is not None:
        for x, y in np.asarray(face.landmarks):
            cv2.circle(frame, (int(x), int(y)), 2, (0, 210, 255), -1)
    # Text above the box if there is space, else immediately inside it.
    start_y = y1 - 8 - 19 * (len(label_lines) - 1)
    if start_y < 22:
        start_y = y1 + 22
    for i, line in enumerate(label_lines):
        _clamped_text(frame, line, (x1, start_y + 19 * i), bg=(30, 30, 30))


def build_labels(face, expression=None, age=None, gender=None,
                 expression_enabled=True, age_enabled=False, gender_enabled=False,
                 expr_threshold=.40):
    labels = [f"SCRFD {face.confidence:.0%}"]
    if expression_enabled:
        if face.crop_bgr is None:
            labels.append("Expression: face too small")
        elif expression is None:
            labels.append("Expression: skipped")
        else:
            top = expression[0]
            label, conf = str(top["expression"]), float(top["probability"])
            if conf < expr_threshold:
                labels.append(f"Expression: uncertain ({label} {conf:.0%})")
            else:
                labels.append(f"Expression: {label} {conf:.0%}")
            for alternative in expression[1:]:
                labels.append(f"  {alternative['expression']} {float(alternative['probability']):.0%}")
    if age_enabled:
        labels.append("Apparent age: " + format_attribute("age", age or {}))
    if gender_enabled:
        labels.append("Gender label: " + format_attribute("gender", gender or {}))
    return labels


def analyse_frame(frame_bgr, detector, expr_predictor=None,
                  age_predictor=None, gender_predictor=None,
                  state=None, analysis_this_frame=True, top_k=1,
                  expression_threshold=.40):
    """Detect, align & run independent predictors. No tracking or label transfer.

    This is importable for tests and future integrations, without webcam I/O.
    """
    if state is None:
        state = RuntimeState()
    t0 = time.perf_counter()
    faces = detector.get(frame_bgr)
    t1 = time.perf_counter()

    crop_ids = [i for i, face in enumerate(faces) if face.crop_bgr is not None]
    crops = [faces[i].crop_bgr for i in crop_ids]
    pil_faces = None

    def as_pil():
        nonlocal pil_faces
        if pil_faces is None:
            pil_faces = [Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                         for crop in crops]
        return pil_faces

    expression_results = {}
    age_results = {}
    gender_results = {}
    t2 = time.perf_counter()

    if analysis_this_frame and crops:
        if state.expression_enabled and expr_predictor is not None:
            guesses = expr_predictor.predict_batch(crops, top_k=top_k)
            if len(guesses) != len(crops):
                raise RuntimeError("Expression predictor returned inconsistent batch size")
            expression_results = dict(zip(crop_ids, guesses))
        if state.age_enabled and age_predictor is not None:
            ages = check_plugin_results("age", age_predictor.predict_batch(as_pil()), len(crops))
            age_results = dict(zip(crop_ids, ages))
        if state.gender_enabled and gender_predictor is not None:
            genders = check_plugin_results("gender", gender_predictor.predict_batch(as_pil()), len(crops))
            gender_results = dict(zip(crop_ids, genders))
    t3 = time.perf_counter()

    annotated = frame_bgr.copy()
    for i, face in enumerate(faces):
        lines = build_labels(face,
            expression=expression_results.get(i), age=age_results.get(i),
            gender=gender_results.get(i),
            expression_enabled=state.expression_enabled and expr_predictor is not None,
            age_enabled=state.age_enabled and age_predictor is not None,
            gender_enabled=state.gender_enabled and gender_predictor is not None,
            expr_threshold=expression_threshold)
        visualise_face(annotated, face, lines, show_landmarks=state.show_landmarks)

    timings = {
        "detection_ms": 1000 * (t1 - t0),
        "attribute_ms": 1000 * (t3 - t2),
        "pipeline_ms": 1000 * (time.perf_counter() - t0),
        "n_faces": len(faces),
        "n_analysed": len(crops) if analysis_this_frame else 0,
    }
    return annotated, faces, timings


def draw_status(canvas, *, fps, metrics, state, expr_predictor, age_predictor,
                gender_predictor, source, resource_text=""):
    h, w = canvas.shape[:2]
    line1 = f"FPS {fps:.1f} | Faces {metrics['n_faces']} | SCRFD {metrics['detection_ms']:.0f} ms | Attributes {metrics['attribute_ms']:.0f} ms"
    _clamped_text(canvas, line1, (8, 24), scale=.54, bg=(20, 20, 20))
    availability = ("FER " + ("ON" if state.expression_enabled and expr_predictor else "OFF") +
                    " | AGE " + ("ON" if state.age_enabled and age_predictor else "N/A") +
                    " | GENDER " + ("ON" if state.gender_enabled and gender_predictor else "N/A"))
    _clamped_text(canvas, availability, (8, 46), scale=.49)
    if resource_text:
        _clamped_text(canvas, resource_text, (8, 67), scale=.45)
    if state.show_help:
        _clamped_text(canvas, "Q/Esc quit | P pause | E expression | K landmarks | H help", (8, h - 10), scale=.46)
    return canvas


def maybe_resources(expr_predictor, *, show=False):
    if not show:
        return ""
    fragments = []
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        fragments.append(f"RAM(process): {proc.memory_info().rss/(1024**2):.0f} MB")
    except ImportError:
        pass
    if expr_predictor is not None and expr_predictor.device == "cuda":
        try:
            import torch
            fragments.append(f"Torch VRAM(reserved): {torch.cuda.memory_reserved()/(1024**2):.0f} MB")
        except (RuntimeError, ImportError):
            pass
    return " | ".join(fragments)


def run(args):
    from scrfd_detector import SCRFDDetector
    from expression_dinov2 import ExpressionPredictor

    print("[Init] SCRFD...", flush=True)
    detector = SCRFDDetector(
        device=args.detector_device,
        det_size=args.det_size,
        threshold=args.det_threshold,
        align_size=args.align_size,
        min_face_size=args.min_face_size,
    )
    print("[Init] Detector providers:", detector.providers, flush=True)

    expr_predictor = None
    if not args.no_expression:
        print("[Init] DINOv2 expressions (local checkpoint)...", flush=True)
        model_path = Path(args.expression_model_dir)
        if not model_path.exists() and not model_path.is_absolute():
            model_path = Path(__file__).resolve().parent / model_path
        if not (model_path / "model_info.json").is_file():
            raise FileNotFoundError(
                f"Fine-tuned FER model not found: {model_path}. "
                "Extract finetuned_fer into models/finetuned_fer or pass "
                "--expression-model-dir with the correct location."
            )
        expr_predictor = ExpressionPredictor(model_path, args.device)
        print("[Init] FER device:", expr_predictor.device, flush=True)
        print("[Init] Classes:", ", ".join(expr_predictor.classes), flush=True)

    age_predictor = load_plugin(args.age_plugin, args.age_model_dir, args.device)
    gender_predictor = load_plugin(args.gender_plugin, args.gender_model_dir, args.device)
    if age_predictor is None:
        print("[Info] No age model supplied; age estimation is disabled.", flush=True)
    if gender_predictor is None:
        print("[Info] No gender model supplied; gender label prediction is disabled.", flush=True)

    state = RuntimeState(
        expression_enabled=expr_predictor is not None,
        age_enabled=age_predictor is not None,
        gender_enabled=gender_predictor is not None,
        show_landmarks=args.landmarks,
        show_help=True,
    )

    print(f"[Init] Opening: {args.source}", flush=True)
    cap = open_capture(args.source, args.width, args.height)
    try:
        cv2.namedWindow("CVC Assignment 3 | SCRFD + DINOv2 expressions", cv2.WINDOW_NORMAL)
    except cv2.error as exc:
        cap.release()
        raise RuntimeError(
            "OpenCV has no GUI support. You may have installed a '-headless' "
            "OpenCV package. For webcam display, install a GUI-enabled "
            "opencv-python package in your environment."
        ) from exc
    stats_fp = None
    log = None
    count = 0
    fps_window = deque(maxlen=30)
    last_frame = None
    resource_text = ""
    try:
        if args.stats_csv:
            csv_path = Path(args.stats_csv)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            stats_fp = csv_path.open("w", encoding="utf-8", newline="")
            log = csv.DictWriter(stats_fp, fieldnames=[
                "frame", "unix_time", "faces_detected", "faces_analysed",
                "fps", "capture_ms", "detection_ms", "attribute_ms", "pipeline_ms",
                "frame_total_ms", "expression_enabled", "age_enabled", "gender_enabled"
            ])
            log.writeheader()
        print("[Controls] Q/Esc exit | P pause | E expressions | K landmarks | H help", flush=True)
        while True:
            iteration_start = time.perf_counter()
            if not state.paused:
                t_capture = time.perf_counter()
                success, frame = cap.read()
                capture_ms = (time.perf_counter() - t_capture) * 1000.0
                if not success or frame is None:
                    print("[Info] End of video / camera read failure.", flush=True)
                    break
                if args.mirror and isinstance(parse_source(args.source), int):
                    frame = cv2.flip(frame, 1)
                count += 1
                analysis_this_frame = count % args.analysis_every == 0
                annotated, faces, metric = analyse_frame(
                    frame, detector,
                    expr_predictor=expr_predictor,
                    age_predictor=age_predictor,
                    gender_predictor=gender_predictor,
                    state=state,
                    analysis_this_frame=analysis_this_frame,
                    top_k=args.top_k,
                    expression_threshold=args.expression_threshold,
                )
                elapsed = time.perf_counter() - iteration_start
                fps_window.append(max(elapsed, 1e-8))
                fps = len(fps_window) / sum(fps_window)
                if count % 15 == 1:
                    resource_text = maybe_resources(expr_predictor, show=args.resource_monitor)
                last_frame = draw_status(
                    annotated, fps=fps, metrics=metric, state=state,
                    expr_predictor=expr_predictor, age_predictor=age_predictor,
                    gender_predictor=gender_predictor, source=args.source,
                    resource_text=resource_text,
                )
                if log:
                    log.writerow({
                        "frame": count, "unix_time": f"{time.time():.3f}",
                        "faces_detected": metric["n_faces"],
                        "faces_analysed": metric["n_analysed"],
                        "fps": f"{fps:.3f}", "capture_ms": f"{capture_ms:.2f}",
                        "detection_ms": f"{metric['detection_ms']:.2f}",
                        "attribute_ms": f"{metric['attribute_ms']:.2f}",
                        "pipeline_ms": f"{metric['pipeline_ms']:.2f}",
                        "frame_total_ms": f"{1000*elapsed:.2f}",
                        "expression_enabled": int(state.expression_enabled),
                        "age_enabled": int(state.age_enabled),
                        "gender_enabled": int(state.gender_enabled),
                    })
                    if count % 60 == 0:
                        stats_fp.flush()
            if last_frame is not None:
                cv2.imshow("CVC Assignment 3 | SCRFD + DINOv2 expressions", last_frame)
            key = cv2.waitKey(35 if state.paused else 1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                state.paused = not state.paused
            elif key == ord("e") and expr_predictor is not None:
                state.expression_enabled = not state.expression_enabled
            elif key == ord("a"):
                if age_predictor is None:
                    print("[Info] Age classifier not yet installed.", flush=True)
                else:
                    state.age_enabled = not state.age_enabled
            elif key == ord("g"):
                if gender_predictor is None:
                    print("[Info] Gender classifier not yet installed.", flush=True)
                else:
                    state.gender_enabled = not state.gender_enabled
            elif key == ord("k"):
                state.show_landmarks = not state.show_landmarks
            elif key == ord("h"):
                state.show_help = not state.show_help
        if fps_window:
            print(f"[End] Frames: {count}; last-window FPS: {len(fps_window)/sum(fps_window):.2f}", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if stats_fp:
            stats_fp.close()


def cli():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", default="0", help="Camera index (0/1/...) or a local video file")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True,
                   help="Mirror live webcam for more natural display")
    p.add_argument("--detector-device", choices=("auto", "cpu", "cuda"), default="cpu",
                   help="SCRFD provider (CPU default matches user's previous script)")
    p.add_argument("--det-size", type=int, default=640)
    p.add_argument("--det-threshold", type=float, default=.5)
    p.add_argument("--align-size", choices=(112, 224), type=int, default=224)
    p.add_argument("--min-face-size", type=int, default=48,
                   help="Skip expression prediction for faces smaller than this (pixels)")
    p.add_argument("--expression-model-dir", default="models/finetuned_fer")
    p.add_argument("--no-expression", action="store_true", help="Run only the detector")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="PyTorch device for all available attribute classifiers")
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--expression-threshold", type=float, default=.40,
                   help="Below this predicted probability show 'uncertain' (not calibrated)")
    p.add_argument("--analysis-every", type=int, default=1,
                   help="Classify on each Nth frame; no labels retained on skipped frames (no tracking)")
    p.add_argument("--landmarks", action="store_true")
    p.add_argument("--age-plugin", default=None, help="Optional independent age predictor module:Class")
    p.add_argument("--age-model-dir", default=None)
    p.add_argument("--gender-plugin", default=None, help="Optional independent dataset-defined gender module:Class")
    p.add_argument("--gender-model-dir", default=None)
    p.add_argument("--stats-csv", default=None,
                   help="Optional CSV with timing only; no face crops, identities or video")
    p.add_argument("--resource-monitor", action="store_true",
                   help="Show process RAM and PyTorch reserved VRAM (not overall GPU load)")
    a = p.parse_args()
    if a.analysis_every < 1:
        p.error("--analysis-every must be >= 1")
    if a.top_k < 1 or a.top_k > 7:
        p.error("--top-k must be 1..7")
    if not 0 <= a.expression_threshold <= 1:
        p.error("--expression-threshold must be in [0,1]")
    run(a)


if __name__ == "__main__":
    cli()
