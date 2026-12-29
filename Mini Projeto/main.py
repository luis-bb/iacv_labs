"""Tarefas 1–3. Configuração da cena, deteção e seguimento de veículos."""
from argparse import ArgumentParser
from dataclasses import asdict
import csv
import json
import os
from pathlib import Path
import sys

# Manter a pasta de código limpa ao executar diretamente.
if __name__ == "__main__":
    sys.dont_write_bytecode = True

import cv2 as cv
import numpy as np

from roundabout.refinement import background, refine, remove_shadow_tracks
from roundabout.motion import Motion
from roundabout.detection import Detector, Detection, detect_video
from roundabout.draw import Trails, draw_detections, encoder, map_tracks, scene_image, timeline
from roundabout.scene import Scene, project
from roundabout.tracking import Tracker, color, reconnect


def save_tracks(path, tracks, matrices, fps):
    with path.open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file)
        out.writerow(["track_id", "frame", "time_s", "source", "class_id", "label", "confidence",
                      "cx", "cy", "w", "h", "angle_rad", "ref_x", "ref_y", "detector"])
        for t in sorted(tracks, key=lambda x: x.id):
            for s in t.samples:
                d = project(s.box, cv.invertAffineTransform(matrices[s.frame]))
                out.writerow([t.id, s.frame, f"{s.frame/fps:.6f}",
                              "observed" if s.observed else d.origin, d.class_id, d.label,
                              f"{d.score:.5f}" if s.observed and d.origin != "foreground" else "",
                              *[round(v, 5) for v in (d.cx, d.cy, d.w, d.h, d.angle, s.box.cx, s.box.cy)],
                              d.origin if s.observed else ""])


def render(video, folder, info, tracks, matrices, detections, high, write_video):
    cap = cv.VideoCapture(str(video))
    fps = info["fps"]
    size = info["width"], info["height"]
    trails = Trails(fps)
    rows = timeline(tracks)
    n = info["frames"]
    preview = min(n - 1, round(n * .47))
    try:
        if write_video:
            with encoder(folder / "detections.mp4", size, fps) as det, encoder(folder / "tracking.mp4", size, fps) as mot:
                for i in range(n):
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Falha de leitura no frame {i}")
                    boxes = draw_detections(frame.copy(), detections[i], i, fps, high)
                    tracked = trails.draw(frame, rows[i], cv.invertAffineTransform(matrices[i]), i)
                    det.send(boxes)
                    mot.send(tracked)
                    if i == preview:
                        cv.imwrite(str(folder / "detections.jpg"), boxes)
                        cv.imwrite(str(folder / "tracking.jpg"), tracked)
        else:
            cap.set(cv.CAP_PROP_POS_FRAMES, preview)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Falha de leitura no frame {preview}")
            for i in range(max(0, preview - round(fps*2.5)), preview):
                for tid, s in rows[i]:
                    trails.history[tid].append([s.box.cx, s.box.cy])
            cv.imwrite(str(folder / "detections.jpg"),
                       draw_detections(frame.copy(), detections[preview], preview, fps, high))
            cv.imwrite(str(folder / "tracking.jpg"),
                       trails.draw(frame, rows[preview], cv.invertAffineTransform(matrices[preview]), preview))
    finally:
        cap.release()


def read_detections(folder, info, origin):
    meta = json.loads((folder / "video.json").read_text(encoding="utf-8"))
    if any(meta[k] != info[k] for k in ("video", "frames", "height", "width", "fps", "weights", "low")):
        raise ValueError(f"Cache incompatível em {folder}")
    boxes = []
    with (folder / "detections.jsonl").open(encoding="utf-8") as file:
        for i, record in enumerate(map(json.loads, file)):
            if record["frame"] != i:
                raise ValueError(f"Cache fora de ordem em {folder}, fotograma {i}")
            boxes.append([Detection(**{**d, "origin": origin}) for d in record["detections"]])
    if len(boxes) != info["frames"]:
        raise ValueError(f"Cache incompleta em {folder}")
    return boxes


def save_frames(path, detections, fps):
    with path.open("w", encoding="utf-8") as output:
        for i, boxes in enumerate(detections):
            output.write(json.dumps(dict(frame=i, time_s=i/fps,
                                         detections=[asdict(d) for d in boxes])) + "\n")


def process(video, folder, config, high, gap, write_video, auxiliary):
    info = json.loads((folder / "video.json").read_text(encoding="utf-8"))
    fps, n = info["fps"], info["frames"]
    raw = read_detections(folder, info, "yolo")
    if auxiliary:
        aux = folder / "auxiliary"
        other = json.loads((aux / "video.json").read_text(encoding="utf-8"))
        if any(other[k] != v for k, v in auxiliary.items()):
            raise ValueError("A configuração da segunda escala mudou. Repetir sem --reuse.")
        for boxes, extra in zip(raw, read_detections(aux, info, "auxiliary")):
            boxes.extend(extra)
    cap = cv.VideoCapture(str(video))
    try:
        ok, first = cap.read()
        if (not ok or info["video"] != video.name
                or first.shape[1::-1] != (info["width"], info["height"])):
            raise ValueError("Vídeo incompatível com a cache de deteções.")
        scene = Scene(config, first)
        cv.imwrite(str(folder / "scene.jpg"), scene_image(first, scene))
        matrices = [np.eye(2, 3)] * n
        if scene.stabilize:
            for i in range(1, n):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Falta o fotograma {i}")
                matrices[i] = scene.align(frame)
    finally:
        cap.release()
    bg = background(video, matrices)
    tracker = Tracker(fps, high, gap)
    motion = Motion()
    candidates = []
    cap = cv.VideoCapture(str(video))
    try:
        for i, (matrix, boxes) in enumerate(zip(matrices, raw)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Falha de leitura no fotograma {i}")
            selected = refine(frame, matrix, bg, scene, boxes)
            candidates.append(selected)
            motion.begin(frame, matrix)
            tracker.step(i, [(project(d, matrix), color(frame, d)) for d in selected], motion)
    finally:
        cap.release()
    tracks = [t for t in tracker.confirmed if t.reliable(fps, n)]
    tracks = remove_shadow_tracks(tracks, scene.config.get("shadow_direction"),
                                  scene.config.get("car_length"))
    tracks = reconnect(tracks, tracker.max_gap, scene.contains)
    # Cada caixa mostrada no vídeo de deteção tem suporte temporal. Nunca
    # contabilizar os pontos interpolados pelo seguidor como deteções.
    accepted = [[] for _ in range(n)]
    for track in tracks:
        for s in track.samples:
            if s.observed:
                accepted[s.frame].append(project(s.box, cv.invertAffineTransform(matrices[s.frame])))
    save_frames(folder / "candidates.jsonl", candidates, fps)
    save_frames(folder / "filtered.jsonl", accepted, fps)
    save_tracks(folder / "tracks.csv", tracks, matrices, fps)
    np.savetxt(folder / "alignment.csv", np.array(matrices).reshape(-1, 6), delimiter=",",
               header="m00,m01,m02,m10,m11,m12", comments="", fmt="%.9f")
    cv.imwrite(str(folder / "trajectories.jpg"), map_tracks(first, tracks))
    stats = dict(high=high, max_gap_frames=tracker.max_gap, alignment_fallbacks=scene.failed,
                 auxiliary=auxiliary, candidates_roi=sum(map(len, candidates)),
                 confirmed_tracks=len(tracks), observed=sum(t.hits for t in tracks),
                 flow=sum(s.box.origin == "flow" for t in tracks for s in t.samples),
                 interpolated=sum(s.box.origin == "interpolated" for t in tracks for s in t.samples))
    print(video.name, stats, flush=True)
    (folder / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    render(video, folder, info, tracks, matrices, accepted, high, write_video)


def main():
    # Os caminhos predefinidos pertencem sempre à cópia que está a ser executada.
    root = Path(__file__).resolve().parent
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / ".ultralytics"))
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="*", type=Path, help="Omitir para as três sequências configuradas")
    parser.add_argument("--config", type=Path, help="Configuração de um único vídeo")
    parser.add_argument("--results", type=Path, help="Diretório de saída")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--variant", choices=["base", "ra", "mix", "b", "c", "d", "e"], default="base",
                        help="base = DOTA, ra/mix = primeiro ensaio, b/c/d/e = treino alargado")
    choice.add_argument("--weights", type=Path, help="Pesos alternativos")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--device", help="cpu ou índice CUDA, p. ex. 0")
    parser.add_argument("--low", type=float, default=.10)
    parser.add_argument("--high", type=float, default=.30)
    parser.add_argument("--gap", type=float, default=.5, help="Lacuna máxima em segundos")
    parser.add_argument("--limit", type=int, help="Processar apenas os primeiros N frames")
    parser.add_argument("--single", action="store_true", help="Usar apenas a escala principal")
    parser.add_argument("--reuse", action="store_true", help="Reutilizar os JSONL existentes")
    parser.add_argument("--no-video", action="store_true", help="Gerar só os dados e imagens estáticas")
    args = parser.parse_args()
    suffix = "" if args.variant == "base" else "-" + args.variant
    if args.weights is None:
        args.weights = root / "models" / f"yolo11s-obb{suffix}.pt"
    else:
        suffix = "-" + args.weights.stem
    if args.results is None:
        args.results = root / ("results" + suffix)
    videos = args.videos or [root / f"data/videos/video_{i:03d}.mp4" for i in (0, 5, 11)]
    if not (0 <= args.low <= args.high <= 1 and args.gap >= 0 and args.size > 0):
        parser.error("Parâmetros inválidos")
    if args.reuse and args.limit is not None:
        parser.error("--reuse usa todos os frames já processados. Não combinar com --limit.")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit tem de ser positivo")
    if args.config and len(videos) != 1:
        parser.error("--config requer um único vídeo")
    if not args.reuse and not args.weights.is_file():
        parser.error(f"Modelo em falta em {args.weights}. Verifica a pasta models ou usa --weights.")
    for video in videos:
        if not video.is_file():
            parser.error(f"Vídeo em falta em {video}. Verifica a pasta data/videos ou o caminho indicado.")
    cv.setNumThreads(3)
    detector = None
    for video in videos:
        config = args.config or root / "configs" / (video.stem + ".json")
        if not config.is_file():
            parser.error(f"Configuração em falta: {config}")
        folder = args.results / video.stem
        auxiliary = json.loads(config.read_text(encoding="utf-8")).get("auxiliary")
        if args.reuse and (folder / "video.json").exists():
            cached_weights = json.loads((folder / "video.json").read_text())["weights"]
            if cached_weights != args.weights.name:
                parser.error("Modelo diferente do usado na cache. Verifica --variant e --results.")
        else:
            cached_weights = args.weights.name
        if args.single or cached_weights not in {"yolo11s-obb.pt", "yolo11s-obb-ra.pt", "yolo11s-obb-mix.pt",
                                                   *(f"yolo11s-obb-{k}.pt" for k in "bcde")}:
            auxiliary = None
        if not args.reuse:
            if detector is None:
                detector = Detector(args.weights, args.size, args.device, args.low)
            detector.size = args.size
            detect_video(video, folder, detector, args.limit)
            if auxiliary:
                detector.size = auxiliary["size"]
                detect_video(video, folder / "auxiliary", detector, args.limit, auxiliary["gamma"])
        elif not (folder / "detections.jsonl").exists():
            parser.error(f"Sem deteções em {folder}. Executa primeiro sem --reuse.")
        elif auxiliary and not (folder / "auxiliary" / "detections.jsonl").exists():
            parser.error("Falta a segunda escala. Repete sem --reuse ou usa --reuse --single.")
        elif json.loads((folder / "video.json").read_text())["low"] > args.high:
            parser.error("--high não pode ser inferior ao limiar usado na deteção")
        process(video, folder, config, args.high, args.gap, not args.no_video, auxiliary)


if __name__ == "__main__":
    main()
