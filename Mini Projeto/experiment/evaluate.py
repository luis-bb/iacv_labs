"""Tarefa 6. Comparar a execução completa com as anotações locais."""

import csv
import json
import math
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import mean

import cv2 as cv
import numpy as np

from roundabout.detection import Detection
from roundabout.scene import Scene, project
from roundabout.journeys import read_tracks
from .reference_metrics import match, read_labels


# No vídeo com movimento de câmara, a revisão visual abrange duas faixas.
WINDOWS = {
    ("SO", "entry"): [(0, 134), (640, 845)],
    ("SE", "exit"): [(90, 190), (640, 845)],
}
EXIT_LINE_FIELDS = ("video", "track_id", "gate", "frame", "beyond_px")


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields or rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def detection(folder, scene):
    """Usar o mesmo recorte e o mesmo emparelhamento da avaliação inicial."""
    matrices = np.loadtxt(folder / "alignment.csv", delimiter=",", skiprows=1).reshape(-1, 2, 3)
    margin = scene.config["eval_border"]
    w, h = scene.config["size"]
    frames = {}
    for group in ("vehicles", "additional", "check"):
        frames.update(read_labels(Path("annotations") / f"{group}.csv")[folder.name])

    counts = np.zeros(3, dtype=int)
    with (folder / "filtered.jsonl").open(encoding="utf-8") as file:
        for record in map(json.loads, file):
            frame = record["frame"]
            if frame not in frames:
                continue

            def inside(box):
                return (margin <= box.cx < w - margin and margin <= box.cy < h - margin
                        and scene.contains(project(box, matrices[frame])))

            gt = list(filter(inside, frames[frame]))
            boxes = [Detection(**d) for d in record["detections"]]
            result, _ = match(gt, list(filter(inside, boxes)), oriented=True)
            counts += result[:3].astype(int)
    tp, fp, fn = counts
    return dict(video=folder.name, frames=len(frames), tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp), recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn))


def continuity(folder):
    """ID do centro mais próximo, desde que esteja no raio anotado."""
    frames = defaultdict(list)
    for row in read(folder / "tracks.csv"):
        frames[row["frame"]].append(row)
    checks = []
    refs = read(Path("annotations/continuity.csv")) + read(Path("annotations/continuity_review.csv"))
    for ref in refs:
        if ref["video"] != folder.name:
            continue
        def distance(row):
            return math.hypot(float(row["cx"]) - float(ref["cx"]),
                              float(row["cy"]) - float(ref["cy"]))

        best = min(frames[ref["frame"]], key=distance, default=None)
        found = best and distance(best) <= float(ref["radius"])
        checks.append(dict(video=folder.name, case=ref["case"], frame=ref["frame"],
                           track_id=best["track_id"] if found else None,
                           error_px=round(distance(best), 2) if found else None,
                           source=best["source"] if found else ""))
    return checks


def continuity_summary(checks):
    groups = defaultdict(list)
    for check in checks:
        groups[check["video"], check["case"]].append(check)
    for (video, case), group in groups.items():
        group.sort(key=lambda row: int(row["frame"]))
        ids = [row["track_id"] for row in group]
        matched = [row for row in group if row["track_id"] is not None]
        yield dict(video=video, case=case, checkpoints=len(group), matched=len(matched),
                   observed=sum(row["source"] == "observed" for row in matched),
                   id_changes=sum(a is not None and b is not None and a != b
                                  for a, b in pairwise(ids)),
                   stable=int(len(set(ids)) == 1 and len(matched) == len(group)),
                   max_error_px=max((row["error_px"] for row in matched), default=None))


def counts(folder, refs):
    """Comparar os dois sentidos em separado, incluindo acessos sem tráfego."""
    expected = Counter()
    for ref in refs:
        for kind in ("entry", "exit"):
            if ref[kind + "_gate"]:
                expected[ref[kind + "_gate"], kind] += 1

    actual = {}
    if folder.name == "video_000":
        events = read(folder / "events.csv")
        for key, windows in WINDOWS.items():
            actual[key] = len({e["track_id"] for e in events
                               if (e["gate"], e["kind"]) == key
                               and any(a <= int(e["frame"]) <= b for a, b in windows)})
    else:
        for row in read(folder / "gates.csv"):
            actual[row["gate"], "entry"] = int(row["entries"])
            actual[row["gate"], "exit"] = int(row["exits"])
    return [dict(video=folder.name, gate=gate, kind=kind, reference=expected[gate, kind],
                 predicted=n, error=n - expected[gate, kind]) for (gate, kind), n in actual.items()]


def compare(folder, refs, fps):
    """A referência identifica o veículo na execução revista. Não inferir o ID pelo acesso."""
    vehicles = {row["track_id"]: row for row in read(folder / "vehicles.csv")}
    for ref in refs:
        vehicle = vehicles[ref["track_id"]]
        start, end = ref["entry_frame"], ref["exit_frame"]
        travel = (int(end) - int(start)) / fps if start and end else None
        wait = None
        if ref["wait_start"]:
            wait = 0 if ref["wait_start"] == "free" else (int(start) - int(ref["wait_start"])) / fps
        result = dict(video=folder.name, track_id=ref["track_id"])
        for kind in ("entry", "exit"):
            gate = ref[kind + "_gate"]
            result[kind + "_ref"] = gate
            result[kind + "_pred"] = vehicle[kind + "_gate"] if gate else ""
        for key, value in (("travel", travel), ("wait", wait)):
            pred = vehicle[key + "_s"] if value is not None else ""
            result[key + "_ref"] = round(value, 6) if value is not None else ""
            result[key + "_pred"] = pred
            result[key + "_error"] = round(abs(float(pred) - value), 6) if pred else ""
        yield result


def missed_exits(folder, scene, cases):
    """Medir quanto falta ao segmento quando o centro cruza o seu prolongamento."""
    tracks = read_tracks(folder / "tracks.csv")
    for row in cases:
        gate = row["exit_ref"]
        if not gate or row["exit_pred"]:
            continue
        a, b = np.array(scene.gates[gate]["exit"], dtype=float)
        length = np.linalg.norm(b - a)
        axis = (b - a) / length
        normal = np.array([-axis[1], axis[0]])
        points = tracks[int(row["track_id"])]
        for p, q in pairwise(points):
            u, v = np.array([p.x, p.y]) - a, np.array([q.x, q.y]) - a
            d1, d2 = u @ normal, v @ normal
            if d1 * d2 < 0:
                along = (u + (v - u) * d1 / (d1 - d2)) @ axis
                yield dict(video=folder.name, track_id=row["track_id"], gate=gate,
                           frame=q.frame, beyond_px=round(max(0, -along, along - length), 2))


def waiting_by_gate(cases):
    """Comparar médias sobre os mesmos veículos em cada acesso."""
    groups = defaultdict(list)
    for row in cases:
        if row["wait_pred"] != "":
            groups[row["video"], row["entry_ref"]].append(row)
    for (name, gate), group in sorted(groups.items()):
        ref = mean(c["wait_ref"] for c in group)
        pred = mean(float(c["wait_pred"]) for c in group)
        yield dict(video=name, gate=gate, n=len(group), reference_s=round(ref, 6),
                   predicted_s=round(pred, 6), abs_error_s=round(abs(pred - ref), 6))


def waiting_review(folder, refs, fps):
    """Avaliar esperas adicionais sem alterar a referência de contagens."""
    vehicles = {row["track_id"]: row for row in read(folder / "vehicles.csv")}
    for ref in refs:
        vehicle = vehicles[ref["track_id"]]
        end = int(ref["entry_frame"])
        low = (end - int(ref["start_last"])) / fps
        high = (end - int(ref["start_first"])) / fps
        value = vehicle["wait_s"] if vehicle["entry_gate"] == ref["gate"] else ""
        pred = float(value) if value != "" else None
        yield dict(video=folder.name, track_id=ref["track_id"], gate=ref["gate"],
                   reference_min_s=round(low, 6), reference_max_s=round(high, 6),
                   predicted_s=pred, inside_interval=int(low <= pred <= high) if pred is not None else None,
                   midpoint_error_s=round(abs(pred - (low + high) / 2), 6) if pred is not None else None)


def evaluate(root, output):
    detections, checks, gates, cases, misses, waits = [], [], [], [], [], []
    labels = read(Path("annotations/traffic.csv"))
    wait_labels = read(Path("annotations/waiting_review.csv"))
    for name in sorted({r["video"] for r in labels}):
        folder = root / name
        info = json.loads((folder / "video.json").read_text(encoding="utf-8"))
        scene = Scene(f"configs/{name}.json", cv.imread(str(folder / "scene.jpg")))
        refs = [r for r in labels if r["video"] == name]
        detections.append(detection(folder, scene))
        checks.extend(continuity(folder))
        gates.extend(counts(folder, refs))
        sample = list(compare(folder, refs, info["fps"]))
        cases.extend(sample)
        misses.extend(missed_exits(folder, scene, sample))
        waits.extend(waiting_review(folder, [r for r in wait_labels if r["video"] == name], info["fps"]))

    output.mkdir(parents=True, exist_ok=True)
    save(output / "exit_lines.csv", misses, EXIT_LINE_FIELDS)
    tracked = list(continuity_summary(checks))
    for name, rows in (("detection", detections), ("continuity", checks),
                       ("continuity_summary", tracked), ("waiting_review", waits),
                       ("counts", gates), ("cases", cases),
                       ("waiting", list(waiting_by_gate(cases)))):
        save(output / f"{name}.csv", rows)

    tp, fp, fn = (sum(int(d[k]) for d in detections) for k in ("tp", "fp", "fn"))
    print(f"Deteção: {tp} TP, {fp} FP, {fn} FN, F1 {2 * tp / (2 * tp + fp + fn):.2%}")
    stable = sum(row["stable"] for row in tracked)
    print(f"Continuidade: {stable}/{len(tracked)} percursos, "
          f"{sum(row['matched'] for row in tracked)}/{len(checks)} pontos")
    for kind in ("entry", "exit"):
        sample = [c for c in cases if c[kind + "_ref"]]
        correct = sum(c[kind + "_ref"] == c[kind + "_pred"] for c in sample)
        print(f"{kind}: {correct}/{len(sample)} acessos corretos")
    count_mae = mean(abs(g["error"]) for g in gates)
    print(f"MAE das contagens: {count_mae:.4f}")
    for key in ("travel", "wait"):
        sample = [c for c in cases if c[key + "_ref"] != ""]
        errors = [c[key + "_error"] for c in sample if c[key + "_error"] != ""]
        if errors:
            print(f"{key}: MAE {mean(errors):.3f} s ({len(errors)}/{len(sample)})")
    extra_errors = [row["midpoint_error_s"] for row in waits if row["midpoint_error_s"] is not None]
    if extra_errors:
        print(f"Esperas adicionais: MAE {mean(extra_errors):.3f} s ({len(extra_errors)}/{len(waits)})")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("comparison/task6"))
    args = parser.parse_args()
    evaluate(args.results, args.output)
