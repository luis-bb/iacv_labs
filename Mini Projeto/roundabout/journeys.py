"""Tarefa 4. Cruzamentos de linhas e percursos a partir do CSV de seguimento."""

import csv
import json
import math
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path


MAX_GAP_S = 0.5  # mesmo limite por omissão do seguimento
SHORT_EXCURSION_S = 0.2


@dataclass(frozen=True)
class Position:
    frame: int
    time: float
    x: float
    y: float


@dataclass(frozen=True)
class Crossing:
    gate: str
    kind: str
    frame: int
    time: float
    gap: bool


def read_tracks(path):
    """Manter todos os IDs, mas usar apenas centros observados no referencial da cena."""
    tracks = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            points = tracks[int(row["track_id"])]
            if row["source"] == "observed":
                points.append(Position(int(row["frame"]), float(row["time_s"]),
                                       float(row["ref_x"]), float(row["ref_y"])))
    for points in tracks.values():
        points.sort(key=lambda p: p.frame)
    return tracks


def crossings(points, gate, kind, line, centre, margin):
    """Confirmar a passagem só depois de sair da faixa de tolerância."""
    (ax, ay), (bx, by) = line
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)

    def distance(x, y):
        return (dx * (y - ay) - dy * (x - ax)) / length

    # O lado da ilha é o destino na entrada e a origem na saída.
    inside = distance(*centre)
    if inside == 0:
        raise ValueError(f"Linha {gate}/{kind} alinhada com o centro da ilha")
    direction = math.copysign(1, inside)
    if kind == "exit":
        direction = -direction

    ready = False
    candidate = None
    for p, q in pairwise(points):
        before = direction * distance(p.x, p.y)
        after = direction * distance(q.x, q.y)
        if q.time - p.time > MAX_GAP_S:
            ready = False
            candidate = None
            continue
        if before <= -margin:
            ready = True
        if after < 0:
            candidate = None
        if ready and before < 0 <= after:
            # Interpolar o instante e verificar se o ponto fica entre os extremos.
            fraction = -before / (after - before)
            x = p.x + fraction * (q.x - p.x)
            y = p.y + fraction * (q.y - p.y)
            along = (x - ax) * dx + (y - ay) * dy
            if 0 <= along <= dx * dx + dy * dy:
                time = p.time + fraction * (q.time - p.time)
                candidate = Crossing(gate, kind, q.frame, time, q.frame > p.frame + 1)
        if after >= margin:
            if candidate:
                yield candidate
            ready = False
            candidate = None


def analyse(points, scene):
    """Ordenar os cruzamentos de todas as linhas de um percurso."""
    margin = 0.05 * scene["car_length"]
    events = []
    for gate, lanes in scene["gates"].items():
        for kind, line in lanes.items():
            events.extend(crossings(points, gate, kind, line, scene["island"][:2], margin))
    events.sort(key=lambda event: event.time)
    return events


def sustained_entry(entries, departure, points, scene):
    """Separar oscilações breves de uma entrada sustentada no mesmo acesso."""
    if any(entry.gate != entries[0].gate or entry.gap for entry in entries):
        return False
    (ax, ay), (bx, by) = scene["gates"][entries[0].gate]["entry"]
    dx, dy = bx - ax, by - ay
    ix, iy = scene["island"][:2]
    sign = math.copysign(1, dx * (iy - ay) - dy * (ix - ax))
    length = math.hypot(dx, dy)

    def distance(point):
        return sign * (dx * (point.y - ay) - dy * (point.x - ax)) / length

    for entry, next_entry in pairwise(entries):
        follow = [p for p in points if entry.time <= p.time < next_entry.time]
        if not follow or any(q.time - p.time > SHORT_EXCURSION_S for p, q in pairwise(follow)):
            return False
        retreat = next((p for p in follow if distance(p) < 0), None)
        if retreat is None or retreat.time - entry.time > SHORT_EXCURSION_S:
            return False
        if any(distance(p) >= scene["car_length"] for p in follow if p.time < retreat.time):
            return False

    last = entries[-1]
    previous_time = last.time
    for point in points:
        if not last.time <= point.time < departure.time:
            continue
        if point.time - previous_time > SHORT_EXCURSION_S or distance(point) < 0:
            break
        if point.time - last.time >= SHORT_EXCURSION_S and distance(point) >= scene["car_length"]:
            return True
        previous_time = point.time
    return False


def journey(events, points, scene=None):
    """Nunca atribuir uma duração a um percurso incompleto ou contraditório."""
    kinds = [event.kind for event in events]
    if not events:
        return "unknown", None, None
    if kinds == ["entry"]:
        return "entry_only", events[0], None
    if kinds == ["exit"]:
        return "exit_only", None, events[0]
    if kinds[-1] == "exit" and kinds[:-1] and all(kind == "entry" for kind in kinds[:-1]):
        start, end = events[-2:]
        if start.time >= end.time:
            return "ambiguous", None, None
        recovered = len(events) > 2
        if recovered and (scene is None or not sustained_entry(events[:-1], end, points, scene)):
            return "ambiguous", None, None
        for p, q in pairwise(points):
            if start.time <= p.time and q.time <= end.time and q.time - p.time > MAX_GAP_S:
                return "ambiguous", None, None
        return ("complete_recovered" if recovered else "complete"), start, end
    return "ambiguous", None, None


def gate_fields(event):
    return (event.gate, round(event.time, 6)) if event else (None, None)


def process(tracks_path, config_path, output):
    scene = json.loads(config_path.read_text(encoding="utf-8"))
    tracks = read_tracks(tracks_path)
    output.mkdir(parents=True, exist_ok=True)
    with (
        (output / "events.csv").open("w", newline="", encoding="utf-8") as events_file,
        (output / "journeys.csv").open("w", newline="", encoding="utf-8") as journeys_file,
    ):
        events_csv = csv.writer(events_file)
        journeys_csv = csv.writer(journeys_file)
        events_csv.writerow(["track_id", "gate", "kind", "frame", "time_s", "gap"])
        journeys_csv.writerow(["track_id", "status", "entry_gate", "entry_s",
                               "exit_gate", "exit_s", "travel_s"])
        for tid, points in sorted(tracks.items()):
            events = analyse(points, scene)
            for event in events:
                events_csv.writerow([tid, event.gate, event.kind, event.frame,
                                     round(event.time, 6), int(event.gap)])
            status, entry, departure = journey(events, points, scene)
            travel = round(departure.time - entry.time, 6) if entry and departure else None
            journeys_csv.writerow([tid, status, *gate_fields(entry), *gate_fields(departure), travel])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tracks", type=Path, help="CSV produzido por save_tracks")
    parser.add_argument("config", type=Path, help="JSON da mesma cena")
    parser.add_argument("--output", type=Path, help="Pasta de destino (por omissão, a do CSV)")
    args = parser.parse_args()
    process(args.tracks, args.config, args.output or args.tracks.parent)
