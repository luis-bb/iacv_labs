"""Tarefa 5. Contagens por acesso, percursos e espera antes da entrada."""

import csv
import json
import math
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import mean

from .journeys import read_tracks


WINDOW_S = 0.5
SLOW_SPEED = 0.5  # comprimentos de carro por segundo
MAX_GAP_S = 0.2  # uma lacuna maior pode esconder uma parte importante da janela


def unique_gates(events):
    """Cada ID conta uma vez por sentido. Acessos contraditórios ficam por resolver."""
    gates = defaultdict(set)
    for event in events:
        gates[event["track_id"], event["kind"]].add(event["gate"])
    return {key: next(iter(names)) for key, names in gates.items() if len(names) == 1}


def waiting_time(points, entry, line, length):
    """Estimar a espera no último comprimento de carro antes da linha."""
    (ax, ay), (bx, by) = line
    width = math.dist(line[0], line[1])

    def distance(p):
        return abs((bx - ax) * (p.y - ay) - (by - ay) * (p.x - ax)) / width

    # Recuar da entrada até observar o limite exterior da zona.
    approach = []
    for point in reversed(points):
        if point.time > entry:
            continue
        if distance(point) >= length:
            outside_time = point.time
            break
        approach.append(point)
    else:
        return None, "partial"

    approach.reverse()
    times = [outside_time] + [q.time for q in approach] + [entry]
    if any(round(b - a, 6) > MAX_GAP_S for a, b in pairwise(times)):
        return None, "gap"

    # Primeira janela de meio segundo com deslocamento médio suficientemente baixo.
    end = 0
    for start in approach:
        while end < len(approach) and approach[end].time - start.time < WINDOW_S:
            end += 1
        if end == len(approach):
            break
        stop = approach[end]
        speed = math.hypot(stop.x - start.x, stop.y - start.y) / (stop.time - start.time)
        if speed <= SLOW_SPEED * length:
            return round(entry - start.time, 6), "waiting"
    return 0.0, "free"


def summarise(scene, tracks, events, journeys):
    gates = unique_gates(events)
    if any(gate not in scene["gates"] for gate in gates.values()):
        raise ValueError("Acesso desconhecido. Verifica o JSON da cena.")
    counts = Counter((gate, kind) for (_, kind), gate in gates.items())
    waits = defaultdict(list)
    vehicles = []
    for row in journeys:
        tid = row["track_id"]
        entry = gates.get((tid, "entry"))
        departure = gates.get((tid, "exit"))
        wait = None
        reason = "ambiguous" if row["status"] == "ambiguous" else "no_entry"
        if row["status"] == "complete_recovered":
            # A entrada sustentada permite medir o percurso. As oscilações anteriores
            # tornam pouco fiável a velocidade usada para estimar a espera.
            reason = "unstable_approach"
        elif entry and row["entry_s"]:
            line = scene["gates"][entry]["entry"]
            wait, reason = waiting_time(tracks[int(tid)], float(row["entry_s"]),
                                        line, scene["car_length"])
            if wait is not None:
                waits[entry].append(wait)
        vehicles.append({**row, "entry_gate": entry, "exit_gate": departure,
                         "wait_s": wait, "wait_status": reason})

    totals = []
    for gate in scene["gates"]:
        values = waits[gate]
        totals.append({"gate": gate, "entries": counts[gate, "entry"],
                       "exits": counts[gate, "exit"], "wait_samples": len(values),
                       "mean_wait_s": round(mean(values), 6) if values else None})
    return totals, vehicles


def process(folder, config):
    scene = json.loads(config.read_text(encoding="utf-8"))
    metadata = folder / "video.json"
    if metadata.exists():
        video = json.loads(metadata.read_text(encoding="utf-8"))["video"]
        if Path(video).stem != config.stem:
            raise ValueError(f"O vídeo {video} não corresponde a {config.name}")
    tracks = read_tracks(folder / "tracks.csv")
    with (folder / "events.csv").open(newline="", encoding="utf-8") as file:
        events = list(csv.DictReader(file))
    with (folder / "journeys.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames + ["wait_s", "wait_status"]
        totals, vehicles = summarise(scene, tracks, events, reader)

    by_id = {v["track_id"]: v for v in vehicles}
    if set(by_id) != {str(tid) for tid in tracks} or len(by_id) != len(vehicles):
        raise ValueError("Os IDs de tracks.csv e journeys.csv não coincidem.")

    with (folder / "gates.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=totals[0].keys())
        writer.writeheader()
        writer.writerows(totals)
    with (folder / "vehicles.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(vehicles)

    # Preservar a trajetória completa, incluindo posições estimadas pelo seguidor.
    with (
        (folder / "tracks.csv").open(newline="", encoding="utf-8") as source,
        (folder / "trajectories.csv").open("w", newline="", encoding="utf-8") as output,
    ):
        writer = csv.writer(output)
        writer.writerow(["track_id", "frame", "time_s", "ref_x", "ref_y", "source",
                         "entry_gate", "exit_gate", "travel_s"])
        for row in csv.DictReader(source):
            vehicle = by_id[row["track_id"]]
            writer.writerow([row["track_id"], row["frame"], row["time_s"], row["ref_x"],
                             row["ref_y"], row["source"], vehicle["entry_gate"],
                             vehicle["exit_gate"], vehicle["travel_s"]])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Pasta com tracks.csv, events.csv e journeys.csv")
    parser.add_argument("config", type=Path, help="JSON da mesma cena")
    args = parser.parse_args()
    process(args.folder, args.config)
