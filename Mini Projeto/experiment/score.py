"""Compara a mesma amostra, usando IoU horizontal para as anotações públicas."""

from collections import defaultdict

from scipy.optimize import linear_sum_assignment

from roundabout.detection import Detection
from roundabout.motion import Motion
from roundabout.scene import Scene, project
from roundabout.tracking import Tracker, color, reconnect

from .finetune import Path, csv, cv, image, ious, json, np, records
from .predict import OUT, weights
from .reference_metrics import match, read_labels


def envelope(ds):
    corners = np.array([b.corners() for b in ds], dtype=np.float32).reshape(-1, 4, 2)
    return np.hstack((corners.min(1), corners.max(1)))


def drop_ignored(boxes, r):
    # Remover apenas propostas cobertas em mais de metade por uma zona ignorada,
    # sem retirar uma previsão que corresponde a um veículo avaliável.
    if not len(boxes) or not r["ignore"]:
        return np.ones(len(boxes), bool)
    ignored = np.asarray(r["ignore"])
    wh = np.maximum(
        0,
        np.minimum(boxes[:, None, 2:], ignored[:, 2:])
        - np.maximum(boxes[:, None, :2], ignored[:, :2]),
    )
    frac = wh.prod(2).max(1) / np.maximum(1, (boxes[:, 2:] - boxes[:, :2]).prod(1))
    return (frac <= 0.5) | (ious(boxes, np.asarray(r["boxes"])).max(1, initial=0) >= 0.5)


def count(gt, pred):
    mat = ious(gt, pred)
    score = (mat >= 0.5) * (1 + mat / (1 + len(gt)))
    row, col = linear_sum_assignment(score, maximize=True)
    tp = (mat[row, col] >= 0.5).sum()
    return np.array([tp, len(pred) - tp, len(gt) - tp])


def data():
    pred = defaultdict(dict)
    for r in map(json.loads, open(OUT / "predictions.jsonl")):
        pred[r["split"]][r["name"]] = {k: [Detection(**d) for d in v] for k, v in r["pred"].items()}
    return pred


def detection(pred):
    totals = defaultdict(lambda: np.zeros(3, dtype=int))
    samples = defaultdict(int)

    def add(group, tag, counts):
        totals[group, tag] += counts
        if tag == "base":
            samples[group] += 1

    for g in ["vehicles", "additional", "check"]:
        for name, frames in read_labels(Path("annotations") / f"{g}.csv").items():
            cap = cv.VideoCapture(f"data/videos/{name}.mp4")
            ok, first = cap.read()
            cap.release()
            if not ok:
                raise OSError(name)
            scene = Scene(f"configs/{name}.json", first)
            m = scene.config["eval_border"]
            w, h = scene.config["size"]
            mats = np.loadtxt(
                f"experiment/reference/{name}.csv", skiprows=1, delimiter=","
            ).reshape(-1, 2, 3)
            for i, ls in frames.items():

                def inside(d):
                    return (
                        m <= d.cx < w - m
                        and m <= d.cy < h - m
                        and scene.contains(project(d, mats[i]))
                    )

                gt = list(filter(inside, ls))
                for tag, bs in pred[name][i].items():
                    det = [b for b in bs if b.score >= 0.30 and inside(b)]
                    c = match(gt, det, oriented=True)[0][:3].astype(int)
                    for key in ["course", name, g]:
                        add(key, tag, c)
    for r in records():
        g = r["split"]
        if g not in ("det", "ra_val", "b3d_val") or r["name"] not in pred[g]:
            continue
        for tag, bs in pred[g][r["name"]].items():
            b = envelope([d for d in bs if d.score >= 0.30])
            add(g, tag, count(np.array(r["boxes"]), b[drop_ignored(b, r)]))
    rows = []
    for (g, k), (tp, fp, fn) in sorted(totals.items()):
        row = [
            g,
            k,
            samples[g],
            tp,
            fp,
            fn,
            round(tp / max(1, tp + fp), 6),
            round(tp / max(1, tp + fn), 6),
            round(2 * tp / max(1, 2 * tp + fp + fn), 6),
        ]
        rows.append(row)
        if g in ["course", "det", "ra_val", "b3d_val"]:
            print(*row)
    assert tuple(totals["course", "base"]) == (194, 10, 18)
    with (OUT / "detection.csv").open("w", newline="") as f:
        csv.writer(f).writerows(
            [["dataset", "model", "images", "tp", "fp", "fn", "precision", "recall", "f1"], *rows]
        )


def mot(pred):
    from trackeval.metrics import CLEAR, HOTA, Identity

    metrics = [HOTA(), CLEAR({"PRINT_CONFIG": False}), Identity({"PRINT_CONFIG": False})]
    sequences = defaultdict(list)
    for r in records():
        if r["split"] == "mot":
            sequences[r["name"].split("-")[0]].append(r)
    results = defaultdict(dict)
    for name, frames in sorted(sequences.items()):
        frames.sort(key=lambda r: r["name"])
        assert len(frames) == 48
        motion = Motion()
        trackers = {tag: Tracker(30) for tag in weights}
        # Sem ROI, direção solar ou dimensão de veículo específica de outra cena.
        for i, r in enumerate(frames):
            im = image(r)
            motion.begin(im, np.eye(2, 3))
            for k, t in trackers.items():
                det = pred["mot"][r["name"]][k]
                t.step(i, [(d, color(im, d)) for d in det], motion)
        for tag, t in trackers.items():
            tracks = reconnect(
                [a for a in t.confirmed if a.reliable(30, len(frames))], t.max_gap, lambda d: True
            )
            by_frame = defaultdict(list)
            for track in tracks:
                for s in track.samples:
                    by_frame[s.frame].append((track.id, s.box))
            data = dict(gt_ids=[], tracker_ids=[], similarity_scores=[], num_timesteps=len(frames))
            gmap, pmap = {}, {}
            for i, r in enumerate(frames):
                boxes = envelope([d for _, d in by_frame[i]])
                use = drop_ignored(boxes, r)
                gt_ids = [gmap.setdefault(n, len(gmap)) for n in r["ids"]]
                tr_ids = [
                    pmap.setdefault(n, len(pmap)) for good, (n, _) in zip(use, by_frame[i]) if good
                ]
                data["gt_ids"].append(np.asarray(gt_ids, dtype=int))
                data["tracker_ids"].append(np.asarray(tr_ids, dtype=int))
                data["similarity_scores"].append(ious(np.asarray(r["boxes"]), boxes[use]))
            data.update(
                num_gt_ids=len(gmap),
                num_tracker_ids=len(pmap),
                num_gt_dets=sum(map(len, data["gt_ids"])),
                num_tracker_dets=sum(map(len, data["tracker_ids"])),
            )
            for metric in metrics:
                results[tag, metric.get_name()][name] = metric.eval_sequence(data)
    header = "model sequence HOTA DetA AssA IDF1 MOTA IDSW CLR_TP CLR_FP CLR_FN".split()
    output = []
    for tag in weights:
        merged = defaultdict(dict)
        for metric in metrics:
            values = results[tag, metric.get_name()]
            for name, val in values.items():
                merged[name].update(val)
            merged["all"].update(metric.combine_sequences(values))
        for name, val in merged.items():
            row = (
                [tag, name]
                + [round(float(np.mean(val[k])), 6) for k in header[2:7]]
                + [int(val[k]) for k in header[7:]]
            )
            output.append(row)
            if name == "all":
                print(*row)
    with (OUT / "tracking.csv").open("w", newline="") as f:
        csv.writer(f).writerows([header, *output])


if __name__ == "__main__":
    import sys
    pred = data()
    if "--local" in sys.argv:
        detection(pred)
        raise SystemExit(0)
    assert [len(pred[g]) for g in ("det", "ra_val", "b3d_val", "mot")] == [548, 30, 100, 288]
    detection(pred)
    mot(pred)
