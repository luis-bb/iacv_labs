"""AP de uma categoria, veículos. Interpolação em 101 pontos, IoU rodada."""
from collections import defaultdict

from .reference_metrics import rotated_iou
from .score import OUT, Path, Scene, csv, cv, data, np, project, read_labels, weights
from .predict import WIDE


def curve(frames):
    n = sum(len(gt) for gt, _ in frames)
    scores, matches = [], []
    thr = np.arange(50, 96, 5) / 100
    for gt, ds in frames:
        used = np.zeros((len(thr), len(gt)), bool)
        for d in sorted(ds, key=lambda a: -a.score):
            overlap = np.array([rotated_iou(d, b) for b in gt])
            good = np.zeros(len(thr), bool)
            if len(gt):
                free = np.where(used, -1, overlap)
                j = free.argmax(1)
                good = free.max(1) >= thr
                used[np.where(good)[0], j[good]] = True
            scores.append(d.score)
            matches.append(good)
    if not scores:
        return np.zeros(len(thr))
    tp = np.cumsum(np.array(matches)[np.argsort(-np.array(scores), kind="stable")], 0)
    recall = tp / max(1, n)
    precision = tp / np.arange(1, len(tp) + 1)[:, None]
    return np.mean([np.where(recall >= r, precision, 0).max(0) for r in np.linspace(0, 1, 101)], 0)


def run():
    assert WIDE, "Executa com --wide para usar previsões desde 0,001."
    pred = data()
    rows = []
    grouped = defaultdict(list)
    for name in ("video_000", "video_005", "video_011"):
        cap = cv.VideoCapture(f"data/videos/{name}.mp4")
        scene = Scene(f"configs/{name}.json", cap.read()[1])
        cap.release()
        w, h = scene.config["size"]
        m = scene.config["eval_border"]
        mat = np.loadtxt(f"experiment/reference/{name}.csv", skiprows=1, delimiter=",").reshape(-1, 2, 3)
        seen = set()
        for subset in ["vehicles", "additional", "check"]:
            for i, labels in read_labels(Path("annotations") / f"{subset}.csv")[name].items():
                assert i not in seen
                seen.add(i)

                def valid(d):
                    return m <= d.cx < w-m and m <= d.cy < h-m and scene.contains(project(d, mat[i]))

                for k in weights:
                    pair = (list(filter(valid, labels)), list(filter(valid, pred[name][i][k])))
                    grouped["course", k].append(pair)
                    grouped[name, k].append(pair)
    for (group, tag), frames in grouped.items():
        ap = curve(frames)
        rows.append([group, tag, len(frames), round(ap[0], 6), round(ap[5], 6), round(ap.mean(), 6)])
    with (OUT / "ap.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["dataset", "model", "images", "ap50", "ap75", "map50_95"], *rows])


if __name__ == "__main__":
    run()
