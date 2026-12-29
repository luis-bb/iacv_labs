"""Análise exploratória da confiança, sem alterar o limiar de referência."""

import csv

from .score import (
    OUT,
    Path,
    Scene,
    cv,
    data,
    match,
    np,
    project,
    read_labels,
    weights,
)


def run(pred):
    rows = []
    splits = {k: [] for k in weights}
    for threshold in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        total = {k: np.zeros(3, dtype=int) for k in weights}
        check = {k: np.zeros(3, dtype=int) for k in weights}
        for name in ("video_000", "video_005", "video_011"):
            cap = cv.VideoCapture(f"data/videos/{name}.mp4")
            scene = Scene(f"configs/{name}.json", cap.read()[1])
            cap.release()
            m = scene.config["eval_border"]
            w, h = scene.config["size"]
            mats = np.loadtxt(
                f"experiment/reference/{name}.csv", skiprows=1, delimiter=","
            ).reshape(-1, 2, 3)
            for group in ("vehicles", "additional", "check"):
                for i, ls in read_labels(Path("annotations") / f"{group}.csv")[name].items():

                    def valid(d):
                        return (
                            m <= d.cx < w - m
                            and m <= d.cy < h - m
                            and scene.contains(project(d, mats[i]))
                        )

                    for k, ds in pred[name][i].items():
                        p = [d for d in ds if d.score >= threshold and valid(d)]
                        counts = match(list(filter(valid, ls)), p, True)[0][:3].astype(int)
                        total[k] += counts
                        if group == 'check':
                            check[k] += counts
        for k, (tp, fp, fn) in total.items():
            rows.append([threshold, k, tp, fp, fn, round(2 * tp / (2 * tp + fp + fn), 6)])
            dev = total[k] - check[k]
            f1 = lambda v: 2 * v[0] / max(1, v.sum() + v[0])
            splits[k].append([k, threshold, *dev, f1(dev), *check[k], f1(check[k])])
    with (OUT / "threshold_check.csv").open("w", newline="") as f:
        csv.writer(f).writerows([
            ["model", "threshold", "dev_tp", "dev_fp", "dev_fn", "dev_f1", "check_tp",
             "check_fp", "check_fn", "check_f1"],
            *(max(group, key=lambda a: a[5]) for group in splits.values())
        ])
    with (OUT / "sensitivity.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["threshold", "model", "tp", "fp", "fn", "f1"], *rows])


if __name__ == "__main__":
    run(data())
