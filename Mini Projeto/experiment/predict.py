"""Comparação das cabeças treinadas, partilhando apenas o cálculo das camadas idênticas."""

import math
import sys
from dataclasses import asdict

from .finetune import OUT, YOLO, LetterBox, Path, cv, image, json, np, records, torch
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

from roundabout.detection import Detection, Detector

from .reference_metrics import read_labels

weights = {
    k: Path("models") / ("yolo11s-obb" + s + ".pt")
    for k, s in [("base", ""), ("ra", "-ra"), ("mix", "-mix")]
}


WIDE = "--wide" in sys.argv
if WIDE:
    OUT = Path("results/wide")
    OUT.mkdir(exist_ok=True, parents=True)
    weights = {"base": weights["base"], **{
        k: Path(f"models/yolo11s-obb-{k}.pt") for k in "bcde"
    }}


class Heads:
    def __init__(self):
        self.net = YOLO(str(weights["base"])).model.float().eval()
        self.heads = {}
        ref = self.net.state_dict()
        for k, p in weights.items():
            alt = YOLO(str(p)).model.float().eval()
            for name, t in alt.state_dict().items():
                if not torch.equal(ref[name], t):
                    assert name.startswith("model.23.cv3.")
                    if WIDE and name.endswith(".1.1.conv.weight"):
                        continue
                    assert ".2." in name[-10:]
                    assert torch.equal(t[:9], ref[name][:9]) and torch.equal(t[11:], ref[name][11:])
            alt.fuse(verbose=False)
            self.heads[k] = [torch.nn.Sequential(branch[1][1], branch[2]) if WIDE else branch[2]
                             for branch in alt.model[-1].cv3]
        self.net.fuse(verbose=False)
        self.feats = []
        for branch in self.net.model[-1].cv3:
            (branch[1][1] if WIDE else branch[2]).register_forward_pre_hook(lambda module, x: self.feats.append(x[0]))

    @torch.inference_mode()
    def __call__(self, frame, size, low=0.10):
        im = LetterBox((size, size), auto=True, stride=32)(image=frame)
        x = torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float().unsqueeze(0) / 255
        self.feats.clear()
        preds = self.net(x)[0]
        results = {}
        for tag, layers in self.heads.items():
            raw = preds.clone()
            if tag != "base":
                raw[:, 4:19] = torch.cat(
                    [m(v).flatten(2) for m, v in zip(layers, self.feats)], 2
                ).sigmoid()
            p = non_max_suppression(
                raw, low, 0.50, classes=[9, 10], agnostic=True, nc=15, rotated=True
            )[0]
            p[:, :4] = scale_boxes(x.shape[2:], p[:, :4], frame.shape, xywh=True)
            out = []
            for a, b, w, h, score, c, theta in p.tolist():
                if h > w:
                    w, h, theta = h, w, theta + math.pi / 2
                if h > 0:
                    out.append(
                        Detection(
                            a, b, w, h, theta % math.pi, score, int(c), self.net.names[int(c)]
                        )
                    )
            results[tag] = out
        return results


def run():
    model = Heads()

    def infer(frame, sz, low=0.10):
        return {k: [asdict(d) for d in ds] for k, ds in model(frame, sz, low).items()}

    # Confirmar a equivalência ao caminho normal do projeto em cada modelo.
    if "--local" in sys.argv:
        cap = cv.VideoCapture("data/videos/video_005.mp4")
        ok, frame = cap.read()
        cap.release()
        assert ok
    else:
        frame = image(records()[0])
    raw = model(frame, 960)
    for k, path in weights.items():
        ref = Detector(path, 960, "cpu")(frame)
        a = lambda ds: np.array([[d.cx, d.cy, d.w, d.h, d.angle, d.score, d.class_id] for d in ds])
        np.testing.assert_allclose(a(raw[k]), a(ref), rtol=1.0e-4, atol=0.001)
        print(k, "checked", len(ref), flush=True)
    with open(OUT / "predictions.jsonl", "w") as f:
        for name in ["video_000", "video_005", "video_011"]:
            indices = set().union(
                *(
                    read_labels(Path("annotations") / f"{g}.csv")[name]
                    for g in ["vehicles", "additional", "check"]
                )
            )
            cap = cv.VideoCapture(f"data/videos/{name}.mp4")
            for i in sorted(indices):
                cap.set(cv.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                assert ok
                f.write(json.dumps(dict(split=name, name=i, pred=infer(frame, 1024, 0.001 if WIDE else 0.10))) + "\n")
            cap.release()
            f.flush()
            print(name, flush=True)
        if "--local" in sys.argv:
            return
        for group in ["det", "ra_val", "b3d_val", "mot"]:
            batch = [r for r in records() if r["split"] == group]
            for i, r in enumerate(batch):
                entry = infer(
                    image(r), 1024 if group in ("det", "mot") else 960 if group == "ra_val" else 640
                )
                f.write(json.dumps(dict(split=group, name=r["name"], pred=entry)) + "\n")
                if i % 50 == 0:
                    f.flush()
                    print(group, i, flush=True)


if __name__ == "__main__":
    run()
