"""Teste temporal emparelhado com o mesmo fundo e alinhamento da execução completa."""

from main import save_tracks
from roundabout.motion import Motion
from roundabout.refinement import background, refine, remove_shadow_tracks
from roundabout.tracking import Tracker, color, reconnect

from .predict import OUT, Heads, Path, cv, np, weights
from .score import Scene, csv, match, project, read_labels


def run():
    model = Heads()
    rows = []
    for name, start, case in [
        ("video_000", 645, "pesado_2"),
        ("video_005", 459, "passadeira"),
        ("video_011", 0, "inicio"),
    ]:
        video = Path(f"data/videos/{name}.mp4")
        labels = read_labels(Path("annotations/vehicles.csv"))[name]
        checks = [
            r
            for r in csv.DictReader(open("annotations/continuity.csv"))
            if r["video"] == name and r["case"] == case and start <= int(r["frame"]) < start + 60
        ]
        cap = cv.VideoCapture(str(video))
        fps = cap.get(cv.CAP_PROP_FPS)
        scene = Scene(f"configs/{name}.json", cap.read()[1])
        cfg = scene.config
        w, h = cfg["size"]
        border = cfg["eval_border"]
        aux = cfg["auxiliary"]
        lut = np.rint(255 * (np.arange(256) / 255) ** aux["gamma"]).astype(np.uint8)
        mats = np.loadtxt(f"experiment/reference/{name}.csv", skiprows=1, delimiter=",").reshape(
            (-1, 2, 3)
        )
        bg = background(video, mats)
        trackers = {tag: Tracker(fps) for tag in weights}
        motion = Motion()
        cap.set(cv.CAP_PROP_POS_FRAMES, start)
        for t in range(60):
            ok, frame = cap.read()
            assert ok
            matrix = mats[start + t]
            primary = model(frame, 1024)
            extra = model(cv.LUT(frame, lut), aux["size"])
            motion.begin(frame, matrix)
            for tag, tracker in trackers.items():
                from dataclasses import replace

                ds = primary[tag] + [replace(b, origin="auxiliary") for b in extra[tag]]
                ds = refine(frame, matrix, bg, scene, ds)
                tracker.step(t, [(project(b, matrix), color(frame, b)) for b in ds], motion)
            if t % 20 == 0:
                print(name, t, flush=True)
        cap.release()
        del bg
        for tag, tracker in trackers.items():
            tracks = [x for x in tracker.confirmed if x.reliable(fps, 60)]
            tracks = remove_shadow_tracks(
                tracks, cfg.get("shadow_direction"), cfg.get("car_length")
            )
            tracks = reconnect(tracks, tracker.max_gap, scene.contains)
            table = {}
            for track in tracks:
                for s in track.samples:
                    s.frame += start
                    d = project(s.box, cv.invertAffineTransform(mats[s.frame]))
                    table.setdefault(s.frame, []).append((track.id, d))
            save_tracks(OUT / f"{name}_{tag}.csv", tracks, mats, fps)
            ids = []
            for r in checks:
                x, y = float(r["cx"]), float(r["cy"])
                dist, tid = min(
                    (
                        (np.hypot(d.cx - x, d.cy - y), tid)
                        for tid, d in table.get(int(r["frame"]), [])
                    ),
                    default=(np.inf, None),
                )
                ids.append(str(tid) if dist <= float(r["radius"]) else "-")
            i = next(i for i in labels if start <= i < start + 60)

            def valid(d):
                return (
                    border <= d.cx < w - border
                    and border <= d.cy < h - border
                    and scene.contains(project(d, mats[i]))
                )

            tp, fp, fn = match(
                list(filter(valid, labels[i])), [d for _, d in table.get(i, []) if valid(d)], True
            )[0][:3]
            rows.append(
                [
                    name,
                    start,
                    start + 59,
                    tag,
                    len(tracks),
                    case,
                    " ".join(ids),
                    i,
                    int(tp),
                    int(fp),
                    int(fn),
                ]
            )
            print(rows[-1], flush=True)
        with open(OUT / "clips.csv", "w", newline="") as f:
            csv.writer(f).writerows(
                [
                    [
                        "video",
                        "start",
                        "end",
                        "model",
                        "tracks",
                        "case",
                        "ids",
                        "annotated_frame",
                        "tp",
                        "fp",
                        "fn",
                    ],
                    *rows,
                ]
            )


if __name__ == "__main__":
    run()
