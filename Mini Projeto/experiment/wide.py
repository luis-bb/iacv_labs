"""Ensaio alargado. Amostras, espelhamento e cache de entradas da classificação."""
import argparse
import collections
import hashlib
import random
import zipfile

from . import prepare
from .finetune import BASE, D, Path, YOLO, assign, csv, cv, inputs, json, np, records, torch

OUT = Path("results/wide")
EXT = prepare.D
SEED = 427
CACHE = Path("data/wide")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIZES = {"ra": 960, "b3d": 640, "vis": 960}


def sample(group, file, raw, boxes, ignore=()):
    name = Path(file).name
    path = D / group / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(raw)
    return dict(split=group, name=name, boxes=boxes, ignore=ignore,
                sha256=hashlib.sha256(raw).hexdigest())


def b3d():
    with zipfile.ZipFile(EXT / "b3d_full.zip" if (EXT / "b3d_full.zip").exists()
                         else EXT / "b3d.zip") as z:
        data = json.loads(z.read("vision/annotations/train.json"))
        boxes = collections.defaultdict(list)
        for obj in data["annotations"]:
            x, y, w, h = obj["bbox"]
            boxes[obj["image_id"]].append([x, y, x + w, y + h])
        files = sorted((i["file_name"], i["id"]) for i in data["images"])
        assert len(files) == 12700
        for name, idx in random.Random(SEED).sample(files, 1200):
            yield sample("b3d", name, z.read("vision/images/train/" + name), boxes[idx])


def features(net, items):
    # Guardar apenas os vetores antes da última convolução pontual de cada ramo.
    maps = []
    hooks = [branch[1][1].register_forward_pre_hook(lambda m, x: maps.append(x[0]))
             for branch in net.model[-1].cv3]
    for j, r in enumerate(items):
        key = r["split"].split("_")[0]
        size = SIZES[key]
        x, gt = inputs(r, size)
        seed = int(r["sha256"][:8], 16) ^ SEED
        flip = seed % 2 == 1 and not r["split"].endswith("_val")
        if flip:
            x = x.flip(-1)
            gt[:, [0, 2]] = x.shape[3] - gt[:, [2, 0]]
        maps.clear()
        with torch.no_grad():
            pred = net(x.to(DEVICE))[0][0].T.cpu().numpy()
        idx, targets = assign(pred, gt)
        if r["ignore"]:
            from PIL import Image
            w, h = Image.open(D / r["split"] / r["name"]).size
            scale = size / max(w, h)
            dx, dy = [round((a - round(b * scale)) / 2 - 0.1)
                      for a, b in zip(x.shape[2:][::-1], (w, h))]
            ig = np.array(r["ignore"]) * scale + [dx, dy, dx, dy]
            if flip:
                ig[:, [0, 2]] = x.shape[3] - ig[:, [2, 0]]
            centers = pred[idx, None, :2]
            ignored = ((centers >= ig[:, :2]) & (centers <= ig[:, 2:])).all(2).any(1)
            keep = ~ignored | (targets >= 0.5)
            idx, targets = idx[keep], targets[keep]
        if len(idx) > 160:
            take = np.random.default_rng(seed).choice(len(idx), 160, replace=False)
            idx, targets = idx[take], targets[take]
        start = 0
        parts = []
        for lvl, f in enumerate(tuple(maps)):
            a = f[0].flatten(1).T
            use = (idx >= start) & (idx < start + len(a))
            if use.any():
                values = a[idx[use] - start]
                with torch.no_grad():
                    branch = net.model[-1].cv3[lvl]
                    logits = branch[2](branch[1][1](values[:, :, None, None]))
                    np.testing.assert_allclose(logits[:, 9:11, 0, 0].sigmoid().cpu().numpy(),
                                               pred[idx[use], 13:15], atol=2e-5)
                parts.append((lvl, values.half().cpu(), torch.tensor(targets[use])))
            start += len(a)
        assert start == len(pred)
        if j % 100 == 0:
            print(r["split"], j, flush=True)
        yield parts
    for h in hooks:
        h.remove()


def extract(group):
    items = list({"b3d": b3d, "val": lambda: (r for r in records() if r["split"].endswith("_val")),
                  **extra_groups()}[group]())
    print(DEVICE, group, len(items), sum(len(r["boxes"]) for r in items), flush=True)
    net = YOLO(str(BASE)).model.eval().requires_grad_(False).to(DEVICE)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{group}.json").write_text(json.dumps(items))
    parts = list(features(net, items))
    torch.save(parts, CACHE / f"{group}.pt")


def raivd():
    import lzma
    import tarfile

    scenes = {int(a[0]): int(a[1]) for a in list(csv.reader(open(EXT / "roundabouts.csv")))[1:]}
    labels = collections.defaultdict(list)
    with open(EXT / "data.csv") as f:
        for a in csv.DictReader(f):
            if a["image_name"].startswith("original/") and a["class_name"].lower() in (
                "car", "bus", "truck"
            ):
                labels[a["image_name"]].append([int(a[k]) for k in ("x_min", "y_min", "x_max", "y_max")])

    def chunks():
        dec = lzma.LZMADecompressor()
        for name, blocks in [("original.part", 100), ("more.part", 200)] + [
            (f"ra{i}.part", 100) for i in range(3, 7)
        ]:
            with (EXT / name).open("rb") as f:
                for _ in range(blocks):
                    b = f.read(2**20)
                    if len(b) != 2**20:
                        raise IOError(f"Bloco incompleto em {name}")
                    yield dec.decompress(b)

    reader = prepare.Reader()
    reader.gen = chunks()
    total = 0
    with tarfile.open(fileobj=reader, mode="r|") as t:
        for m in t:
            if m.name.endswith(".jpg") and scenes[int(m.name[14:19])] != 2:
                yield sample("ra", m.name, t.extractfile(m).read(), labels[m.name])
                total += 1
                if total == 900:
                    return
    raise RuntimeError("RAIVD incompleto")


def visdrone():
    # A lista de aceitação visual é fixa e verificável antes do treino.
    reviewed = Path(__file__).with_name("viewpoints.csv")
    flags = {r["file"]: int(r["top"]) for r in csv.DictReader(reviewed.open())}
    assert len(flags) == 900
    labels, candidates, pool = {}, [], []
    audit = []
    path = EXT / "vis_train.zip"
    for n, b in prepare.scan(path):
        name = Path(n).name
        if n.endswith(".txt"):
            labels[Path(n).stem] = prepare.vislabels(b.decode().splitlines())[:2]
        if not n.endswith(".jpg"):
            continue
        boxes, _ = labels[Path(n).stem]
        if len(boxes) < 6:
            continue
        pool.append(name)
        a = np.array(boxes)
        size = np.sqrt(np.prod(np.maximum(1, a[:, 2:] - a[:, :2]), axis=1))
        order = np.argsort(a[:, 1] + a[:, 3])
        k = len(size) // 3
        ratio = np.median(size[order[-k:]]) / np.median(size[order[:k]])
        # Reproduzir a seleção revista mesmo se a ordenação de empates
        # das coordenadas variar entre versões de NumPy.
        if name in flags:
            candidates.append(name)
            audit.append([name, len(boxes), round(ratio, 6), flags[name]])
        if len(candidates) == len(flags):
            break
    assert candidates == list(flags), "Ordem das candidatas diferente ou arquivo incompleto"
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "viewpoints.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["file", "vehicles", "scale_ratio", "top"], *audit])
    rng = random.Random(SEED)
    eligible = [n for n in candidates if flags[n]]
    top = set(rng.sample(eligible, 500))
    # Controlo sem critério de perspetiva. Emparelhar por número de veículos.
    def count(n):
        return len(labels[Path(n).stem][0])
    rng.shuffle(pool)
    control = set()
    for n in sorted(top, key=lambda x: (-count(x), x)):
        match = min(pool, key=lambda f: abs(count(f) - count(n)))
        pool.remove(match)
        control.add(match)
    pending = control | top
    for n, b in prepare.scan(path):
        name = Path(n).name
        if name in pending:
            row = sample("vis", name, b, *labels[Path(n).stem])
            row["sets"] = [s for s, files in [("random", control), ("top", top)] if name in files]
            yield row
            pending.remove(name)
            if not pending:
                return
    raise RuntimeError("VisDrone incompleto")


def extra_groups():
    return {"ra": raivd, "vis": visdrone}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+")
    for group in parser.parse_args().groups:
        extract(group)
