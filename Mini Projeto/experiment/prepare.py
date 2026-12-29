"""Preparar uma amostra determinística sem extrair caminhos arbitrários dos arquivos."""

import collections
import csv
import hashlib
import json
import re
import struct
import tarfile
import zipfile
import zlib
from pathlib import Path

import numpy as np

D = Path("data/external")


def scan(p):
    with open(p, "rb") as f:
        while True:
            raw = f.read(30)
            if raw[:4] != b"PK\x03\x04":
                break
            _, _, flag, comp, _, _, crc, size, unpacked, n, e = struct.unpack("<I5H3I2H", raw)
            name = f.read(n).decode()
            f.seek(e, 1)
            if flag & 8:
                if comp != 8:
                    break
                obj = zlib.decompressobj(-15)
                data = b""
                while not obj.eof:
                    block = f.read(65536)
                    if not block:
                        return
                    data += obj.decompress(block)
                f.seek(-len(obj.unused_data), 1)
                desc = f.read(16)
                if len(desc) < 16:
                    return
                assert desc[:4] == b"PK\x07\x08"
                crc, size, unpacked = struct.unpack("<III", desc[4:])
            else:
                data = f.read(size)
                if len(data) != size:
                    break
                if comp == 8:
                    data = zlib.decompress(data, -15)
            assert zlib.crc32(data) == crc and len(data) == unpacked
            yield name, data


import lzma


def archived():
    dec = lzma.LZMADecompressor()
    for path, size in [("original.part", 100 * 2**20), ("more.part", 200 * 2**20)]:
        with (D / path).open("rb") as f:
            for _ in range(size // (2**20)):
                data = f.read(2**20)
                if not data:
                    return
                yield dec.decompress(data)


class Reader:
    def __init__(self):
        self.gen = archived()
        self.rest = b""

    def read(self, n):
        while len(self.rest) < n:
            try:
                self.rest += next(self.gen)
            except StopIteration:
                break
        b, self.rest = self.rest[:n], self.rest[n:]
        return b


def get_ra():
    try:
        with tarfile.open(fileobj=Reader(), mode="r|") as t:
            for m in t:
                if m.name.endswith(".jpg"):
                    yield m.name, t.extractfile(m).read()
    except tarfile.ReadError as e:
        if "unexpected end" not in str(e):
            raise


OUT = Path("data/study")
OUT.mkdir(parents=True, exist_ok=True)
records = []


def save(split, name, raw, boxes, ignore=None, ids=None):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise ValueError(name)
    assert raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9")
    path = OUT / split / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    records.append(
        dict(
            split=split,
            name=name,
            sha256=hashlib.sha256(raw).hexdigest(),
            boxes=boxes,
            ignore=ignore or [],
            ids=ids or [],
        )
    )


def raivd():
    scenes = {int(a[0]): int(a[1]) for a in list(csv.reader(open(D / "roundabouts.csv")))[1:]}
    labels = collections.defaultdict(list)
    with open(D / "data.csv") as f:
        for a in csv.DictReader(f):
            if a["image_name"].startswith("original/") and a["class_name"].lower() in (
                "car",
                "bus",
                "truck",
            ):
                labels[a["image_name"]].append(
                    [int(a[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
                )
    for i, (name, raw) in enumerate(get_ra()):
        r = scenes[int(name[14:19])]
        assert r in (1, 2, 3)
        save("ra_val" if r == 2 else "ra_train", Path(name).name, raw, labels[name])
        if i == 199:
            break
    assert len(records) == 200


def b3d():
    labels = collections.defaultdict(list)
    picks = set(np.linspace(0, 1999, 170, dtype=int))
    idx = 0
    for name, b in scan(D / "b3d.zip"):
        if name.endswith(("/train.json", "/val.json")):
            info = json.loads(b)
            names = {e["id"]: e["file_name"] for e in info["images"]}
            for a in info["annotations"]:
                x, y, w, h = a["bbox"]
                labels[names[a["image_id"]]].append([x, y, x + w, y + h])
        if name.startswith("vision/images/train/") and name.endswith(".jpg"):
            if idx in picks:
                save("b3d_train", Path(name).name, b, labels[Path(name).name])
            idx += 1
            if idx == 2000:
                break
    for name, b in scan(D / "b3d_val.part"):
        save("b3d_val", Path(name).name, b, labels[Path(name).name])


def vislabels(lines, mot=False):
    gt, ignore, ids = [], [], []
    for line in lines:
        if not line.strip():
            continue
        row = [int(float(x)) for x in line.strip().rstrip(",").split(",")]
        x, y, w, h, score, cls = row[2:8] if mot else row[:6]
        box = [x, y, x + w, y + h]
        if not score or cls in (0, 11):
            ignore.append(box)
        elif cls in (4, 5, 6, 9):
            gt.append(box)
            if mot:
                ids.append(row[1])
    return gt, ignore, ids


def visdrone():
    with zipfile.ZipFile(D / "det.zip") as z:
        files = sorted(p for p in z.namelist() if "/images/" in p and p.endswith(".jpg"))
        for i in range(len(files)):
            file = files[i]
            rows = (
                z.read(file.replace("/images/", "/annotations/").replace(".jpg", ".txt"))
                .decode()
                .splitlines()
            )
            save("det", Path(file).name, z.read(file), *vislabels(rows))
    byseq = collections.defaultdict(list)
    seqnames = ["0117", "0137", "0182", "0268", "0305", "0339"]
    for src in [D / "mot.zip"] + [D / f"mot_{k}.part" for k in seqnames[1:]]:
        for name, b in scan(src):
            if name.endswith(".txt"):
                for line in b.decode().splitlines():
                    if line.strip():
                        byseq[Path(name).stem, int(line.split(",")[0])].append(line)
            if not name.endswith(".jpg"):
                continue
            seq = Path(name).parent.name
            k = seq[6:10]
            if k not in seqnames:
                continue
            frame = int(Path(name).stem)
            if frame <= 48:
                save("mot", seq + "-" + Path(name).name, b, *vislabels(byseq[seq, frame], True))
            if frame == 48:
                break


if __name__ == "__main__":
    raivd()
    b3d()
    visdrone()
    counts = collections.Counter(r["split"] for r in records)
    for k, n in counts.items():
        subset = [r for r in records if r["split"] == k]
        print(k, n, sum(len(r["boxes"]) for r in subset))
    assert counts == dict(ra_train=170, ra_val=30, b3d_train=170, b3d_val=100, det=548, mot=288)
    assert (
        len(
            {r["sha256"] for r in records if "train" in r["split"]}
            & {r["sha256"] for r in records if "train" not in r["split"]}
        )
        == 0
    )
    (OUT / "samples.json").write_text(json.dumps(records), encoding="utf-8")
    results = Path("results/finetune")
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "vehicles", "sha256"])
        for r in records:
            w.writerow([r["split"], r["name"], len(r["boxes"]), r["sha256"]])
