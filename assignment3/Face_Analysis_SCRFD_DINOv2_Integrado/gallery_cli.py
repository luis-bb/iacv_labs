#!/usr/bin/env python3
"""Consent-based local gallery enrolment/removal. Stores only ArcFace embeddings.

Examples:
  python gallery_cli.py list --gallery-dir ../gallery/embeddings
  python gallery_cli.py add --name ParticipantA --images photos/*.jpg --consent-confirmed
  python gallery_cli.py remove --name ParticipantA

Calibrate identity threshold with separate genuine/impostor validation pairs.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path
import numpy as np
import cv2

from face_analysis_webcam import default_gallery_dir
from identity_gallery import normalize_embedding


def list_members(root):
    persons = {}
    for p in sorted(root.glob("*.npy")):
        idx, sep, name = p.stem.partition("_")
        if sep and idx.isdigit() and name:
            persons[name] = persons.get(name, 0) + 1
    return persons


def image_paths(patterns):
    out = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            out.extend(Path(p) for p in matches if Path(p).is_file())
        elif Path(pattern).is_file():
            out.append(Path(pattern))
    return sorted(set(out))


def enroll(root, name, images, consent_confirmed=False):
    if not consent_confirmed:
        raise ValueError("Explicit enrolment consent is required; pass --consent-confirmed")
    if not name or not name.strip() or name != name.strip() or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError("Name must not contain path separators or be empty")
    existing = list_members(root)
    if name not in existing and len(existing) >= 19:
        raise ValueError("Maximum gallery size is 19 identities")
    image_list = image_paths(images)
    if not image_list:
        raise FileNotFoundError("No matching images found")
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    gathered = []
    for p in image_list:
        im = cv2.imread(str(p))
        if im is None:
            raise ValueError(f"Unreadable image: {p}")
        faces = app.get(im)
        if len(faces) != 1:
            raise ValueError(f"Expected exactly 1 face in {p}, found {len(faces)}")
        gathered.append(normalize_embedding(faces[0].normed_embedding))
    root.mkdir(parents=True, exist_ok=True)
    prev = [int(p.stem.partition("_")[0]) for p in root.glob(f"*_{name}.npy")
            if p.stem.partition("_")[0].isdigit()]
    idx = max(prev, default=0)
    for emb in gathered:
        idx += 1
        dst = root / f"{idx}_{name}.npy"
        if dst.exists():
            raise FileExistsError(dst)
        np.save(dst, emb, allow_pickle=False)
    return len(gathered)


def delete_person(root, name):
    paths = [p for p in root.glob("*.npy") if p.stem.partition("_")[2] == name]
    for p in paths:
        p.unlink()
    return len(paths)


def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gallery-dir", type=Path, default=default_gallery_dir())
    sp = ap.add_subparsers(dest="action", required=True)
    sp.add_parser("list")
    add = sp.add_parser("add")
    add.add_argument("--name", required=True)
    add.add_argument("--images", nargs="+", required=True)
    add.add_argument("--consent-confirmed", action="store_true")
    rem = sp.add_parser("remove")
    rem.add_argument("--name", required=True)
    clear = sp.add_parser("clear")
    clear.add_argument("--confirm-clear", action="store_true")
    args = ap.parse_args()
    root = args.gallery_dir
    if args.action == "list":
        print("Gallery:", root.resolve())
        print(list_members(root) or "(empty)")
    elif args.action == "add":
        print("Enrolled templates:", enroll(root, args.name, args.images, args.consent_confirmed))
    elif args.action == "remove":
        print("Deleted templates:", delete_person(root, args.name))
    elif args.action == "clear":
        if not args.confirm_clear:
            raise ValueError("This deletes ALL identity embeddings; pass --confirm-clear")
        n = 0
        for path in root.glob("*.npy"):
            path.unlink()
            n += 1
        print("Deleted templates:", n)


if __name__ == "__main__":
    cli()
