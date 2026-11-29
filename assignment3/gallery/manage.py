import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .ai_model import extract, extract_faces
else:
    from ai_model import extract, extract_faces

GALLERY_DIR = Path(__file__).resolve().parent
STAGING_DIR = GALLERY_DIR / "staging"
IMAGES_DIR = GALLERY_DIR / "images"
EMBEDDINGS_DIR = GALLERY_DIR / "embeddings"
STATUS_FILE = GALLERY_DIR / "status.json"


def _normalize(embedding):
    vector = np.asarray(embedding, dtype=np.float32)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise ValueError("Expected a finite 512-dimensional face embedding")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Face embedding must have a finite, nonzero norm")
    return vector / norm


def add_bunch(name):
    if not name or name != name.strip() or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("Name must be nonempty and cannot contain path separators")

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    if STATUS_FILE.exists():
        with STATUS_FILE.open(encoding="utf-8") as file:
            status = json.load(file)
    else:
        status = {}

    count = status.get(name, 0)
    added = 0
    for image_path in sorted(STAGING_DIR.iterdir()):
        if not image_path.is_file():
            continue

        next_count = count + 1
        image_dest = IMAGES_DIR / f"{next_count}_{name}{image_path.suffix}"
        embedding_dest = EMBEDDINGS_DIR / f"{next_count}_{name}.npy"
        if image_dest.exists() or embedding_dest.exists():
            raise FileExistsError(f"Gallery entry already exists for {name}: {next_count}")

        embedding = _normalize(extract(image_path))
        np.save(embedding_dest, embedding, allow_pickle=False)
        try:
            shutil.move(str(image_path), str(image_dest))
        except OSError:
            embedding_dest.unlink()
            raise

        count = next_count
        added += 1
        status[name] = count
        with STATUS_FILE.open("w", encoding="utf-8") as file:
            json.dump(status, file, indent=4)
    return added


def retrieve(live_embedding, *, threshold, k=5):
    if not -1 <= threshold <= 1:
        raise ValueError("Similarity threshold must be between -1 and 1")
    if k < 1:
        raise ValueError("k must be at least 1")

    live_embedding = _normalize(live_embedding)
    if not EMBEDDINGS_DIR.exists():
        return None

    matches = []
    for path in EMBEDDINGS_DIR.glob("*.npy"):
        index, separator, name = path.stem.partition("_")
        if not separator or not index.isdigit() or not name:
            raise ValueError(f"Invalid gallery embedding filename: {path.name}")
        saved = _normalize(np.load(path, allow_pickle=False))
        similarity = float(saved @ live_embedding)
        if similarity >= threshold:
            matches.append((similarity, name))

    matches.sort(key=lambda match: (-match[0], match[1]))
    votes = defaultdict(list)
    for similarity, name in matches[:k]:
        votes[name].append(similarity)
    if not votes:
        return None
    return min(votes, key=lambda name: (-len(votes[name]), -max(votes[name]), name))


def identify_faces(frame, *, threshold, k=5):
    return [
        (bbox, retrieve(embedding, threshold=threshold, k=k))
        for bbox, embedding in extract_faces(frame)
    ]


def main():
    parser = argparse.ArgumentParser(description="Manage an ArcFace face gallery")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="Enroll images from gallery/staging")
    add.add_argument("name")
    match = commands.add_parser("match", help="Identify one face in an image")
    match.add_argument("image", type=Path)
    match.add_argument("--threshold", type=float, required=True)
    match.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    if args.command == "add":
        print(f"Added {add_bunch(args.name)} image(s) for {args.name}")
    else:
        name = retrieve(extract(args.image), threshold=args.threshold, k=args.k)
        print(name if name is not None else "Unknown")


if __name__ == "__main__":
    main()
