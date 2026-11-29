from functools import lru_cache

import cv2


@lru_cache(maxsize=1)
def _face_analysis():
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def extract_faces(frame):
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a BGR image with three color channels")
    return [(face.bbox, face.normed_embedding) for face in _face_analysis().get(frame)]


def extract(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    faces = extract_faces(image)
    if len(faces) != 1:
        raise ValueError(f"Expected one face in {image_path}; found {len(faces)}")
    return faces[0][1]
