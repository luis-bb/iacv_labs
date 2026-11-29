"""Run pretrained RetinaFace ResNet50 + 5-point alignment + WIDER evaluation.

Uses serengil/retina-face TensorFlow backend. The SAME match/evaluation/alignment
code as SCRFD is provided by wider_eval.py. A max-side resize limits the input
resolution to DET_SIZE; both models are compared on the same original images.
"""
import os
from types import SimpleNamespace

import cv2
import numpy as np
from wider_eval import main, parse_cli


class RetinaDetector:
    def __init__(self, model, size, threshold):
        from retinaface import RetinaFace
        self.api, self.model = RetinaFace, model
        self.size, self.threshold = size, threshold

    def get(self, image):
        h, w = image.shape[:2]
        scale = self.size / max(h, w)
        small = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                           interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        # RetinaFace never rescales beyond this fixed max-side resolution.
        result = self.api.detect_faces(small, model=self.model,
                                       threshold=self.threshold, allow_upscaling=False)
        faces = []
        for face in result.values():
            lm = face['landmarks']
            # Library's 'right_eye' is the leftmost eye in image coordinates.
            # InsightFace's ArcFace crop template expects left-to-right order.
            order = ['right_eye', 'left_eye', 'nose', 'mouth_right', 'mouth_left']
            keypoints = np.array([lm[name] for name in order], dtype=np.float32) / scale
            box = np.asarray(face['facial_area'], dtype=np.float32) / scale
            score = float(face['score'])
            if np.isfinite(box).all() and np.isfinite(keypoints).all() and np.isfinite(score):
                faces.append(SimpleNamespace(bbox=box, det_score=score, kps=keypoints))
        return faces


def make_detector(args):
    # The TensorFlow backend uses CUDA_VISIBLE_DEVICES to disable GPU on CPU runs.
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import tensorflow as tf
    from retinaface import RetinaFace

    gpus = tf.config.list_physical_devices('GPU')
    if args.device == 'cuda' and not gpus:
        raise RuntimeError('RetinaFace TensorFlow backend cannot see GPU; use --device cpu.')
    model = RetinaFace.build_model()  # download pretrained weights once, then cache
    detector = RetinaDetector(model, args.det_size, args.det_thresh)
    dummy = np.zeros((args.det_size, args.det_size, 3), dtype=np.uint8)
    for _ in range(3):
        detector.get(dummy)
    used = ['TensorFlow GPU'] if gpus and args.device != 'cpu' else ['TensorFlow CPU']
    return detector, used


if __name__ == '__main__':
    a = parse_cli('retinaface')
    main(a, make_detector, 'RetinaFace ResNet50 (serengil/retina-face)',
         'TensorFlow + retina-face')
