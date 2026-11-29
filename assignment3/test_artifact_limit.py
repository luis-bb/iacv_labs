"""Synthetic smoke test: metrics use all images, visual artifacts only first N."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import zipfile
import sys
import types

import cv2
import numpy as np

import wider_eval


def run_test():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        images_zip = root / 'WIDER_val.zip'
        annotations_zip = root / 'wider_face_split.zip'
        names = [f'0--Parade/img{i}.jpg' for i in range(3)]
        image = np.full((80, 80, 3), 160, np.uint8)
        ok, jpg = cv2.imencode('.jpg', image)
        assert ok
        with zipfile.ZipFile(images_zip, 'w') as archive:
            for name in names:
                archive.writestr('WIDER_val/images/' + name, jpg.tobytes())
        with zipfile.ZipFile(annotations_zip, 'w') as archive:
            lines = []
            for name in names:
                lines.extend([name, '1', '10 10 30 30 0 0 0 0 0 0'])
            archive.writestr('wider_face_split/wider_face_val_bbx_gt.txt', '\n'.join(lines))

        insightface = types.ModuleType('insightface')
        insightface.__path__ = []
        utils = types.ModuleType('insightface.utils')
        utils.__path__ = []
        align = types.ModuleType('insightface.utils.face_align')
        align.norm_crop = lambda img, landmark, image_size: cv2.resize(img, (image_size, image_size))
        utils.face_align = align
        insightface.utils = utils
        originals = {key: sys.modules.get(key) for key in ('insightface', 'insightface.utils', 'insightface.utils.face_align')}
        sys.modules.update({'insightface': insightface, 'insightface.utils': utils, 'insightface.utils.face_align': align})

        class FakeDetector:
            def get(self, img):
                return [SimpleNamespace(bbox=np.array([10, 10, 40, 40], dtype=np.float32),
                                        det_score=0.96, kps=np.array([[20, 20], [30, 20], [25, 27], [20, 35], [30, 35]], dtype=np.float32))]

        args = SimpleNamespace(download=False, images_zip=str(images_zip), annotations_zip=str(annotations_zip),
                               output=str(root / 'results'), limit=0, save_first_images=2, preview_count=12,
                               save_crops=True, save_predictions=True, device='cpu', det_size=640,
                               det_thresh=0.05, eval_thresh=0.5, iou_thresh=0.5)
        try:
            metrics = wider_eval.main(args, lambda args: (FakeDetector(), ['CPUExecutionProvider']), 'fake')
        finally:
            for key, module in originals.items():
                if module is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = module

        out = Path(args.output)
        assert metrics['images_processed'] == 3
        assert len((out / 'per_image.csv').read_text(encoding='utf-8').splitlines()) == 4
        assert len(list((out / 'visualizations').rglob('*.jpg'))) == 2
        assert len(list((out / 'aligned_faces').rglob('*.jpg'))) == 2
        assert len(list((out / 'wider_predictions').rglob('*.txt'))) == 2
        assert metrics['alignment']['crops_saved'] == 2
        assert metrics['parameters']['save_first_images'] == 2
        print('PASS: all images measured, visualizations/crops/TXT limited to first two images')

if __name__ == '__main__':
    run_test()
