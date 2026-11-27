"""Run SCRFD-10GF detection + landmark alignment + shared WIDER evaluation."""
import numpy as np
from wider_eval import main, parse_cli


def make_detector(args):
    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    available = ort.get_available_providers()
    if args.device == 'cuda' and 'CUDAExecutionProvider' not in available:
        raise RuntimeError(f'CUDAExecutionProvider not available: {available}')
    gpu = args.device != 'cpu' and 'CUDAExecutionProvider' in available
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if gpu else ['CPUExecutionProvider']
    app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection'], providers=providers)
    app.prepare(ctx_id=0 if gpu else -1, det_size=(args.det_size, args.det_size),
                det_thresh=args.det_thresh)
    if not getattr(app.models['detection'], 'use_kps', False):
        raise RuntimeError('Selected SCRFD model does not predict 5 landmarks')
    for _ in range(3):
        app.get(np.zeros((args.det_size, args.det_size, 3), dtype=np.uint8))
    used = app.models['detection'].session.get_providers()
    return app, used


if __name__ == '__main__':
    a = parse_cli('scrfd')
    main(a, make_detector, 'SCRFD-10GF (buffalo_l, detection only)',
         'InsightFace + ONNX Runtime')
