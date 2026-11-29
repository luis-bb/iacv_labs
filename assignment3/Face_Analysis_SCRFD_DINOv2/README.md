# CVC Assignment 3 — SCRFD + DINOv2 Fine-Tuned (webcam)

Python application that uses the **SCRFD detector already used in `facecam_SCRFD.py`** (InsightFace `buffalo_l`, detection module only), aligns **each** visible face with five landmarks, and runs a **separate fine-tuned DINOv2 expression classifier** on all aligned face crops in a batch. It operates on the local webcam or a local video file.

This is the **independent-model architecture**. Age and dataset-defined gender models are not yet trained; the application does not invent their predictions. The project already accepts separate optional classifiers through plugins when those models are available. No identity gallery/tracking is implemented.

## Files

```text
face_analysis_scrfd_dinov2/
├── face_analysis_webcam.py      # entry point: webcam/video, overlays, FPS, controls
├── scrfd_detector.py            # existing SCRFD architecture + alignment, fixed for multi-face
├── expression_dinov2.py        # batched expression inference
├── fer_finetuned_infer.py       # the original FineTunedFER model loader from your lab.zip
├── attribute_plugins.py        # interface for future independent age & gender models
├── models/finetuned_fer/       # fine-tuned model trained by you (included in FULL ZIP)
│   ├── encoder/{config.json,model.safetensors}
│   ├── processor/preprocessor_config.json
│   ├── head.pt
│   └── model_info.json
├── requirements_existing_env.txt
├── requirements_runtime.txt
└── tests/test_pipeline.py
```

The full package contains the expression model from your uploaded `lab.zip`. **It excludes `kaggle.json`**, all datasets and all prior experiment outputs.

## Quick start on Windows (existing `cvc-a2` environment)

1. Extract the full ZIP; open PowerShell in its directory.
2. Activate the environment in which SCRFD and DINOv2 already import correctly.
3. Install missing inference dependencies **without reinstalling torch or InsightFace**:

```powershell
conda activate cvc-a2
python -m pip install -r requirements_existing_env.txt
```

Check the existing SCRFD installation:

```powershell
python -c "import torch, cv2; from insightface.app import FaceAnalysis; print('CUDA:', torch.cuda.is_available())"
```

4. Run:

```powershell
python face_analysis_webcam.py --source 0
```

If the first webcam is unavailable, try `--source 1`. If you want to test on a video file:

```powershell
python face_analysis_webcam.py --source "C:\\Videos\\test.mp4"
```

On Windows `VideoCapture` initially uses DirectShow for camera indices, with a fallback to the default backend.

**If you only have the code-only ZIP**, copy your `finetuned_fer` folder into `models/finetuned_fer` (or use `--expression-model-dir "C:\\path\\to\\finetuned_fer"`). The folder must contain `encoder`, `processor`, `head.pt` and `model_info.json`.

## Controls

| Key | Action |
| --- | --- |
| Q or Esc | End; release webcam |
| P | Pause/resume frame capture |
| E | Enable/disable expressions |
| K | Show/hide SCRFD 5-point landmarks |
| H | Show/hide help text |
| A | Enable/disable age, if its model plugin is installed |
| G | Enable/disable dataset-defined gender labels, if installed |

There is no face identity matching and no storage of frames or crops.

## Performance settings

The default detector uses the **CPU**, matching your original `facecam_SCRFD.py`. The DINOv2 expression model uses PyTorch **CUDA** automatically, if available.

```powershell
# Lower webcam resolution, use SCRFD on CPU and CUDA for DINOv2 when available
python face_analysis_webcam.py --source 0 --width 640 --height 480 --detector-device cpu --device auto

# If onnxruntime-gpu is working in your environment, you can optionally use CUDA SCRFD
python face_analysis_webcam.py --detector-device cuda --device auto

# Save per-frame performance numbers (NO images, crops, identities)
python face_analysis_webcam.py --stats-csv results/perf.csv --resource-monitor

# Reduce DINOv2 invocations; frames without inference are labeled "skipped" (no tracking)
python face_analysis_webcam.py --analysis-every 2

# 112px SCRFD alignment option from your old script
python face_analysis_webcam.py --align-size 112
```

Important: PyTorch CUDA and ONNX Runtime CUDA are separate installations and may have different availability on Windows. The default allows PyTorch CUDA for expressions while SCRFD remains on CPU. To use the GPU for the detector, you need a correctly configured compatible `onnxruntime-gpu` runtime.

If the camera opens but `cv2.imshow()` fails with *The function is not implemented*, your environment probably contains a **headless OpenCV wheel**. In the webcam environment, remove conflicting headless packages and install GUI OpenCV (`opencv-python`). Because earlier RetinaFace benchmarks used headless wheels, using a separate Conda environment for the webcam may be safer than changing the old environment.

Use `--top-k 3` to show the three most likely expression categories per face.

The application displays approximate live FPS, number of faces, SCRFD detection time, attribute inference time, and (optionally) the process RAM and **PyTorch-reserved VRAM**. It does not claim that PyTorch-reserved VRAM is the total GPU VRAM consumed by every process. CSV provides frame-level timestamps and timing; no benchmark accuracy claims are made.

If performance is low, start with 640×480 and `--det-size 320` (with a likely recall trade-off for small faces), and use a CUDA-enabled environment for the DINOv2.

## Adding independent age / gender classifiers later

Each future model is loaded **independently**, not combined with the fine-tuned expression encoder. Provide a Python module on the `PYTHONPATH` with a class initialized as `PredictorClass(model_dir, device)` and implementing:

```python
class AgePredictor:
    def __init__(self, model_dir, device="auto"):
        # Load your previously trained age model here, once.
        raise NotImplementedError

    def predict_batch(self, faces_rgb_pil):
        # Return one dictionary per face, e.g.:
        # [{"age_years": 31.7, "confidence": 0.8}, ...]
        raise NotImplementedError
```

Gender-label model return example:

```python
[{"label": "dataset-defined-label", "confidence": 0.81}, ...]
```

After implementing them:

```powershell
python face_analysis_webcam.py --age-plugin age_infer:AgePredictor --age-model-dir models/age --gender-plugin gender_infer:GenderPredictor --gender-model-dir models/gender
```

The app avoids presenting age or gender until you supply a trained model. Predictions for apparent age and dataset-defined gender labels must not be interpreted as verified personal attributes or gender identity. FER labels describe visible facial configuration, **not inner emotional states**.

## About the assignment requirements

The PDF's §2.1, §3 and §6 require webcam/video, bounding boxes + confidence, landmarks/alignment, facial attributes, and FPS/latency; §9 recommends building the stages incrementally. This version implements:

- Webcam and alternative local video source, multi-face SCRFD boxes, detection confidence, keypoints/alignment
- Expression label + classifier confidence and configurable low-confidence indication
- Modular architecture for independent age/gender models (not yet implemented)
- Basic OpenCV UI with pause/resume and toggles, live performance overlay and CSV timing
- Local processing only: no cloud inference or remote API for frames

Still **to be implemented** for the *complete* assignment: trained age & gender models and their evaluations; optional consent-based identity gallery if you choose that extension; controlled performance tests; a final report and demonstration. The assignment explicitly excludes tracking and temporal identity association, so this code does not pretend to track people from frame to frame.

The original weights in your ZIP report AffectNet heldout accuracy ≈58.9% and BTFER cross-dataset accuracy ≈72.4%. These are **offline evaluations**, not measured webcam accuracy. The `finetuned_fer/summary.json` reports that the heldout AffectNet partition was not independently verified as the original official split.

## Known limitations and licensing

- The first SCRFD launch may need to download the InsightFace `buffalo_l` model pack if it isn't already present in your local cache; the user previously used this pack. After the model is cached and the fine-tuned model files are present, inference runs locally.
- DINOv2 is relatively computationally expensive on CPU; FPS depends on your actual hardware and how many faces are visible.
- The alignment uses an affine normalization based on 5 SCRFD landmarks. Visual quality may vary with pose, motion blur, cropping and lighting.
- The displayed confidence is a softmax score, **not a calibrated probability of correctness**. Threshold 0.40 is a UI heuristic only.
- Use models/datasets for an academic, informed-participation demonstration. Check InsightFace model licence before public model-weight distribution; this package includes only your fine-tuned DINOv2 weights and no SCRFD model weights.
- **Security:** your uploaded `lab.zip` contained a `kaggle.json` authentication file. This project intentionally does not copy it. Do not commit credentials to Git or share them publicly.
