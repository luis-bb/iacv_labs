# CVC Assignment 3 — integrated webcam application

This version uses the models **actually contained in `assignment3.zip`**:

| Task | Model | Original file |
|---|---|---|
| Detection / 5-point alignment | SCRFD inside InsightFace `buffalo_l` | Previous SCRFD app |
| Facial expressions | Fine-tuned DINOv2-small | `Face_Analysis_SCRFD_DINOv2/models/finetuned_fer/` |
| Apparent age + dataset-defined gender | **One UTKFace ResNet18 multitask model** | `model_checkpoints/resnet18_lr3e4.pt` |
| Identity | **ArcFace** recognition component of `buffalo_l` | `gallery/ai_model.py` + `gallery/embeddings/*.npy` |

**Important:** The received age/gender checkpoint is ResNet18, not a DINOv2 checkpoint. The received recognition model is ArcFace, not a DINOv2 identifier. The source also contains an older `utk_resnet18.pt`; we use the more fully documented `resnet18_lr3e4.pt` checkpoint. Identity embeddings are private biometric data; they are intentionally **not included** in the generated distribution.

## Setup

1. Extract this folder under `assignment3/`, next to your existing `gallery/` folder. This allows auto-detection of `../gallery/embeddings`. Alternatively, pass `--gallery-dir` explicitly.
2. Activate `conda activate cvc-a2` (Python 3.11, with the working PyTorch+CUDA stack you already have).
3. Run `python check_environment.py`. The `opencv-python` build must have GUI `WIN32UI`, not `NONE`. To fix OpenCV if necessary:
   ```powershell
   python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
   python -m pip install opencv-python==4.11.0.86
   ```
   Install missing packages as needed: `python -m pip install -r requirements_existing_env.txt`. If `insightface` is already working, do not unnecessarily reinstall it or change your PyTorch build.
4. Check your local `buffalo_l` model pack is installed under `~/.insightface/models/buffalo_l` (normally already present from your SCRFD experiments). First-time model acquisition may require Internet; the actual camera pipeline uses no cloud inference.

## Run

With expressions and age/gender:
```powershell
python face_analysis_webcam.py --source 0 --width 640 --height 480 --detector-device cpu --device auto
```

To additionally match faces to the **existing consent-based gallery**, specify a calibrated cosine threshold:
```powershell
python face_analysis_webcam.py --source 0 --identity-threshold 0.5 --gallery-dir "..\gallery\embeddings" --landmarks --stats-csv results/perf.csv
```
`0.5` is an *unvalidated example*, not a universal or validated threshold. You must assess genuine and impostor matching (including unenrolled participants) before claiming reliable Unknown rejection. If the threshold is not supplied, identification is off, rather than inventing a confidence score.

Common options:
```powershell
python face_analysis_webcam.py --help
python face_analysis_webcam.py --source myvideo.mp4 --analysis-every 2
python face_analysis_webcam.py --source 0 --no-expression --identity-threshold 0.5
python face_analysis_webcam.py --source 0 --no-identity
```

## Keys

- **Q / Esc**: exit; **P**: pause.
- **E**: toggle facial expressions.
- **A**: toggle apparent age; **G**: toggle dataset-defined gender label. Both share the *same* ResNet18 forward pass if either is enabled.
- **I**: toggle identification (when enabled at startup).
- **R**: reload the gallery files (after adding/removing a person).
- **K**: show/hide five facial landmarks; **H**: show/hide help.

## Gallery management (only consenting volunteers)

The original gallery has named `1_Name.npy` 512-D ArcFace embeddings, already produced with the same buffalo_l model. There is no need to re-enrol just to run this app. If you have under 20 consenting participants, you can manage them with:

```powershell
python gallery_cli.py --gallery-dir "..\gallery\embeddings" list
python gallery_cli.py --gallery-dir "..\gallery\embeddings" add --name PersonA --images "C:\photos\face1.jpg" "C:\photos\face2.jpg" --consent-confirmed
python gallery_cli.py --gallery-dir "..\gallery\embeddings" remove --name PersonA
```

Only embeddings are saved by this new CLI. You retain control over your source photos. Deleting a participant removes their embeddings, and pressing **R** refreshes the running webcam's in-memory gallery. To purge every person's embeddings: `python gallery_cli.py --gallery-dir "..\gallery\embeddings" clear --confirm-clear`.

**Security:** do not commit gallery embeddings, the old `kaggle.json`, or identifiable webcam footage to a public repository. All inference is local. No face tracking or identity association between frames. The original academic assignment requires volunteer consent and a gallery of fewer than 20 people.

## Technical details

- SCRFD detects **all** faces on each frame and returns box, confidence, 5 landmarks, aligned BGR crop, and optional **ArcFace** 512-D embedding.
- When identification is enabled, SCRFD + ArcFace use the **same `FaceAnalysis.get()` invocation**, not separate image detections. Inference for identity adds recognition computation per face but no extra detector pass.
- DINOv2 evaluates the cropped faces in one batch.
- UTKFace ResNet18 evaluates the same crops, in one batch for both age and gender heads; outputs approximate age in years (and age-decade estimate) and male/female categories defined by UTKFace, not a person's verified age or gender identity. The checkpoint's race head is not used.
- Matching uses cosine similarity with the existing 512-D gallery templates; candidates below the threshold produce `Unknown`. Similarity is **not** a probability.
- Low-confidence expressions and gender labels are marked uncertain. Thresholds on softmax outputs are not calibrated confidence estimates.
- `--analysis-every N` reduces the attribute inference frequency but **does not carry labels between frames**, since this assignment excludes tracking. Detection remains on every frame.
- `--stats-csv` records latency, face counts, and FPS, but no faces, names, attributes, or biometric vectors.

## Verification

```powershell
python -m unittest discover -s tests -v
```

No webcam is accessible in the build environment; validate capture device, GPU and FPS on your own PC. The supplied original age/gender evaluation reports an approximate **4.996-year MAE** and **91.20% gender accuracy** on its held-out UTKFace split. These are source-reported results, not tests of the integrated webcam app, and real-world performance may differ.

**Limitations versus full assignment:** the application has detection, FER, age/gender, consent-gallery identity matching, and basic runtime logging; calibration of identity threshold, multi-person robustness experiments, fairness analysis, and quantitative evaluation of the complete system remain to be performed.
