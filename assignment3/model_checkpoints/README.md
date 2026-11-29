# Model interfaces

## Importing from another Python module

Keep the project root on Python's import path. A script placed in the project
root can use these imports directly:

- Attribute model: `from models.models_cnn import MainModel`.
- Embedding extraction: `from gallery.ai_model import extract, extract_faces`.
- Gallery matching: `from gallery.manage import add_bunch, retrieve, identify_faces`.

The dotted paths above are the Python module names; do not import the gallery
functions as standalone `manage` or `ai_model` modules from the project root.

## Attribute model: loading a checkpoint

Use `MainModel` from [models_cnn.py](../models/models_cnn.py) with a checkpoint
from this folder. The current file is `resnet18_lr3e4.pt`.

Checkpoints produced by [train_save.py](../models/train_save.py) contain:

- `backbone`: the architecture name (`resnet18` or `dinov2_vitb14`).
- `model_state_dict`: the trained weights.
- Training and dataset metadata, which are not needed for inference.

Load a trusted checkpoint with PyTorch's weights-only loading option and CPU
mapping. Instantiate `MainModel` with the saved backbone and `pretrained=False`,
then load `model_state_dict` with strict matching. Move the model to the chosen
device, put it in evaluation mode, and run predictions with inference mode
enabled. Load the model once and reuse it.

The exact calls, in order, are:

1. Import PyTorch with `import torch`.
2. Load with `checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)`.
3. Construct with `model = MainModel(checkpoint["backbone"], pretrained=False)`.
4. Load weights with `model.load_state_dict(checkpoint["model_state_dict"], strict=True)`.
5. Select a device and call `model.to(device)` followed by `model.eval()`.

`checkpoint_path` is a file path, not a module name. Relative paths such as
`model_checkpoints/resnet18_lr3e4.pt` are relative to the process's working
directory; an absolute path avoids that dependency.

The model source code is required alongside the checkpoint. Older files under
`models/model_checkpoints` may have a different format or architecture.
DINOv2 may download architecture code through PyTorch Hub on first use, even
with pretrained weight downloading disabled.

## Attribute model: input

- Supply RGB PIL images of individual face crops.
- Apply the model's `preprocess` transform: resize to 224 x 224, convert to a
  tensor, and normalize with the training-time ImageNet mean and standard
  deviation. Do not normalize again.
- Batch the transformed images into a tensor shaped **N x 3 x 224 x 224**,
  where N is the number of faces, and move it to the model's device.
- Pass this tensor to the model's forward call.

For one RGB PIL face image, the input call is
`batch = model.preprocess(face_image).unsqueeze(0).to(device)`.
Then call `outputs = model(batch)` inside a `torch.inference_mode()` context.
`model(batch)` invokes the forward method; there is no separate `predict`
method. Access results with keys such as `outputs["age_reg"]`.

## Attribute model: output

The forward call returns a dictionary:

| Key | Tensor shape | Meaning |
| --- | --- | --- |
| `age_reg` | N | Estimated age in years, as a float |
| `age_class` | N x 12 | Logits for decades: 0-9, 10-19, ..., 110-119 |
| `gender` | N x 2 | Logits for UTKFace labels: 0 = male, 1 = female |
| `race` | N x 5 | Logits for UTKFace labels: 0 = white, 1 = black, 2 = asian, 3 = indian, 4 = other |

Select the highest-scoring class for classification outputs. Softmax converts
logits into probability-like scores, but these are not calibrated confidence
guarantees. `age_reg` is already an estimate in years. These outputs predict
dataset labels, not verified personal attributes.

## ArcFace model: embeddings

Names use the separate ArcFace model in
[ai_model.py](../gallery/ai_model.py), not the attribute checkpoints.
It uses InsightFace's `buffalo_l` model pack, downloaded on first use.

| Function | Input | Output |
| --- | --- | --- |
| `extract` | Image file path containing exactly one detectable face | Normalized 512-dimensional NumPy embedding |
| `extract_faces` | Three-channel OpenCV BGR image | List of bounding-box/embedding pairs |

After importing the functions, call `embedding = extract(image_path)` for a
file, or `faces = extract_faces(bgr_image)` for an in-memory image.
Each item in `faces` can be unpacked as `bbox, embedding`.
The ArcFace model initializes lazily on the first call and is reused; callers
do not need to load it themselves.

Bounding boxes contain left, top, right, and bottom pixel coordinates.
`extract_faces` returns an empty list if no faces are detected.
`extract` raises an error if the image cannot be read or does not contain
exactly one detectable face.

Do not apply the attribute model's RGB preprocessing to ArcFace's BGR input.
Use the same ArcFace extractor for enrollment and recognition.

## Gallery: enrolling and retrieving names

The functions are in [manage.py](../gallery/manage.py):

### `add_bunch`

- Call: `count = add_bunch("Person Name")`.
- Input: the person's name.
- Reads photos of that person from `gallery/staging`; each must contain exactly
  one detectable face.
- Saves embeddings in `gallery/embeddings`, moves photos to `gallery/images`,
  and updates the image count in `gallery/status.json`.
- Returns the number of images enrolled. Process one person's photos at a time.

### `retrieve`

- Call: `name = retrieve(embedding, threshold=similarity_threshold, k=5)`.
- Input: a 512-dimensional embedding, required keyword argument `threshold`,
  and optional `k` (default 5).
- Returns the matched name as a string, or `None` when no match qualifies.
- Compares embeddings using cosine similarity, excludes scores below the
  threshold, and lets the remaining top `k` embeddings vote for a name.
  Ties favor the strongest individual match.
- `threshold` must be between -1 and 1, and `k` must be at least 1. Calibrate
  the threshold using separate same-person and different-person examples.
- An empty gallery returns `None`. Enrolled embeddings must be available
  under `gallery/embeddings`; the attribute checkpoint does not contain names.

### `identify_faces`

- Call: `matches = identify_faces(bgr_image, threshold=similarity_threshold, k=5)`.
- Input: an OpenCV BGR image, required keyword argument `threshold`, and
  optional `k` (default 5).
- Combines `extract_faces` and `retrieve`.
- Returns a list of bounding-box/name pairs. Unmatched names are `None`;
  no detected faces produces an empty list.

`similarity_threshold` is the numeric threshold chosen through calibration.
It must be supplied by keyword, not as a second positional argument.
Each item in `matches` can be unpacked as `bbox, name`.

For attributes and names together, use `extract_faces` once, pass each
embedding to `retrieve`, and use the corresponding face crop as input to the
attribute model.
