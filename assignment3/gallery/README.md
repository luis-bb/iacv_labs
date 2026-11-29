# Face gallery

The gallery uses InsightFace's `buffalo_l` face detector and ArcFace-style
recognition model. Its pretrained models are for non-commercial research; check
the [InsightFace license](https://github.com/deepinsight/insightface) before use.
The model files are downloaded on first use and inference runs locally.

From the project root, install the dependencies in the existing environment:

```bash
uv pip install --python .venv/bin/python insightface onnxruntime opencv-python
```

Create `gallery/staging`, then put photos of **one person** there. Each photo
must contain exactly one detectable face. Enroll that person with:

```bash
uv run --no-project .venv/bin/python gallery/manage.py add "Person Name"
```

Processed photos move to `gallery/images` and embeddings are saved in
`gallery/embeddings`. Repeat with photos of the next person. Enrollment stops
on errors; previously enrolled images remain saved.

Test a photo with:

```bash
uv run --no-project .venv/bin/python gallery/manage.py match path/to/photo.jpg --threshold 0.5
```

The threshold is an example, not a validated setting. Calibrate it with genuine
and different-person comparisons from your camera and gallery. Matches below
the threshold are excluded; the remaining top five vote for a name, or the
result is `Unknown`. Adjust the number of votes with `--k`.

For a camera integration, use `from gallery.manage import identify_faces` and
call `identify_faces(frame, threshold=your_threshold)` on an OpenCV BGR frame.
It returns `(bounding_box, name)` pairs, with `None` for unknown faces. No camera
loop is included.
