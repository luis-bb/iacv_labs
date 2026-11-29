"""Quick environment and local-weight check (no webcam or cloud calls)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
print("Python:", sys.executable)
for path in [
    ROOT / "models/finetuned_fer/model_info.json",
    ROOT / "models/finetuned_fer/head.pt",
    ROOT / "models/finetuned_fer/encoder/model.safetensors",
    ROOT / "models/finetuned_fer/processor/preprocessor_config.json",
    ROOT / "checkpoints/resnet18_lr3e4.pt",
]:
    print("MODEL:", "OK" if path.exists() else "MISSING", path.relative_to(ROOT))
for name in ("cv2", "torch", "torchvision", "transformers", "onnxruntime", "insightface", "PIL"):
    try:
        mod = __import__(name)
        print(name, "OK", getattr(mod, "__version__", ""))
        if name == "torch":
            print("  CUDA:", mod.cuda.is_available())
        if name == "cv2":
            print("  GUI:", [s.strip() for s in mod.getBuildInformation().splitlines() if s.strip().startswith("GUI:")])
    except Exception as exc:
        print(name, "FAILED", type(exc).__name__, str(exc)[:200])
