"""Local preflight without opening the webcam or downloading any model."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "finetuned_fer"
REQUIRED = [
    MODEL / "model_info.json",
    MODEL / "encoder" / "config.json",
    MODEL / "encoder" / "model.safetensors",
    MODEL / "processor" / "preprocessor_config.json",
    MODEL / "head.pt",
]
print("Python:", sys.executable)
for path in REQUIRED:
    print("MODEL:", "OK" if path.is_file() else "MISSING", path.relative_to(ROOT))

for name in ("cv2", "torch", "transformers", "onnxruntime", "insightface", "PIL"):
    try:
        m = __import__(name)
        print(name, "OK", getattr(m, "__version__", ""))
        if name == "torch":
            print("  PyTorch CUDA:", m.cuda.is_available())
        elif name == "onnxruntime":
            print("  ONNX providers:", m.get_available_providers())
        elif name == "cv2":
            build = m.getBuildInformation()
            gui = [x.strip() for x in build.splitlines() if x.strip().startswith("GUI:")]
            print("  OpenCV GUI:", ", ".join(gui) if gui else "unknown")
    except Exception as exc:
        print(name, "FAILED", type(exc).__name__, str(exc)[:180])

print("\nIf any required model file is missing, use the FULL ZIP or copy your finetuned_fer folder.")
