"""Optional age and dataset-defined gender classifier plugin interface.

A plugin is not a trained model: it must be supplied later by the user.
The application never invents age/gender predictions.

Plugin API:
  module_file.py::PredictorClass (use CLI --age-plugin module_file:PredictorClass)
  PredictorClass(model_dir: str|None, device: str)
  .predict_batch(faces: list[PIL.Image.Image]) -> list[dict]

Age dict: {"age_years": 31.7, "confidence": 0.8} OR {"age_range": "30-39"}
Gender dict: {"label": "dataset-class", "confidence": 0.83}
The labels should faithfully match the dataset used for training.
"""
from __future__ import annotations

import importlib
from pathlib import Path


class PluginError(RuntimeError):
    pass


def load_plugin(spec: str | None, model_dir: str | None, device: str):
    if not spec:
        return None
    if ":" not in spec:
        raise PluginError("Expected --age-plugin module:ClassName (or gender equivalent)")
    module_name, class_name = spec.split(":", 1)
    if not module_name or not class_name:
        raise PluginError("Plugin format must be module:ClassName")
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
        inst = cls(model_dir=model_dir, device=device)
    except (ImportError, AttributeError, TypeError) as exc:
        raise PluginError(f"Unable to load plugin {spec!r}: {exc}") from exc
    if not callable(getattr(inst, "predict_batch", None)):
        raise PluginError(f"Plugin {spec!r} has no predict_batch(faces) method")
    return inst


def check_plugin_results(module_name, outputs, n_expected):
    if not isinstance(outputs, (list, tuple)) or len(outputs) != n_expected:
        raise PluginError(f"{module_name} must return {n_expected} results, got {type(outputs).__name__}")
    if not all(isinstance(out, dict) for out in outputs):
        raise PluginError(f"{module_name} results must be dictionaries")
    return outputs


def format_attribute(kind: str, result: dict, threshold: float = .40) -> str:
    """Represent low-confidence labels as uncertain, not as ground truth."""
    if not result:
        return "unavailable"
    conf = result.get("confidence")
    if conf is not None and float(conf) < threshold:
        return "uncertain"
    if kind == "age":
        if result.get("age_range") is not None:
            return str(result["age_range"])
        if result.get("age_years") is not None:
            return f"~{float(result['age_years']):.0f} years"
        return "unavailable"
    label = result.get("label")
    if label is None:
        return "unavailable"
    if conf is None:
        return str(label)
    return f"{label} {float(conf):.0%}"
