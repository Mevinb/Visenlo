"""Run the bundled Reactor X engine in Fooocus, without launching another app."""

from __future__ import annotations

import gc
import os
import threading
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .fooocus_settings import DEFAULTS

_lock = threading.RLock()
_pipeline = None


def models_path():
    return Path(os.environ.get("REACTORX_MODELS", Path(__file__).parent / "models")).resolve()


def model_status(swapper_model="inswapper_128.onnx"):
    root = models_path()
    model = swapper_model.partition("@")[0]
    required = [f"insightface/models/buffalo_l/{name}.onnx" for name in
                ("det_10g", "2d106det", "1k3d68", "genderage", "w600k_r50")]
    required.append(model)
    missing = [name for name in required if not (root / name).is_file()]
    optional = [name for name in ("bisenet_resnet_34.onnx", "xseg_1.onnx", "codeformer.onnx")
                if not (root / name).is_file() and not (root / "restoration" / name).is_file()]
    text = "Required models ready." if not missing else "Missing required models: " + ", ".join(missing)
    text += " Full parsing, occlusion and restoration models ready." if not optional else " Optional models missing: " + ", ".join(optional)
    return text


def _rgb(image):
    if isinstance(image, Image.Image):
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (3, 4) or array.dtype != np.uint8:
        raise ValueError("Reactor X expects an RGB/RGBA uint8 image")
    return np.ascontiguousarray(array[:, :, :3])


def cleanup():
    global _pipeline
    with _lock:
        _pipeline = None
        gc.collect()


def swap_face(generated_img, source_img=None, *, references=None, settings=None,
              source_face_idx=None, target_face_idx=None, swapper_model=None, interrupted=None):
    """RGB in/out. Configuration and processing share one lock across all callers.

    Four references describe ONE identity, exactly as in the standalone app.
    Fooocus owns saving; no duplicate standalone output is written.
    Failures propagate so callers can report an unswapped result accurately.
    """
    global _pipeline
    from .reactorx import PipelineConfig, ReactorXPipeline

    options = {**DEFAULTS, **(settings or {})}
    if source_face_idx is not None:
        options["source_index"] = source_face_idx
    if target_face_idx is not None:
        options["target_index"] = target_face_idx
    if swapper_model is not None:
        options["swapper_model"] = swapper_model
    if references is None:
        references = [options[f"reference_{i}"] for i in range(1, 5)]
        if source_img is not None:
            references[0] = source_img
    references = [cv2.cvtColor(_rgb(item), cv2.COLOR_RGB2BGR)
                  for item in references if item is not None]
    if not references:
        raise ValueError("Upload a reference face or select a character reference before generating")
    if len(references) > 4:
        raise ValueError("Reactor X supports up to four references of the same person")
    target = cv2.cvtColor(_rgb(generated_img), cv2.COLOR_RGB2BGR)
    config = PipelineConfig(**{f.name: options[f.name] for f in fields(PipelineConfig)
                               if f.name in options}, save_swaps=False)
    root = models_path()
    # Prevent InsightFace from unexpectedly downloading an analysis pack.
    missing = [name for name in ("det_10g", "2d106det", "1k3d68", "genderage", "w600k_r50")
               if not (root / "insightface/models/buffalo_l" / f"{name}.onnx").is_file()]
    if missing:
        raise FileNotFoundError("Reactor X buffalo_l models missing: " + ", ".join(missing))
    with _lock:
        try:
            if _pipeline is None or Path(_pipeline.models_path) != root:
                _pipeline = ReactorXPipeline(str(root), config)
            else:
                _pipeline.update_config(config)
            result, status = _pipeline.process(
                references, target, int(options["source_index"]), int(options["target_index"]),
                options["swapper_model"], match_mode=options["match_mode"], interrupted=interrupted)
            return cv2.cvtColor(result, cv2.COLOR_BGR2RGB), status
        finally:
            if options["release_models"]:
                cleanup()


def apply_generated(images, settings, fallback_reference=None, report=print, interrupted=lambda: False):
    """Preserve generated originals on errors and report every outcome."""
    options = dict(settings)
    if not any(options.get(f"reference_{i}") is not None for i in range(1, 5)):
        options["reference_1"] = fallback_reference
    results, statuses = [], []
    for image in images:
        if interrupted():
            raise InterruptedError("Reactor X cancelled")
        try:
            result, status = swap_face(image, settings=options, interrupted=interrupted)
        except InterruptedError:
            raise
        except Exception as exc:
            result, status = image, f"Reactor X failed; original retained: {exc}"
        results.append(result)
        statuses.append(status)
        report(status)
    return results, statuses
