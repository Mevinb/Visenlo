"""Shared control order for Fooocus UI, worker and benchmark callers."""

import threading

# Standalone uploads and generation must never compete for the GPU.
execution_lock = threading.Lock()

DEFAULTS = {
    "enabled": False,
    "reference_1": None,
    "reference_2": None,
    "reference_3": None,
    "reference_4": None,
    "source_index": 0,
    "target_index": 0,
    "match_mode": "index",
    "swapper_model": "inswapper_128.onnx",
    "quality_mode": "best_likeness",
    "mouth_mode": "swap_lips_keep_teeth",
    "min_face_size": 48,
    "reference_quality": .20,
    "verification_threshold": .30,
    "color_strength": .25,
    "codeformer_enabled": True,
    "codeformer_weight": .9,
    "codeformer_verify_identity": True,
    "sharpen_strength": .5,
    "occluder_enabled": True,
    "det_size": 640,
    "det_size_max": 1280,
    "release_models": True,
}

SWAPPER_CHOICES = ["inswapper_128.onnx"] + [
    f"inswapper_128.onnx@{size}" for size in (256, 512, 1024, 2048)
] + ["reswapper_256.onnx"]


def default_args():
    return list(DEFAULTS.values())


def from_values(values):
    if len(values) != len(DEFAULTS):
        raise ValueError(f"Reactor X expects {len(DEFAULTS)} controls, received {len(values)}")
    return dict(zip(DEFAULTS, values))
