"""Settings presets stored as JSON under the user's config directory.

``~/.config/visenlo/presets/<name>.json`` (or ``%APPDATA%/visenlo`` on
Windows). A special ``last`` preset is written automatically after each run.

A preset holds the studio's Fine-tune choices under their on-screen labels.
``settings_to_config`` turns them into a PipelineConfig; ``settings_from_record``
recovers them from the edit record stored in a saved result.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from .pipeline import PipelineConfig
from .restoration import RESTORERS

RESTORER_LABELS = {"Off": None, **{spec.label: key for key, spec in RESTORERS.items()}}
MOUTH_MODES = {"Swap lips, keep teeth": "swap_lips_keep_teeth",
               "Keep entire target mouth": "keep_target_mouth",
               "Swap entire mouth": "swap_mouth"}
EYE_MODES = {"Swap eyes (default)": "swap", "Keep target eyes / gaze": "keep_target_eyes"}
MASK_MODES = {"Parsed face region (recommended)": "region", "Classic box": "box"}
BLEND_MODES = {"Multi-band (seamless)": "multiband", "Alpha feather": "alpha"}
PRECISION_MODES = {"Auto (FP16 on GPU)": "auto", "FP32 only": "fp32", "FP16": "fp16"}
SETTING_KEYS = ("quality_mode", "swapper_model", "min_face_size", "verify_threshold", "color_strength",
                "restorer", "codeformer_weight", "restoration_blend", "sharpen_strength", "occluder_enabled",
                "mouth_mode", "eye_mode", "mask_mode", "blend_mode", "precision", "dealias", "debug_masks")
SETTING_DEFAULTS = {
    "quality_mode": "Best likeness", "swapper_model": "inswapper_128.onnx", "min_face_size": 24,
    "verify_threshold": .30, "color_strength": .25, "restorer": "CodeFormer", "codeformer_weight": .9,
    "restoration_blend": .7, "sharpen_strength": .5, "occluder_enabled": True,
    "mouth_mode": "Swap lips, keep teeth", "eye_mode": "Swap eyes (default)",
    "mask_mode": "Parsed face region (recommended)", "blend_mode": "Multi-band (seamless)",
    "precision": "Auto (FP16 on GPU)", "dealias": False, "debug_masks": False,
}


def settings_to_config(settings: dict) -> PipelineConfig:
    s = {**SETTING_DEFAULTS, **{k: v for k, v in settings.items() if v is not None}}
    restorer = RESTORER_LABELS.get(str(s["restorer"]).replace(" (not installed)", ""), "codeformer")
    return PipelineConfig(
        min_face_size=int(s["min_face_size"]),
        verification_threshold=float(s["verify_threshold"]),
        color_strength=float(s["color_strength"]),
        codeformer_enabled=restorer is not None,
        restorer=restorer or "codeformer",
        codeformer_weight=float(s["codeformer_weight"]),
        restoration_blend=float(s["restoration_blend"]),
        sharpen_strength=float(s["sharpen_strength"]),
        occluder_enabled=bool(s["occluder_enabled"]),
        quality_mode="best_likeness" if str(s["quality_mode"]).startswith("Best") else "manual",
        mouth_mode=MOUTH_MODES.get(str(s["mouth_mode"]), "swap_lips_keep_teeth"),
        eye_mode=EYE_MODES.get(str(s["eye_mode"]), "swap"),
        mask_mode=MASK_MODES.get(str(s["mask_mode"]), "region"),
        blend_mode=BLEND_MODES.get(str(s["blend_mode"]), "multiband"),
        inswapper_precision=PRECISION_MODES.get(str(s["precision"]), "auto"),
        boost_dealias=bool(s["dealias"]),
        debug_masks=bool(s["debug_masks"]),
    )


# Studio setting -> (field of a saved result's edit record, on-screen labels).
_RECORD_FIELDS = {
    "min_face_size": ("min_face_size", None), "verify_threshold": ("verification_threshold", None),
    "color_strength": ("color_strength", None), "sharpen_strength": ("sharpen_strength", None),
    "restoration_blend": ("restoration_blend", None), "codeformer_weight": ("codeformer_weight", None),
    "occluder_enabled": ("occluder_enabled", None), "dealias": ("boost_dealias", None),
    "restorer": ("restorer", RESTORER_LABELS), "mouth_mode": ("mouth_mode", MOUTH_MODES),
    "eye_mode": ("eye_mode", EYE_MODES), "mask_mode": ("mask_mode", MASK_MODES),
    "blend_mode": ("blend_mode", BLEND_MODES), "precision": ("inswapper_precision", PRECISION_MODES),
}


def settings_from_record(record: dict) -> dict:
    """Studio settings, under their on-screen labels, that reproduce a saved result.

    `record` is the edit record read from the file (visenlo.metadata). Values
    it does not hold keep the studio defaults.
    """
    stored = record.get("settings")
    if not isinstance(stored, dict):
        stored = {}
    settings = dict(SETTING_DEFAULTS)
    for key, (field, labels) in _RECORD_FIELDS.items():
        if field not in stored:
            continue
        value = stored[field]
        settings[key] = value if labels is None else next(
            (label for label, engine in labels.items() if engine == value), settings[key])
    if "quality_mode" in stored:
        settings["quality_mode"] = "Best likeness" if stored["quality_mode"] == "best_likeness" else "Manual"
    if record.get("model"):
        settings["swapper_model"] = str(record["model"])
    return settings


def config_dir() -> Path:
    override = os.environ.get("VISENLO_CONFIG_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        return base / "visenlo"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "visenlo"


def presets_dir() -> Path:
    path = config_dir() / "presets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._ -]+", "", str(name)).strip().replace(" ", "_")
    return slug[:48] or "preset"


def list_presets() -> list[str]:
    return sorted(p.stem for p in presets_dir().glob("*.json"))


def save_preset(name: str, settings: dict) -> str:
    path = presets_dir() / f"{_slug(name)}.json"
    path.write_text(json.dumps(settings, indent=2, sort_keys=True))
    return path.stem


def load_preset(name: str) -> dict:
    path = presets_dir() / f"{_slug(name)}.json"
    if not path.is_file():
        raise FileNotFoundError(f"No preset named '{name}'")
    data = json.loads(path.read_text())
    return data if isinstance(data, dict) else {}


def delete_preset(name: str) -> bool:
    path = presets_dir() / f"{_slug(name)}.json"
    if path.is_file():
        path.unlink()
        return True
    return False
