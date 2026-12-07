"""Native Gradio 3 controls for Fooocus; no standalone server or UI imports."""

import json
from pathlib import Path

import gradio as gr
from PIL import Image

from .fooocus_settings import DEFAULTS, SWAPPER_CHOICES, execution_lock, from_values


def run_uploaded(targets, *values):
    from .fooocus_bridge import cleanup, swap_face
    from modules.private_logger import log
    from ldm_patched.modules import model_management

    settings = from_values(values)
    if not targets:
        raise gr.Error("Upload at least one target image.")
    if not any(settings[f"reference_{i}"] is not None for i in range(1, 5)):
        raise gr.Error("Upload at least one reference of the person to swap.")
    gallery, reports = [], []
    yield gallery, "Waiting for Fooocus to finish any current generation..."
    with execution_lock:
        model_management.unload_all_models()
        try:
            for index, target in enumerate(targets):
                path = target if isinstance(target, str) else target.name
                name = Path(path).name
                try:
                    with Image.open(path) as image:
                        result, status = swap_face(image, settings=settings)
                    metadata = [("Reactor X", "reactorx", status),
                                ("Reactor X settings", "reactorx_settings", json.dumps({
                                    key: val for key, val in settings.items()
                                    if not key.startswith("reference_") or key == "reference_quality"}))]
                    saved = log(result, metadata)
                    gallery.append((saved, name))
                    reports.append(f"[{index + 1}/{len(targets)}] {name}: {status}")
                except Exception as exc:
                    reports.append(f"[{index + 1}/{len(targets)}] {name}: FAILED - {exc}")
                yield gallery.copy(), "\n".join(reports)
        finally:
            cleanup()


def build_panel(enabled, image_component):
    from .fooocus_bridge import model_status

    controls = {"enabled": enabled}
    with gr.Accordion("Reactor X — Face Swap", open=True):
        gr.Markdown("Swap faces after generation, or process uploaded images below. "
                    "Use up to four references **of the same person**. If all are empty, "
                    "generation uses the selected character's best frontal reference. "
                    "Face indices count from left to right, starting at 0.")
        for pair in ((1, 2), (3, 4)):
            with gr.Row():
                for index in pair:
                    controls[f"reference_{index}"] = image_component(
                        label=f"Reference {index}" + (" (optional)" if index > 1 else ""),
                        source="upload", type="numpy", height=180)
        with gr.Row():
            controls["source_index"] = gr.Slider(0, 10, value=0, step=1, label="Reference face index")
            controls["target_index"] = gr.Slider(0, 10, value=0, step=1, label="Target face index")
            controls["match_mode"] = gr.Radio([("Manual (target index)", "index"),
                                               ("Gender match (leftmost match)", "gender")],
                                              value="index", label="Face matching")
        with gr.Row():
            controls["swapper_model"] = gr.Dropdown(SWAPPER_CHOICES, value=DEFAULTS["swapper_model"], label="Face swap model",
                info="Explicit @256/@512/@1024/@2048 always uses that resolution. Higher boosts take longer.")
            controls["quality_mode"] = gr.Radio([("Best likeness", "best_likeness"), ("Manual", "manual")],
                value="best_likeness", label="Quality mode", info="Plain inswapper compares 128/256/512px and finishing candidates.")
        controls["mouth_mode"] = gr.Radio([("Swap lips, keep teeth", "swap_lips_keep_teeth"),
            ("Keep entire target mouth", "keep_target_mouth"), ("Swap entire mouth", "swap_mouth")],
            value="swap_lips_keep_teeth", label="Mouth handling")
        with gr.Accordion("Restoration and scene preservation", open=False):
            with gr.Row():
                controls["codeformer_enabled"] = gr.Checkbox(value=True, label="CodeFormer restoration")
                controls["codeformer_verify_identity"] = gr.Checkbox(value=True, label="Reject restoration that reduces likeness")
                controls["occluder_enabled"] = gr.Checkbox(value=True, label="XSeg occlusion protection")
            with gr.Row():
                for key, label in (("codeformer_weight", "CodeFormer fidelity"),
                                   ("color_strength", "Target color matching"),
                                   ("sharpen_strength", "Face sharpening")):
                    controls[key] = gr.Slider(0, 1, value=DEFAULTS[key], step=.05, label=label)
        with gr.Accordion("Detection, verification and memory", open=False):
            with gr.Row():
                controls["min_face_size"] = gr.Slider(24, 256, value=48, step=4, label="Minimum face size")
                controls["reference_quality"] = gr.Slider(0, 1, value=.20, step=.01, label="Reference quality threshold")
                controls["verification_threshold"] = gr.Slider(0, 1, value=.30, step=.01, label="Identity verification threshold")
            with gr.Row():
                controls["det_size"] = gr.Slider(320, 1280, value=640, step=160, label="Detection resolution")
                controls["det_size_max"] = gr.Slider(640, 2560, value=1280, step=160, label="Adaptive detection maximum")
            controls["release_models"] = gr.Checkbox(value=True, label="Release swap models after each image",
                info="Reduces VRAM pressure. Disable to reuse models within a batch; they are still released when the job finishes.")
        with gr.Accordion("Model status", open=False):
            status = gr.Markdown(model_status())
            recheck = gr.Button("Re-check models", size="sm")
            recheck.click(model_status, controls["swapper_model"], status, queue=False)
            controls["swapper_model"].change(model_status, controls["swapper_model"], status, queue=False)
        ordered = [controls[key] for key in DEFAULTS]
        controls["match_mode"].change(lambda mode: gr.update(interactive=mode == "index"),
                                      controls["match_mode"], controls["target_index"], queue=False)
        with gr.Accordion("Swap uploaded images (no generation)", open=False):
            targets = gr.File(file_count="multiple", file_types=["image"], label="Target images")
            run = gr.Button("Run Reactor X on uploaded images", variant="primary")
            output = gr.Gallery(label="Swapped images", columns=3, height=420, object_fit="contain")
            report = gr.Textbox(label="Pipeline report", lines=5)
            run.click(run_uploaded, [targets] + ordered, [output, report])
            gr.Markdown("Completed swaps are saved in Fooocus outputs and its image log.")
    return ordered
