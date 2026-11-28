"""App boundary tests (no inference, no network)."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

import app


def test_readiness_requires_analysis_but_not_optional_finishers(tmp_path):
    with patch.object(app, "MODELS", tmp_path):
        (tmp_path / "inswapper_128.onnx").write_bytes(b"present")
        assert not app._check_models()[1]
        analysis = tmp_path / "insightface/models/buffalo_l"
        analysis.mkdir(parents=True)
        for name in app.MODEL_SPECS[0][2]:
            (analysis / name).write_bytes(b"present")
        assert app._check_models()[1]
        (tmp_path / "inswapper_128.onnx").write_bytes(b"")
        assert not app._check_models()[1]
    assert not app._check_models("not-a-model")[1]
    assert not app._check_models(None)[1]


def test_orientation_and_paths():
    image = Image.new("RGB", (30, 10), "red")
    image.getexif()[274] = 6
    assert app._bgr(image).shape == (30, 10, 3)
    assert app._target_path(({"path": "/tmp/image.png"}, "caption")) == "/tmp/image.png"
    assert app._target_path([]) == ""
    assert app._upload_path(Path("/tmp/image.png")) == "/tmp/image.png"
    assert app._paths([("/a.png", None), {"path": "/b.png"}, ""]) == ["/a.png", "/b.png"]


def test_settings_to_config_maps_labels():
    cfg = app.settings_to_config({**app.SETTING_DEFAULTS, "restorer": "GFPGAN 1.4 (not installed)",
                                  "quality_mode": "Manual", "eye_mode": "Keep target eyes / gaze",
                                  "mask_mode": "Classic box", "precision": "FP32 only"})
    assert cfg.restorer == "gfpgan_1.4" and cfg.codeformer_enabled
    assert cfg.quality_mode == "manual" and cfg.eye_mode == "keep_target_eyes"
    assert cfg.mask_mode == "box" and cfg.inswapper_precision == "fp32"
    assert not app.settings_to_config({**app.SETTING_DEFAULTS, "restorer": "Off"}).codeformer_enabled


def test_batch_reports_failed_input_and_keeps_later_success(tmp_path, tmp_config_dir):
    class Output:
        def __init__(self, image):
            self.image, self.status, self.saved_path, self.debug = image, "Visenlo complete", None, {}

    class Pipeline:
        cancel_event = __import__("threading").Event()

        def analyze_references(self, images, idx, label=""):
            return object()

        def swap(self, target, assignments, model):
            return Output(target.copy())

    good, bad = tmp_path / "valid.png", tmp_path / "broken.png"
    Image.new("RGB", (32, 32), "red").save(good)
    bad.write_text("not an image")
    settings = [app.SETTING_DEFAULTS[k] for k in app.SETTING_KEYS]
    with patch.object(app, "_check_models", return_value=("", True)), patch.object(app, "get_pipeline", return_value=Pipeline()):
        updates = list(app.run_images([str(bad), str(good)], [str(good)], None, None, None, "(none)", "(none)", "(none)", "(none)",
                                      None, "Single face (index)", 0, 0, *(["Keep"] * app.MAX_MAP_FACES), *settings))
    assert updates[0][0] == []
    gallery, report = updates[-1][0], updates[-1][1]
    assert len(gallery) == 1
    assert "1 of 2 images completed · 1 failed" in report
    assert "broken.png: FAILED" in report and "valid.png: Visenlo complete" in report
    assert str(tmp_path) not in report
    assert len(updates[-1][2]) == 1  # before/after pair recorded


def test_missing_input_is_actionable():
    settings = [app.SETTING_DEFAULTS[k] for k in app.SETTING_KEYS]
    with pytest.raises(Exception, match="Select at least one target image"):
        list(app.run_images([], None, None, None, None, "(none)", "(none)", "(none)", "(none)", None,
                            "Single face (index)", 0, 0, *(["Keep"] * app.MAX_MAP_FACES), *settings))


def test_build_ui_and_png_gallery():
    with patch.object(app, "_check_models", return_value=("", True)):
        ui = app.build_ui()
    gallery = next(c for c in ui.blocks.values() if isinstance(c, app.gr.Gallery) and c.label == "Swapped images")
    pixels = np.random.default_rng(7).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    data = gallery.postprocess([Image.fromarray(pixels)])
    with Image.open(data.root[0].image.path) as downloaded:
        assert downloaded.format == "PNG" and np.array_equal(np.asarray(downloaded), pixels)


def test_gender_assigns_each_populated_person_and_manual_can_use_only_b():
    people = {"A": object(), "B": object(), "D": object()}
    assignments = app._assignments(people, "Gender match (auto)", 0, None, [], None)
    assert [assignment.reference for assignment in assignments] == [people["A"], people["B"], people["D"]]
    assert all(assignment.match_mode == "gender" for assignment in assignments)
    manual = app._assignments({"B": people["B"]}, "Map faces manually", 0, None,
                              ["Keep", "Person B"], None)
    assert len(manual) == 1 and manual[0].reference is people["B"] and manual[0].target_index == 1
    with pytest.raises(Exception, match="Person C.*no reference"):
        app._assignments(people, "Map faces manually", 0, None, ["Person C"], None)


def test_multi_face_anchor_requires_person_selection():
    pipeline = SimpleNamespace(detect_faces=lambda image: [object(), object()])
    with pytest.raises(Exception, match="Crop it to the person"):
        app._assignments({"A": object()}, "Looks like anchor photo", 0,
                         Image.new("RGB", (32, 32)), [], pipeline)


@pytest.mark.parametrize("embedding", [None, [np.nan, 1], [0, 0]])
def test_anchor_requires_a_usable_identity_embedding(embedding):
    pipeline = SimpleNamespace(detect_faces=lambda image: [SimpleNamespace(embedding=embedding)])
    with pytest.raises(Exception, match="no usable identity embedding"):
        app._assignments({"A": object()}, "Looks like anchor photo", 0,
                         Image.new("RGB", (32, 32)), [], pipeline)


def test_reference_slots_have_independent_indices_and_scalar_compatibility():
    calls = []

    class Pipeline:
        def analyze_references(self, images, index, label):
            calls.append((index, label))
            return object()

    galleries = [["a.png"], ["b.png"], None, ["d.png"]]
    with patch.object(app, "_load_bgr", return_value=np.zeros((32, 32, 3), np.uint8)):
        sets = app._reference_sets(Pipeline(), galleries, ["(none)"] * 4, [0, 1, 0, 3])
        assert list(sets) == ["A", "B", "D"]
        assert calls == [(0, "Person A"), (1, "Person B"), (3, "Person D")]
        calls.clear()
        app._reference_sets(Pipeline(), galleries, ["(none)"] * 4, 2)
        assert calls == [(2, "Person A"), (2, "Person B"), (2, "Person D")]


def test_picker_only_needs_analysis_and_keeps_configuration_out_of_active_runs():
    records = [SimpleNamespace(bbox=(0, 0, 20, 20), gender=0, age=30),
               SimpleNamespace(bbox=(25, 0, 45, 20), gender=1, age=40)]

    def get_pipeline(config):
        assert app._run_lock.locked()
        assert config.min_face_size == 24
        return SimpleNamespace(detect_faces=lambda image: records)

    with patch.object(app, "get_pipeline", side_effect=get_pipeline), \
         patch.object(app, "_check_models", return_value=("Missing default swapper", False)), \
         patch.object(app, "_load_bgr", return_value=np.zeros((50, 50, 3), np.uint8)):
        faces, note, *maps = app.detect_target_faces(["group.png"], 24)
    assert len(faces) == 2 and "unique match" in note
    assert maps[0]["visible"] and maps[1]["visible"] and not maps[2]["visible"]
    assert app.target_index_bounds(faces, 9)["value"] == 1
    assert app.target_index_bounds([], 3)["maximum"] == 10
    update, mode = app.pick_target_face(SimpleNamespace(index=1))
    assert update["value"] == 1 and mode == "Single face (index)"


def test_ui_group_selection_controls_are_connected():
    with patch.object(app, "_check_models", return_value=("", True)):
        ui = app.build_ui()
    components = {component.get("props", {}).get("label"): component for component in ui.config["components"]}
    assert components["Which face gets replaced"]["props"]["value"] == app.PAGE_MODE
    for slot in app.PERSON_SLOTS:
        assert f"Person {slot} · reference face index" in components
    picker = components["Faces in the first target (left → right)"]["id"]
    minimum = components["Minimum face size"]["id"]
    events = {tuple(target) for dependency in ui.config["dependencies"] for target in dependency["targets"]}
    assert (picker, "select") in events and (minimum, "change") in events


def test_image_ui_forwards_distinct_reference_faces_and_keeps_setting_positions(tmp_path, tmp_config_dir):
    image_path = tmp_path / "group.png"
    Image.new("RGB", (32, 32), "red").save(image_path)

    class Pipeline:
        cancel_event = __import__("threading").Event()

        def analyze_references(self, images, index, label):
            return SimpleNamespace(gender=index, label=label)

        def swap(self, target, assignments, model):
            assert [(a.reference.label, a.reference.gender, a.match_mode) for a in assignments] == [
                ("Person A", 0, "gender"), ("Person B", 1, "gender")]
            assert model == "inswapper_128.onnx"
            return SimpleNamespace(image=target, status="complete", saved_path=str(image_path), debug={})

    settings = [app.SETTING_DEFAULTS[key] for key in app.SETTING_KEYS]
    with patch.object(app, "_check_models", return_value=("", True)), \
         patch.object(app, "get_pipeline", return_value=Pipeline()) as get_pipeline:
        updates = list(app.run_images_with_sources([str(image_path)], [str(image_path)], [str(image_path)], None, None,
                                                  "(none)", "(none)", "(none)", "(none)", None,
                                                  "Gender match (auto)", 0, 0, 1, 0, 0,
                                                  *(["Keep"] * app.MAX_MAP_FACES), *settings))
    assert "1 of 1 images completed" in updates[-1][1]
    assert get_pipeline.call_args.args[0].min_face_size == app.SETTING_DEFAULTS["min_face_size"]
