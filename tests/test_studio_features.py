"""Edit records, history, reference check and second pass (no inference, no network)."""
import os
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

import app
import visenlo.pipeline as pipeline_module
from visenlo.engine import FaceRecord
from visenlo.metadata import edit_record, embed, parse_record, read_record
from visenlo.pipeline import (FaceAssignment, FaceReport, PipelineConfig, ReferenceCheck, ReferenceSet,
                              VisenloPipeline)
from visenlo.presets import SETTING_DEFAULTS, SETTING_KEYS, settings_from_record, settings_to_config

CUSTOM = {**SETTING_DEFAULTS, "quality_mode": "Manual", "swapper_model": "inswapper_128.onnx@512",
          "min_face_size": 40, "verify_threshold": .45, "color_strength": .1, "restorer": "GFPGAN 1.4",
          "codeformer_weight": .6, "restoration_blend": .35, "sharpen_strength": .2, "occluder_enabled": False,
          "mouth_mode": "Keep entire target mouth", "eye_mode": "Keep target eyes / gaze",
          "mask_mode": "Classic box", "blend_mode": "Alpha feather", "precision": "FP32 only", "dealias": True}


def _report(index=0, label="Person A (maya)"):
    return FaceReport(index, (10, 12, 50, 60), 4, "default", np.float32(.61234), .6, True, "GFPGAN 1.4 blend=0.35",
                      .5, label, ["strength 60%"])


def _record(settings=CUSTOM, reports=None):
    return edit_record(settings["swapper_model"], settings_to_config(settings),
                       [_report()] if reports is None else reports)


def _encoded(suffix, rng):
    pixels = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(suffix, pixels)
    assert ok
    return pixels, encoded.tobytes()


def _saved(folder, name, record=None, modified=None, rng=None):
    rng = rng or np.random.default_rng(1)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(embed(_encoded(".png", rng)[1], record))
    if modified is not None:
        os.utime(path, (modified, modified))
    return path


# --- edit record -------------------------------------------------------------
def test_png_record_roundtrips_and_leaves_pixels_untouched(tmp_path, rng):
    pixels, encoded = _encoded(".png", rng)
    record = _record()
    stamped = embed(encoded, record)
    assert parse_record(stamped) == record and parse_record(encoded) is None
    assert np.array_equal(cv2.imdecode(np.frombuffer(stamped, np.uint8), cv2.IMREAD_COLOR), pixels)
    path = tmp_path / "result.png"
    path.write_bytes(stamped)
    assert read_record(path) == record
    with Image.open(path) as image:
        image.load()
        assert image.text["Software"] == "Visenlo"
        assert image.text["Description"] == ("AI-edited image (face swap) made with Visenlo, "
                                             "model inswapper_128.onnx@512")


def test_record_names_the_edit_but_no_person(rng):
    record = _record()
    assert record["ai_modified"] is True and record["edit"] == "face swap"
    face = record["faces"][0]
    assert face == {"index": 0, "bbox": [10, 12, 50, 60], "boost": 4, "profile": "default",
                    "similarity": .612, "verified": True, "restoration": "GFPGAN 1.4 blend=0.35",
                    "notes": ["strength 60%"]}
    assert "maya" not in str(record) and "Person" not in str(record)
    assert record["settings"]["restorer"] == "gfpgan_1.4"
    assert _record({**CUSTOM, "restorer": "Off"})["settings"]["restorer"] is None


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n\x00\x00", b"\xff\xd8\xff\xe0",
                                  b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x09tEXtvisenlo\x00{" + b"\x00" * 4,
                                  b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0atEXtvisenlo\x00[]" + b"\x00" * 4])
def test_unreadable_or_foreign_files_have_no_record(data, rng):
    assert parse_record(data) is None
    jpeg = _encoded(".jpg", rng)[1]
    assert embed(jpeg, _record()) == jpeg
    encoded = _encoded(".png", rng)[1]
    assert embed(encoded, None) == encoded and embed(encoded, {}) == encoded


def test_settings_survive_a_record_roundtrip():
    restored = settings_from_record(_record())
    assert restored == {**CUSTOM, "debug_masks": False}
    assert settings_to_config(restored) == settings_to_config(CUSTOM)
    assert settings_from_record(_record({**CUSTOM, "restorer": "Off"}))["restorer"] == "Off"
    # Fields a record lacks keep the studio defaults.
    assert settings_from_record({"model": "reswapper_256.onnx"}) == {**SETTING_DEFAULTS,
                                                                    "swapper_model": "reswapper_256.onnx"}
    assert settings_from_record({}) == SETTING_DEFAULTS
    assert settings_from_record({"settings": "mouth_mode"}) == SETTING_DEFAULTS


def _stubbed_pipeline(tmp_path, monkeypatch, config):
    pipe = VisenloPipeline(str(tmp_path / "models"), config)
    monkeypatch.setattr(pipe, "_ensure_swapper", lambda *a: object())
    monkeypatch.setattr(pipe, "_detect_adaptive", lambda image: [_target()])
    monkeypatch.setattr(pipe, "_swap_face", lambda frame, record, reference, *a, **k: (
        frame.copy(), _report(label=reference.label), {}))
    return pipe


def _target():
    kps = np.array([[20, 25], [40, 25], [30, 35], [22, 50], [38, 50]], np.float32)
    return FaceRecord(SimpleNamespace(kps=kps), (10, 10, 50, 60), np.empty((0, 2), np.float32),
                      np.array([1, 0], np.float32), .9, quality=.8)


def test_saved_swap_carries_its_record(tmp_path, monkeypatch):
    pipe = _stubbed_pipeline(tmp_path, monkeypatch, PipelineConfig(restorer="gpen_bfr_512"))
    target = _target()
    reference = ReferenceSet(target.embedding, [target], [], "Person A (maya)")
    image = np.full((100, 100, 3), 90, np.uint8)
    output = pipe.swap(image, [FaceAssignment(reference)], "inswapper_128.onnx@256")
    assert output.saved_path.startswith(str(tmp_path / "outputs"))
    record = read_record(output.saved_path)
    assert record == output.metadata
    assert record["model"] == "inswapper_128.onnx@256" and record["settings"]["restorer"] == "gpen_bfr_512"
    assert [face["index"] for face in record["faces"]] == [0] and "maya" not in str(record)
    assert np.array_equal(cv2.imread(output.saved_path), image)


def test_record_can_be_switched_off(tmp_path, monkeypatch):
    pipe = _stubbed_pipeline(tmp_path, monkeypatch, PipelineConfig(embed_metadata=False))
    target = _target()
    output = pipe.swap(np.zeros((100, 100, 3), np.uint8),
                       [FaceAssignment(ReferenceSet(target.embedding, [target], [], "A"))])
    assert output.metadata == {} and read_record(output.saved_path) is None


# --- reference check -----------------------------------------------------------
def _face(embedding, x=0, quality=.8):
    vector = None if embedding is None else np.asarray(embedding, np.float32)
    kps = np.array([[x + 2, 2], [x + 8, 2], [x + 5, 5], [x + 3, 8], [x + 7, 8]], np.float32)
    return FaceRecord(SimpleNamespace(kps=kps, embedding=vector, normed_embedding=vector),
                      (x, 0, x + 60, 60), kps.copy(), vector, .9, quality=quality)


def _detector(pipe, monkeypatch, detections):
    monkeypatch.setattr(pipe, "_ensure_analysis", lambda: None)
    monkeypatch.setattr(pipe, "_detect_adaptive", lambda image: detections[int(image[0, 0, 0])])
    monkeypatch.setattr(pipeline_module, "parse_face", lambda image, record, parser: record)
    return [np.full((200, 200, 3), i, np.uint8) for i in range(len(detections))]


@pytest.fixture
def pipe(tmp_path):
    return VisenloPipeline(str(tmp_path / "models"), PipelineConfig(save_swaps=False))


def test_reference_check_reports_every_photo_instead_of_stopping(pipe, monkeypatch):
    images = _detector(pipe, monkeypatch, [
        [_face([0, 1]), _face([1, 0], 80)],          # group photo, person at index 1
        [_face([1, 0], quality=.05)],                 # same person, too blurry
        [_face([0, 1]), _face([.2, .98], 80)],        # the person is not in it
        [],                                           # no face at all
    ])
    checks = pipe.inspect_references(images, source_index=1)
    assert [check.used for check in checks] == [True, False, False, False]
    # Only the stranger stops a swap; the blurry and the empty photo are left out.
    assert [check.blocks for check in checks] == [False, False, True, False]
    first, blurry, stranger, empty = checks
    assert first.face_index == 1 and first.boxes == [(0, 0, 60, 60), (80, 0, 140, 60)]
    assert first.agreement == pytest.approx(1.0) and first.quality == pytest.approx(.8) and not first.reason
    assert blurry.face_index == 0 and "quality 0.05, needs 0.20" in blurry.reason
    assert "does not match" in stranger.reason and stranger.face_index is None
    assert stranger.agreement == pytest.approx(.2, abs=.01)
    assert empty.boxes == [] and "No face" in empty.reason


def test_reference_check_explains_what_a_swap_would_raise(pipe, monkeypatch):
    cases = {
        "out of range": ([[_face([1, 0])]], 3),
        "ambiguous": ([[_face([1, 0])], [_face([1, 0]), _face([1, 0], 80)]], 0),
        "no usable identity embedding": ([[_face(None)]], 0),
    }
    for expected, (detections, index) in cases.items():
        images = _detector(pipe, monkeypatch, detections)
        checks = pipe.inspect_references(images, index)
        assert not checks[-1].used and checks[-1].blocks and expected in checks[-1].reason
        with pytest.raises((ValueError, RuntimeError)) as raised:
            pipe.analyze_references(images, index)
        if expected != "no usable identity embedding" or isinstance(raised.value, ValueError):
            assert expected in str(raised.value)


def test_reference_check_matches_the_identity_a_swap_builds(pipe, monkeypatch):
    detections = [[_face([1, 0], quality=.05)], [_face([1, 0]), _face([0, 1], 80)], [_face([1, .1])]]
    images = _detector(pipe, monkeypatch, detections)
    checks = pipe.inspect_references(images, source_index=0)
    reference = pipe.analyze_references(images, source_index=0)
    used = [check.photo for check in checks if check.used]
    assert used == [1, 2] and len(reference.records) == 2 and not any(check.blocks for check in checks)
    assert [check.face_index for check in checks] == [0, 0, 0]
    assert reference.records[0] is detections[1][0] and reference.records[1] is detections[2][0]


def _check_inputs(galleries, identities=("(none)",) * 4, indices=(0, 0, 0, 0)):
    return [*galleries, *identities, *indices, 24]


def test_reference_check_ui_shows_one_picture_and_reason_per_photo():
    seen = []

    class Pipeline:
        def inspect_references(self, images, index):
            seen.append((len(images), index))
            return [ReferenceCheck(0, [(5, 5, 40, 50), (60, 5, 95, 50)], True, "", 1, .82, 1.0),
                    ReferenceCheck(1, [(5, 5, 40, 50)], False, "Too blurry or turned away to use.", 0, .1),
                    ReferenceCheck(2, [(5, 5, 40, 50)], False, "Reference photo 3 does not match.", agreement=.08,
                                   blocks=True)]

    def pipeline(config):
        assert app._run_lock.locked() and config.min_face_size == 24
        return Pipeline()

    with patch.object(app, "get_pipeline", side_effect=pipeline), \
         patch.object(app, "_load_bgr", return_value=np.zeros((100, 120, 3), np.uint8)):
        gallery, note = app.check_references(*_check_inputs(
            [["a1.png", "a2.png", "a3.png", "a4.png", "a5.png"], None, None, None],
            ("(none)", "maya", "(none)", "(none)"), (1, 0, 0, 0)))
    assert seen == [(4, 1)] and gallery["visible"]
    captions = [caption for _, caption in gallery["value"]]
    assert captions == ["A1 · used", "A2 · left out", "A3 · stops swap"]
    group, crop, _ = (image for image, _ in gallery["value"])
    assert group.size == (120, 100) and crop.size == (35, 45)
    # The chosen face is boxed in Person A's color, the other one in the neutral color.
    assert group.getpixel((60, 30)) == app.SLOT_COLORS["A"] and group.getpixel((5, 30)) == app.KEEP_COLOR
    assert "**Person A** · 1 of 3 photo(s) used · only the first 4 photos count" in note
    assert "Photo 1 · used · face 1 of 2 · quality 0.82 · match 1.00" in note
    assert "Photo 2 · left out · Too blurry" in note
    assert "Photo 3 · stops the swap · Reference photo 3 does not match. Best match 0.08." in note
    assert "set the reference face index" in note and "Remove or replace the photo that stops the swap" in note
    assert "No photo is usable" not in note
    assert "**Person B** uses the saved identity 'maya'." in note


def test_reference_check_ui_needs_photos_and_reports_missing_models():
    with pytest.raises(app.gr.Error, match="Add reference photos"):
        app.check_references(*_check_inputs([None] * 4, ("maya", "(none)", "(none)", "(none)")))

    def broken(config):
        raise FileNotFoundError("Install the buffalo_l analysis pack before swapping")

    with patch.object(app, "get_pipeline", side_effect=broken), \
         pytest.raises(app.gr.Error, match="Reference check unavailable: Install the buffalo_l"):
        app.check_references(*_check_inputs([["a.png"], None, None, None]))
    assert not app._run_lock.locked()


def test_reference_check_ui_flags_a_person_without_a_usable_photo():
    pipeline = SimpleNamespace(inspect_references=lambda images, index: [
        ReferenceCheck(0, [], reason="No face found in this photo."),
        ReferenceCheck(1, [(5, 5, 40, 50)], reason="Too blurry or turned away to use.", agreement=-.004)])
    with patch.object(app, "get_pipeline", return_value=pipeline), \
         patch.object(app, "_load_bgr", return_value=np.zeros((60, 60, 3), np.uint8)):
        gallery, note = app.check_references(*_check_inputs([None, None, ["c1.png", "c2.png"], None]))
    assert [caption for _, caption in gallery["value"]] == ["C1 · left out", "C2 · left out"]
    assert "**Person C** · 0 of 2 photo(s) used" in note and "a swap with this person would stop" in note
    assert "Photo 1 · left out · No face found in this photo." in note and "Best match 0.00." in note
    assert "reference face index" not in note


# --- history -------------------------------------------------------------------
@pytest.fixture
def outputs(tmp_path):
    app._history_preview.cache_clear()
    with patch.object(app, "MODELS", tmp_path / "models"):
        yield tmp_path / "outputs"
    app._history_preview.cache_clear()


def test_history_lists_finished_results_newest_first(outputs):
    assert app.load_history() == ([], [], "No saved results yet. Finished swaps are saved to outputs/ and appear here.")
    old = _saved(outputs, "2026-12-01_00.png", _record(), 1000)
    new = _saved(outputs, "2026-12-02_00.png", None, 3000)
    middle = _saved(outputs, "2026-12-01_01.png", _record(), 2000)
    (outputs / "2026-12-02_01.png").write_bytes(b"")           # reserved, still being written
    (outputs / "broken.png").write_bytes(b"not an image")
    (outputs / "notes.txt").write_text("ignored")
    (outputs / "clip_swapped.mp4").write_bytes(b"video")
    (outputs / "folder.png").mkdir()
    previews, paths, note = app.load_history()
    assert paths == [str(new), str(middle), str(old)]
    assert [caption for _, caption in previews] == [new.name, middle.name, old.name]
    assert all(max(image.size) <= 320 for image, _ in previews)
    assert note.startswith("Showing 3 saved result(s), newest first.")


def test_history_shows_the_latest_results_when_there_are_many(outputs):
    for index in range(5):
        _saved(outputs, f"2026-12-01_{index:02d}.png", None, 1000 + index)
    with patch.object(app, "HISTORY_LIMIT", 2):
        previews, paths, note = app.load_history()
    assert [os.path.basename(path) for path in paths] == ["2026-12-01_04.png", "2026-12-01_03.png"]
    assert note.startswith("Showing the latest 2 of 5 saved result(s)")


def test_history_item_explains_how_a_result_was_made(outputs):
    made = _saved(outputs, "made.png", _record())
    plain = _saved(outputs, "plain.png")
    odd = _saved(outputs, "odd.png", {"settings": {"restoration_blend": "a lot"}, "faces": [{"index": 0}]})
    paths = [str(made), str(plain), str(odd)]
    image, details, selected = app.show_history_item(paths, SimpleNamespace(index=0))
    assert image == selected == str(made)
    assert "**made.png** · inswapper_128.onnx@512 · Manual" in details
    assert "Restorer GFPGAN 1.4 · blend 0.35 · Classic box · Alpha feather" in details
    assert "Keep entire target mouth · Keep target eyes / gaze · color 0.10 · sharpen 0.20" in details
    assert "Face 0 · x4 default · similarity 0.612 · verified · restoration GFPGAN 1.4 blend=0.35" in details
    assert "carries no saved settings" in app.show_history_item(paths, SimpleNamespace(index=[1, 0]))[1]
    assert "cannot read" in app.show_history_item(paths, SimpleNamespace(index=2))[1]
    assert app.show_history_item(paths, SimpleNamespace(index=7))[2] is None
    made.unlink()
    with pytest.raises(app.gr.Error, match="no longer in outputs"):
        app.show_history_item(paths, SimpleNamespace(index=0))


def test_history_settings_load_into_fine_tune(outputs):
    made = _saved(outputs, "made.png", _record())
    with patch.object(app.gr, "Info") as told:
        updates = app.apply_history_settings(str(made))
    assert [update["value"] for update in updates] == [{**CUSTOM, "debug_masks": False}[key] for key in SETTING_KEYS]
    told.assert_called_once_with("Settings of made.png are loaded into Fine-tune.")
    foreign = _saved(outputs, "foreign.png", _record({**CUSTOM, "swapper_model": "retired_model.onnx"}))
    with patch.object(app.gr, "Info") as told:
        updates = app.apply_history_settings(str(foreign))
    assert "value" not in updates[SETTING_KEYS.index("swapper_model")]
    assert "retired_model.onnx" in told.call_args.args[0] and "current model stays" in told.call_args.args[0]
    assert updates[SETTING_KEYS.index("restorer")]["value"] == "GFPGAN 1.4"
    for path in (None, str(outputs / "gone.png"), str(_saved(outputs, "plain.png"))):
        with pytest.raises(app.gr.Error, match="carries its settings"):
            app.apply_history_settings(path)
    odd = _saved(outputs, "odd.png", {"settings": {"restoration_blend": "a lot"}})
    with pytest.raises(app.gr.Error, match="cannot read"):
        app.apply_history_settings(str(odd))


# --- second pass -----------------------------------------------------------------
def test_results_become_the_next_targets(tmp_path):
    first, second = tmp_path / "one.png", tmp_path / "two.png"
    first.write_bytes(b"x")
    second.write_bytes(b"x")
    pairs = [("/in/a.png", str(first)), ("/in/b.png", str(tmp_path / "deleted.png")), ("/in/c.png", str(second))]
    targets = app.results_to_targets(pairs)
    assert targets == [(str(first), None), (str(second), None)]
    assert app._paths(targets) == [str(first), str(second)]
    for empty in ([], None, [("/in/a.png", str(tmp_path / "deleted.png"))]):
        with pytest.raises(app.gr.Error, match="Run a swap first"):
            app.results_to_targets(empty)


# --- wiring ----------------------------------------------------------------------
def _ui(**kwargs):
    with patch.object(app, "_check_models", return_value=("", True)):
        ui = app.build_ui(**kwargs)
    by_label = {component.get("props", {}).get("label") or component.get("props", {}).get("value"): component["id"]
                for component in ui.config["components"]}
    return ui, by_label


def _dependency(ui, component, event="click"):
    return next(dependency for dependency in ui.config["dependencies"]
                if [component, event] in [list(target) for target in dependency["targets"]])


def test_new_controls_are_connected():
    ui, ids = _ui()
    check = _dependency(ui, ids["Check reference photos"])
    assert len(check["inputs"]) == 13 and check["api_name"] == "check_references"
    assert check["outputs"][0] == ids["Reference check · one picture per photo"]
    reuse = _dependency(ui, ids["Use results as new targets · second pass"])
    assert reuse["outputs"] == [ids["Target images"]]
    apply = _dependency(ui, ids["Use these settings"])
    assert len(apply["inputs"]) == 1 and len(apply["outputs"]) == len(SETTING_KEYS)
    assert apply["outputs"][SETTING_KEYS.index("swapper_model")] == ids["Face swap model"]
    assert apply["outputs"][SETTING_KEYS.index("restorer")] == ids["Face restorer"]
    assert _dependency(ui, ids["Saved results · newest first"], "select")
    assert _dependency(ui, ids["Refresh"])["api_name"] == "history"


def test_history_is_left_out_when_the_studio_is_open_to_others():
    ui, ids = _ui(history=False)
    assert "Saved results · newest first" not in ids and "Use these settings" not in ids
    assert "Check reference photos" in ids and "Swapped images" in ids
    assert not any(dependency.get("api_name") == "history" for dependency in ui.config["dependencies"])
