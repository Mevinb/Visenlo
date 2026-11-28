"""Page-selection controller boundaries without loading model weights."""
from types import SimpleNamespace
import threading
from unittest.mock import patch

import numpy as np
import pytest

from visenlo.engine import FaceRecord
from visenlo.page_selection import assign_faces, make_page_selection, preview_scale
from visenlo.page_studio import (assignments_for_page, empty_state, keep_page,
                                 page_choices, page_view, paint_checked,
                                 paint_click, paint_thumbnail, scan_pages,
                                 sync_pages)
from visenlo.pipeline import SwapCancelled


def _face(x, y=30):
    return FaceRecord(None, (x, y, x + 20, y + 30), np.empty((0, 2), np.float32),
                      np.array([1, 0], np.float32), .9)


def _images_and_state(count=12):
    images = {"/pages/one.png": np.zeros((180, 400, 3), np.uint8),
              "/pages/two.png": np.full((180, 400, 3), 20, np.uint8)}
    state = empty_state(24)
    for path, image in images.items():
        records = [_face(5 + i * 30) for i in range(count)]
        state["pages"][path] = make_page_selection(path, image, records)
    return images, state


class _Detector:
    def __init__(self):
        self.cancel_event = threading.Event()
        self.calls = []

    def detect_page_faces(self, image):
        self.calls.append(int(image[0, 0, 0]))
        return [_face(10)]


def test_scan_reuses_unchanged_pages_and_preserves_assignments():
    images, state = _images_and_state()
    path = "/pages/one.png"
    selected = assign_faces(state["pages"][path], [1, 10], "A", {"strength": .6})
    state["pages"][path] = selected
    detector = _Detector()
    updates = list(scan_pages(list(images), detector, images.__getitem__, state, 24))
    assert [(completed, total) for _, completed, total in updates] == [(1, 2), (2, 2)]
    assert detector.calls == []
    assert updates[-1][0]["pages"][path] is selected
    assert selected.assignments == {1: "A", 10: "A"}
    assert state["pages"]["/pages/two.png"].assignments == {}


def test_changed_page_rescans_and_drops_its_previous_choices():
    images, state = _images_and_state()
    first = "/pages/one.png"
    second = "/pages/two.png"
    state["pages"][first] = assign_faces(state["pages"][first], [0], "A")
    state["pages"][second] = assign_faces(state["pages"][second], [2], "B")
    images[first] = np.full_like(images[first], 100)
    detector = _Detector()
    updated = list(scan_pages(list(images), detector, images.__getitem__, state, 24))[-1][0]
    assert detector.calls == [100]
    assert updated["pages"][first].assignments == {}
    assert updated["pages"][second].assignments == {2: "B"}
    assert state["pages"][first].assignments == {0: "A"}


def test_detector_setting_change_invalidates_all_page_selections():
    images, state = _images_and_state()
    detector = _Detector()
    updated = list(scan_pages(list(images), detector, images.__getitem__, state, 48))[-1][0]
    assert detector.calls == [0, 20]
    assert updated["min_face_size"] == 48
    assert all(len(page.records) == 1 for page in updated["pages"].values())
    assert len(state["pages"]["/pages/one.png"].records) == 12


def test_removed_pages_and_their_errors_are_pruned():
    _, state = _images_and_state()
    state["errors"]["/pages/removed.png"] = "bad image"
    updated = sync_pages(["/pages/two.png"], state, 24)
    assert list(updated["pages"]) == ["/pages/two.png"]
    assert updated["errors"] == {}
    assert len(state["pages"]) == 2


def test_scan_continues_after_bad_input_and_bounds_error_path():
    image = np.zeros((80, 80, 3), np.uint8)
    bad, good = "/private/pages/bad.png", "/private/pages/good.png"

    def load(path):
        if path == bad:
            raise ValueError(f"Unable to open {path}")
        return image

    detector = _Detector()
    updated = list(scan_pages([bad, good], detector, load, min_face_size=24))[-1][0]
    assert list(updated["pages"]) == [good]
    assert "bad.png" in updated["errors"][bad]
    assert "/private/pages" not in updated["errors"][bad]


def test_cancelled_scan_does_not_start_detection():
    detector = _Detector()
    detector.cancel_event.set()
    with pytest.raises(SwapCancelled):
        list(scan_pages(["page.png"], detector, lambda path: None))
    assert detector.calls == []


def test_preview_click_uses_natural_preview_coordinates_and_toggles():
    path = "wide-page.png"
    image = np.zeros((201, 2001, 3), np.uint8)
    page = make_page_selection(path, image, [_face(100), _face(1500)])
    state = {**empty_state(24), "pages": {path: page}}
    sx, sy = preview_scale(page)
    updated, index = paint_click(state, path, 1510 * sx, 45 * sy, "Person B",
                                 lambda path: image, {"strength": .4})
    assert index == 1
    assert updated["pages"][path].assignments == {1: "B"}
    assert updated["pages"][path].face_options[1] == {"strength": .4}
    assert state["pages"][path].assignments == {}
    removed, _ = paint_click(updated, path, 1510 * sx, 45 * sy, "B", lambda path: image)
    assert removed["pages"][path].assignments == {}
    assert removed["pages"][path].face_options == {}


def test_thumbnail_repeated_clicks_toggle_without_touching_other_page():
    images, state = _images_and_state()
    path, other = images
    assigned = paint_thumbnail(state, path, 10, "Person C", images.__getitem__)
    assert assigned["pages"][path].assignments == {10: "C"}
    assert assigned["pages"][other] is state["pages"][other]
    removed = paint_thumbnail(assigned, path, 10, "Person C", images.__getitem__)
    assert removed["pages"][path].assignments == {}


def test_checkbox_bulk_assignment_has_no_eight_face_limit_and_keeps_options():
    images, state = _images_and_state()
    path = next(iter(images))
    options = {"strength": .65, "mouth_mode": "keep_target_mouth", "eye_mode": "keep_target_eyes"}
    updated = paint_checked(state, path, [str(i) for i in range(12)], "D", images.__getitem__, options)
    page = updated["pages"][path]
    assert page.assignments == {i: "D" for i in range(12)}
    assert all(value == options for value in page.face_options.values())
    assert state["pages"][path].assignments == {}
    kept = keep_page(updated, path, images.__getitem__)
    assert kept["pages"][path].assignments == {} and kept["pages"][path].face_options == {}
    with pytest.raises(ValueError, match="Check one or more faces"):
        paint_checked(state, path, [], "A", images.__getitem__)


def test_page_view_shows_all_faces_and_preserves_original_output_dimensions():
    images, state = _images_and_state()
    path = next(iter(images))
    state["pages"][path] = assign_faces(state["pages"][path], [10], "B")
    view = page_view(state, path, images.__getitem__)
    assert view["image"].size == (400, 180)
    assert len(view["choices"]) == len(view["thumbnails"]) == 12
    assert view["choices"][10] == ("Face 10 · Person B", "10")
    assert "1 of 12 faces selected" in view["summary"]
    assert page_choices(state)[0][1] == path
    assert page_view(state, "not-scanned", images.__getitem__)["image"] is None


def test_run_plan_uses_only_reviewed_faces_and_retains_cached_detection_indices():
    images, state = _images_and_state()
    path = next(iter(images))
    options = {"strength": .35, "mouth_mode": "swap_mouth"}
    state["pages"][path] = assign_faces(state["pages"][path], [1, 10], "B", options)
    reference = object()
    assignments, records, finishing = assignments_for_page(state, path, images[path], {"B": reference}, 24)
    assert [a.target_index for a in assignments] == [1, 10]
    assert all(a.reference is reference and a.match_mode == "index" for a in assignments)
    assert records is state["pages"][path].records
    assert finishing == {1: options, 10: options}
    finishing[1]["strength"] = 1
    assert state["pages"][path].face_options[1]["strength"] == .35
    other = "/pages/two.png"
    assert assignments_for_page(state, other, images[other], {}, 24)[0] == []


def test_run_plan_requires_reference_for_each_assigned_person():
    images, state = _images_and_state()
    path = next(iter(images))
    state["pages"][path] = assign_faces(state["pages"][path], [10], "C")
    with pytest.raises(ValueError, match="Face 10.*Person C.*needs reference"):
        assignments_for_page(state, path, images[path], {"A": object()}, 24)


def test_run_plan_rejects_stale_page_or_detector_settings():
    images, state = _images_and_state()
    path = next(iter(images))
    changed = images[path].copy()
    changed[100, 100] = 255
    with pytest.raises(ValueError, match="changed"):
        assignments_for_page(state, path, changed, {}, 24)
    with pytest.raises(ValueError, match="settings changed"):
        assignments_for_page(state, path, images[path], {}, 48)
    with pytest.raises(ValueError, match="not been scanned"):
        assignments_for_page(state, "unscanned.png", images[path], {}, 24)
    with pytest.raises(ValueError, match="changed"):
        paint_thumbnail(state, path, 0, "A", lambda path: changed)


def test_image_callback_swaps_reviewed_subset_and_skips_untouched_page(tmp_config_dir):
    import app

    images, state = _images_and_state()
    path = next(iter(images))
    options = {"strength": .7, "eye_mode": "keep_target_eyes"}
    state["pages"][path] = assign_faces(state["pages"][path], [1, 10], "B", options)
    reference = object()
    calls = []

    class Pipeline:
        cancel_event = threading.Event()

        def swap(self, image, assignments, model, **kwargs):
            calls.append((assignments, kwargs))
            assert [a.target_index for a in assignments] == [1, 10]
            assert all(a.reference is reference for a in assignments)
            assert kwargs["target_records"] is state["pages"][path].records
            assert kwargs["face_options"] == {1: options, 10: options}
            return SimpleNamespace(image=image.copy(), status="reviewed faces complete",
                                   saved_path="selected-output.png", debug={})

    settings = {**app.SETTING_DEFAULTS, "min_face_size": 24}
    setting_values = [settings[key] for key in app.SETTING_KEYS]
    with patch.object(app, "_check_models", return_value=("", True)), \
         patch.object(app, "get_pipeline", return_value=Pipeline()), \
         patch.object(app, "_reference_sets", return_value={"B": reference}), \
         patch.object(app, "_load_bgr", side_effect=images.__getitem__):
        updates = list(app.run_images_with_page_selection(
            list(images), None, None, None, None, "(none)", "(none)", "(none)", "(none)",
            None, app.PAGE_MODE, 0, 0, 0, 0, 0, state,
            *(["Keep"] * app.MAX_MAP_FACES), *setting_values))
    assert len(calls) == 1
    assert len(updates[-1][0]) == 1
    assert "1 page(s) kept unchanged" in updates[-1][1]
    assert "two.png: kept unchanged" in updates[-1][1]


def test_image_callback_refuses_changed_pixels_before_calling_swap(tmp_config_dir):
    import app

    images, state = _images_and_state()
    path = next(iter(images))
    state["pages"][path] = assign_faces(state["pages"][path], [0], "A")
    changed = images[path].copy()
    changed[100, 100] = 1
    pipeline = SimpleNamespace(cancel_event=threading.Event(), swap=lambda *args, **kwargs: pytest.fail("stale page reached swap"))
    settings = {**app.SETTING_DEFAULTS, "min_face_size": 24}
    setting_values = [settings[key] for key in app.SETTING_KEYS]
    with patch.object(app, "_check_models", return_value=("", True)), \
         patch.object(app, "get_pipeline", return_value=pipeline), \
         patch.object(app, "_reference_sets", return_value={"A": object()}), \
         patch.object(app, "_load_bgr", return_value=changed):
        updates = list(app.run_images_with_page_selection(
            [path], None, None, None, None, "(none)", "(none)", "(none)", "(none)",
            None, app.PAGE_MODE, 0, 0, 0, 0, 0, state,
            *(["Keep"] * app.MAX_MAP_FACES), *setting_values))
    assert updates[-1][0] == []
    assert "1 failed" in updates[-1][1] and "page changed" in updates[-1][1]


def test_canvas_callback_records_ui_options_and_rearms_thumbnail_selection():
    import app

    images, state = _images_and_state()
    path = next(iter(images))
    event = app.gr.SelectData(None, {"index": (15, 45), "value": None})
    with patch.object(app, "_load_bgr", side_effect=images.__getitem__):
        painted = app.paint_page_canvas(state, path, "Person A", .8,
                                         "Keep entire target mouth", "Use global", event)
        page = painted[0]["pages"][path]
        assert page.assignments == {0: "A"}
        assert page.face_options[0] == {"strength": .8, "mouth_mode": "keep_target_mouth"}
        assert painted[3]["selected_index"] is None
        removed = app.paint_page_canvas(painted[0], path, "Person A", .8,
                                         "Keep entire target mouth", "Use global", event)
    assert removed[0]["pages"][path].assignments == {}
    assert state["pages"][path].assignments == {}


def test_page_ui_binds_clicks_to_rendered_page_and_queues_rapid_clicks():
    import app

    with patch.object(app, "_check_models", return_value=("", True)):
        ui = app.build_ui()
    for name in ("paint_page_canvas", "paint_page_thumbnail"):
        function_id, function = next((key, value) for key, value in ui.fns.items()
                                    if value.fn.__name__ == name)
        rendered_path = function.inputs[1]
        assert isinstance(rendered_path, app.gr.Textbox) and not rendered_path.visible
        dependency = next(value for value in ui.config["dependencies"] if value["id"] == function_id)
        assert dependency["trigger_mode"] == "multiple"
        assert function.concurrency_id == "page_selection" and function.concurrency_limit == 1


def test_cancel_scan_keeps_completed_page_accessible():
    import app

    images, _ = _images_and_state()
    paths = list(images)
    detector = _Detector()
    with patch.object(app, "get_pipeline", return_value=detector), \
         patch.object(app, "_load_bgr", side_effect=images.__getitem__):
        stream = app.scan_page_targets(paths, 24, empty_state(24), None)
        next(stream)  # Initial progress before detection.
        partial = next(stream)
        assert list(partial[0]["pages"]) == [paths[0]]
        detector.cancel_event.set()
        final = list(stream)[-1]
    assert "cancelled" in final[6]
    assert final[1]["value"] == paths[0] and final[7] == paths[0]
    assert len(final[1]["choices"]) == 1
    assert len(detector.calls) == 1
