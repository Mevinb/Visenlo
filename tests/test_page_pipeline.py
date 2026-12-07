"""Page scanning, cached face associations and per-face finishing controls."""
import copy
import importlib.util
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from visenlo.engine import FaceRecord
from visenlo.pipeline import (FaceAssignment, FaceReport, PipelineConfig,
                              ReferenceSet, SwapCancelled, VisenloPipeline, _copy_target_record)


def _face(box=(10, 10, 50, 60), quality=.8):
    x1, y1, x2, y2 = box
    kps = np.array([[x1 + 10, y1 + 15], [x2 - 10, y1 + 15], [(x1 + x2) / 2, y1 + 25],
                    [x1 + 12, y2 - 10], [x2 - 12, y2 - 10]], np.float32)
    points = np.tile(np.array([[x1 + 20, y1 + 20]], np.float32), (106, 1))
    face = SimpleNamespace(bbox=np.asarray(box, np.float32), kps=kps.copy(),
                           kps_raw=kps.copy(), landmark_2d_106=points.copy(),
                           landmark_3d_68=np.tile([x1 + 20, y1 + 20, 7], (68, 1)).astype(np.float32),
                           embedding=np.array([1, 0], np.float32))
    return FaceRecord(face, box, points, np.array([1, 0], np.float32), .9, quality=quality, gender=0)


@pytest.fixture
def pipe(tmp_path):
    return VisenloPipeline(str(tmp_path / "models"), PipelineConfig(save_swaps=False))


def _coordinate_image(height=384, width=640):
    image = np.zeros((height, width, 3), np.uint8)
    image[:, :, 0] = np.arange(width, dtype=np.uint16)[None, :] // 4
    image[:, :, 1] = np.arange(height, dtype=np.uint16)[:, None] // 4
    return image


def _scan_without_models(pipe, monkeypatch):
    monkeypatch.setattr(pipe, "_ensure_analysis", lambda: None)
    monkeypatch.setattr(pipe, "_detect_adaptive", lambda image: [])


def test_page_tiles_offset_all_geometry_without_mutating_detections(pipe, monkeypatch):
    _scan_without_models(pipe, monkeypatch)
    original = _face((15, 20, 55, 70))
    calls = []

    def detect(tile, det_size=None):
        offset = (int(tile[0, 0, 0]) * 4, int(tile[0, 0, 1]) * 4)
        calls.append(offset)
        return [original] if offset == (192, 128) else []

    monkeypatch.setattr(pipe, "_detect", detect)
    records = pipe.detect_page_faces(_coordinate_image(), tile_size=256)
    assert len(calls) == 6 and len(records) == 1
    record = records[0]
    assert record.bbox == (207, 148, 247, 198)
    np.testing.assert_array_equal(record.face.bbox, [207, 148, 247, 198])
    for key in ("kps", "kps_raw", "landmark_2d_106"):
        np.testing.assert_allclose(getattr(record.face, key), getattr(original.face, key) + [192, 128])
    np.testing.assert_allclose(record.landmarks, original.landmarks + [192, 128])
    np.testing.assert_allclose(record.face.landmark_3d_68[:, :2], original.face.landmark_3d_68[:, :2] + [192, 128])
    np.testing.assert_array_equal(record.face.landmark_3d_68[:, 2], original.face.landmark_3d_68[:, 2])
    assert original.bbox == (15, 20, 55, 70)
    np.testing.assert_array_equal(original.face.bbox, [15, 20, 55, 70])


def test_page_overlap_recovers_face_cut_by_first_tile_and_deduplicates(pipe, monkeypatch):
    _scan_without_models(pipe, monkeypatch)
    full = _face((30, 25, 90, 95), quality=.3)
    monkeypatch.setattr(pipe, "_detect_adaptive", lambda image: [full])
    global_boxes = [(30, 25, 90, 95), (230, 80, 270, 130), (420, 190, 460, 240)]

    def detect(tile, det_size=None):
        x, y = (int(tile[0, 0, 0]) * 4, int(tile[0, 0, 1]) * 4)
        records = []
        for a, b, c, d in global_boxes:
            box = (max(0, a - x), max(0, b - y), min(tile.shape[1], c - x), min(tile.shape[0], d - y))
            if box[0] < box[2] and box[1] < box[3]:
                records.append(_face(box))
        return records

    monkeypatch.setattr(pipe, "_detect", detect)
    records = pipe.detect_page_faces(_coordinate_image(), tile_size=256)
    assert [record.bbox for record in records] == global_boxes
    assert full.quality == .3  # merging did not modify the full-pass record


def test_small_page_uses_existing_detection_once(pipe, monkeypatch):
    _scan_without_models(pipe, monkeypatch)
    face = _face()
    monkeypatch.setattr(pipe, "_detect_adaptive", lambda image: [face])
    monkeypatch.setattr(pipe, "_detect", lambda *a, **k: pytest.fail("Small page was tiled"))
    assert pipe.detect_page_faces(np.zeros((200, 250, 3), np.uint8), tile_size=256) == [face]


def test_page_scan_cancel_is_checked_between_tiles(pipe, monkeypatch):
    _scan_without_models(pipe, monkeypatch)
    calls = []

    def detect(tile, det_size=None):
        calls.append(1)
        pipe.cancel_event.set()
        return []

    monkeypatch.setattr(pipe, "_detect", detect)
    with pytest.raises(SwapCancelled):
        pipe.detect_page_faces(_coordinate_image(), tile_size=256)
    assert len(calls) == 1


def _stub_swap(pipe, monkeypatch, calls):
    monkeypatch.setattr(pipe, "_ensure_swapper", lambda *a: object())
    monkeypatch.setattr(pipe, "_detect_adaptive", lambda *a: pytest.fail("Cached selection was redetected"))

    def swap_face(frame, record, reference, swapper, swapper_name, model_file, boost, index, cfg, **kwargs):
        calls.append((index, record, cfg, kwargs))
        record.masks["skin"] = np.ones((40, 40), np.float32)
        record.face.kps[0, 0] += 1
        return frame.copy(), FaceReport(index, record.bbox, 1, "default", .9, .9, True, "off", 0, reference.label), {}

    monkeypatch.setattr(pipe, "_swap_face", swap_face)


def test_cached_selection_keeps_index_order_and_does_not_retain_parser_masks(pipe, monkeypatch):
    calls = []
    _stub_swap(pipe, monkeypatch, calls)
    first, second = _face((100, 10, 140, 60)), _face()
    ref = ReferenceSet(first.embedding, [first], [], "A")
    output = pipe.swap(np.zeros((180, 180, 3), np.uint8), [FaceAssignment(ref, "index", 1)],
                       target_records=[first, second])
    assert len(calls) == 1 and calls[0][0] == 1
    assert output.faces[0].face_index == 1
    assert output.target_faces[0].bbox == first.bbox  # supplied order is preserved
    assert not first.masks and not second.masks
    assert calls[0][1] is not second and calls[0][1].face is not second.face
    assert calls[0][1].face.kps[0, 0] == second.face.kps[0, 0] + 1


def test_actual_insightface_records_support_session_deepcopy_and_offsets(pipe):
    # Load only the installed Face definition. Importing InsightFace's full
    # package initializes unrelated runtimes and is unnecessary for this check.
    spec = importlib.util.find_spec("insightface")
    if spec is None:
        pytest.skip("InsightFace is not installed")
    Face = runpy.run_path(str(Path(spec.origin).parent / "app" / "common.py"))["Face"]
    record = _face()
    record.face = Face(vars(record.face))
    record.masks["skin"] = np.ones((10, 10), np.float32)
    record.parsing_available = True
    record.review_metadata = {"notes": ["chosen"]}
    clones = copy.deepcopy([record, record])
    clone = clones[0]
    assert clone is clones[1] and clone is not record
    assert isinstance(clone.face, Face) and clone.face["kps"] is clone.face.kps
    assert not np.shares_memory(clone.face.kps, record.face.kps)
    assert not np.shares_memory(clone.masks["skin"], record.masks["skin"])
    assert clone.parsing_available and clone.review_metadata == record.review_metadata
    clone.review_metadata["notes"].append("copy")
    assert record.review_metadata["notes"] == ["chosen"]
    np.testing.assert_allclose(clone.face.normed_embedding, [1, 0])
    cached = pipe._cached_target_records([record], (100, 100, 3))[0]
    assert isinstance(cached.face, Face) and not cached.masks
    offset = _copy_target_record(record, 100, 200)
    np.testing.assert_array_equal(offset.face.kps, record.face.kps + [100, 200])
    assert isinstance(offset.face, Face)


@pytest.mark.parametrize("change", ["empty", "duplicate", "bbox", "keypoints", "nonfinite", "infinite"])
def test_invalid_cached_faces_fail_before_model_load(pipe, monkeypatch, change):
    monkeypatch.setattr(pipe, "_ensure_swapper", lambda *a: pytest.fail("Invalid input loaded models"))
    face = _face()
    records = [face]
    if change == "empty":
        records = []
    elif change == "duplicate":
        records = [face, face]
    elif change == "bbox":
        face.bbox = (0, 0, 200, 60)
    elif change == "keypoints":
        face.face.kps = face.face.kps[:4]
    elif change == "nonfinite":
        face.face.kps[0, 0] = np.nan
    else:
        face.face.kps[0, 0] = np.inf
    ref = ReferenceSet(face.embedding, [face], [], "A")
    with pytest.raises(ValueError, match="[Cc]ached|cached"):
        pipe.swap(np.zeros((100, 100, 3), np.uint8), [FaceAssignment(ref)], target_records=records)


@pytest.mark.parametrize("box,point", [
    ((0, 10, 40, 60), (-12, 25)),
    ((60, 10, 100, 60), (112, 25)),
    ((10, 0, 50, 40), (25, -12)),
    ((10, 60, 50, 100), (25, 112)),
])
def test_cached_border_faces_preserve_extrapolated_alignment_points(pipe, monkeypatch, box, point):
    calls = []
    _stub_swap(pipe, monkeypatch, calls)
    face = _face(box)
    face.face.kps[0] = point
    original = face.face.kps.copy()
    ref = ReferenceSet(face.embedding, [face], [], "A")
    output = pipe.swap(np.zeros((100, 100, 3), np.uint8), [FaceAssignment(ref)], target_records=[face])
    assert output.faces[0].face_index == 0
    # The stub changes x by one; the cached alignment was copied, not clamped.
    np.testing.assert_array_equal(calls[0][1].face.kps[0], np.asarray(point) + [1, 0])
    np.testing.assert_array_equal(face.face.kps, original)


def test_unselected_partial_face_does_not_block_cached_page_swap(pipe, monkeypatch):
    calls = []
    _stub_swap(pipe, monkeypatch, calls)
    selected, partial = _face(), _face((60, 10, 100, 60))
    partial.face.kps[:, 0] += 35
    original = partial.face.kps.copy()
    ref = ReferenceSet(selected.embedding, [selected], [], "A")
    output = pipe.swap(np.zeros((100, 100, 3), np.uint8), [FaceAssignment(ref, "index", 0)],
                       target_records=[selected, partial])
    assert [call[0] for call in calls] == [0]
    assert len(output.target_faces) == 2
    np.testing.assert_array_equal(output.target_faces[1].face.kps, original)
    np.testing.assert_array_equal(partial.face.kps, original)


def test_per_face_options_are_isolated_from_global_settings(pipe, monkeypatch):
    calls = []
    _stub_swap(pipe, monkeypatch, calls)
    first, second = _face(), _face((80, 10, 120, 60))
    ref = ReferenceSet(first.embedding, [first], [], "A")
    original_mouth, original_eye = pipe.config.mouth_mode, pipe.config.eye_mode
    pipe.swap(np.zeros((150, 150, 3), np.uint8), [FaceAssignment(ref, "index", 0), FaceAssignment(ref, "index", 1)],
              target_records=[first, second],
              face_options={0: {"strength": .4, "mouth_mode": "keep_target_mouth", "eye_mode": "keep_target_eyes"}})
    assert calls[0][2].mouth_mode == "keep_target_mouth" and calls[0][2].eye_mode == "keep_target_eyes"
    assert calls[0][3] == {"strength": .4}
    assert calls[1][2].mouth_mode == original_mouth and calls[1][2].eye_mode == original_eye
    assert calls[1][3] == {}
    assert (pipe.config.mouth_mode, pipe.config.eye_mode) == (original_mouth, original_eye)


@pytest.mark.parametrize("options", [{0: {"strength": np.nan}}, {0: {"strength": -1}},
                                    {0: {"mouth_mode": "unknown"}}, {0: {"eye_mode": "unknown"}},
                                    {0: {"unexpected": 1}}, {2: {"strength": .5}}])
def test_invalid_face_options_fail_before_models(pipe, monkeypatch, options):
    monkeypatch.setattr(pipe, "_ensure_swapper", lambda *a: pytest.fail("Invalid options loaded models"))
    face = _face()
    ref = ReferenceSet(face.embedding, [face], [], "A")
    with pytest.raises(ValueError):
        pipe.swap(np.zeros((100, 100, 3), np.uint8), [FaceAssignment(ref)],
                  target_records=[face], face_options=options)


@pytest.mark.parametrize("strength,expected", [(0, 20), (.25, 70), (.5, 120)])
def test_strength_blends_only_face_roi_and_rescores_identity(pipe, monkeypatch, strength, expected):
    face = _face((20, 20, 60, 60))
    ref = ReferenceSet(face.embedding, [face], [], "A")
    cfg = PipelineConfig(quality_mode="manual", codeformer_enabled=False, save_swaps=False)
    frame = np.full((100, 100, 3), 20, np.uint8)
    generated = frame.copy()
    generated[20:60, 20:60] = 220
    ctx = SimpleNamespace(roi=(20, 20, 60, 60), kps=face.face.kps, occlusion=None, eyes=None)
    monkeypatch.setattr(pipe, "_target_context", lambda *a: ctx)
    monkeypatch.setattr(pipe, "_run_swap", lambda *a, **k: generated.copy())
    monkeypatch.setattr(pipe, "_finish", lambda candidate, *a, **k: candidate)
    monkeypatch.setattr(pipe, "_crop_sharpness", lambda *a: 1)
    scores = []

    def similarity(image, *args):
        score = float(image[30, 30, 0]) / 255
        scores.append(score)
        return score

    monkeypatch.setattr(pipe, "_similarity_at", similarity)
    output, report, _ = pipe._swap_face(frame, face, ref, object(), "inswapper_128.onnx",
                                       "inswapper_128.onnx", 1, 0, cfg, strength=strength)
    assert np.all(output[20:60, 20:60] == expected)
    assert np.array_equal(output[:20], frame[:20]) and np.array_equal(output[:, :20], frame[:, :20])
    assert np.all(frame == 20)
    assert len(scores) == 3 and report.similarity == expected / 255
    assert f"strength {strength:.0%}" in report.extras
