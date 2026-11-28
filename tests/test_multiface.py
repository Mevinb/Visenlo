"""Multi-person routing regressions without inference or private photos."""
from types import SimpleNamespace

import numpy as np
import pytest

import visenlo.pipeline as pipeline_module
from visenlo.engine import FaceRecord
from visenlo.pipeline import (FaceAssignment, PipelineConfig, ReferenceSet, VisenloPipeline,
                              source_gender_vote)


def _face(gender, embedding, x=0, size=60):
    vector = None if embedding is None else np.asarray(embedding, np.float32)
    kps = np.array([[x + 2, 2], [x + 8, 2], [x + 5, 5],
                    [x + 3, 8], [x + 7, 8]], np.float32)
    face = SimpleNamespace(kps=kps, embedding=vector, normed_embedding=vector)
    return FaceRecord(face, (x, 0, x + size, size), kps.copy(), vector, .9,
                      quality=.8, gender=gender)


def _reference(label, gender, embedding):
    record = _face(gender, embedding)
    return ReferenceSet(record.embedding, [record], [], label)


@pytest.fixture
def pipe(tmp_path):
    return VisenloPipeline(str(tmp_path / "models"), PipelineConfig(save_swaps=False))


def test_reference_gender_tie_is_unknown():
    assert source_gender_vote([_face(0, [1, 0]), _face(1, [1, 0])]) is None
    assert source_gender_vote([_face(1, [1, 0]), _face(0, [1, 0])]) is None
    assert source_gender_vote([_face(None, [1, 0]), _face(0, [1, 0])]) == 0


@pytest.mark.parametrize("reference_count", [1, 2])
def test_gender_does_not_guess_among_same_gender_people(pipe, reference_count):
    targets = [_face(0, [1, 0, 0]), _face(1, [0, 0, 1], 80), _face(0, [0, 1, 0], 160)]
    assignments = [FaceAssignment(_reference(label, 0, [1, 0, 0]), "gender")
                   for label in ("A", "B")[:reference_count]]
    with pytest.raises(ValueError, match="(?i)ambiguous|multiple|more than one"):
        pipe.resolve_assignments(targets, assignments)


def test_explicit_mapping_reserves_face_before_gender_and_all(pipe):
    first = _face(0, [1, 0, 0])
    male = _face(1, [0, 0, 1], 80)
    second = _face(0, [0, 1, 0], 160)
    assignments = [FaceAssignment(_reference("fallback", 1, [0, 0, 1]), "all"),
                   FaceAssignment(_reference("gender", 0, [1, 0, 0]), "gender"),
                   FaceAssignment(_reference("mapped", 0, [0, 1, 0]), "index", 0)]
    plan = pipe.resolve_assignments([first, male, second], assignments)
    by_label = {reference.label: record for record, reference in plan}
    assert len(plan) == 3
    assert by_label["mapped"] is first
    assert by_label["gender"] is second
    assert by_label["fallback"] is male


def test_anchor_assignment_reserves_face_before_gender(pipe):
    first = _face(0, [1, 0, 0])
    second = _face(0, [0, 1, 0], 80)
    assignments = [FaceAssignment(_reference("gender", 0, [0, 1, 0]), "gender"),
                   FaceAssignment(_reference("anchor", 1, [0, 0, 1]), "similar", anchor=first.embedding)]
    plan = pipe.resolve_assignments([first, second], assignments)
    by_label = {reference.label: record for record, reference in plan}
    assert by_label["anchor"] is first and by_label["gender"] is second


def test_unknown_target_gender_requires_explicit_selection(pipe):
    targets = [_face(0, [1, 0]), _face(None, [0, 1], 80)]
    with pytest.raises(ValueError, match="(?i)unknown|unavailable|ambiguous"):
        pipe.resolve_assignments(targets, [FaceAssignment(_reference("A", 0, [1, 0]), "gender")])


def test_anchor_collision_is_not_redirected_to_second_best_person(pipe):
    first = _face(0, [1, 0])
    second = _face(1, [.6, .8], 80)
    assignments = [FaceAssignment(_reference("mapped", 0, [0, 1]), "index", 0),
                   FaceAssignment(_reference("anchor", 1, [0, 1]), "similar", anchor=first.embedding)]
    with pytest.raises(ValueError, match="(?i)assigned twice|already assigned|conflict"):
        pipe.resolve_assignments([first, second], assignments)


@pytest.mark.parametrize("invalid", [[float("nan"), 1], [0, 0], [1, 0, 0]])
def test_invalid_target_embeddings_do_not_hide_valid_anchor_match(pipe, invalid):
    bad = _face(0, invalid)
    good = _face(1, [1, 0], 80)
    assignment = FaceAssignment(_reference("anchor", 0, [0, 1]), "similar", anchor=good.embedding)
    plan = pipe.resolve_assignments([bad, good], [assignment])
    assert len(plan) == 1 and plan[0][0] is good


def _reference_detector(pipe, monkeypatch, detections):
    monkeypatch.setattr(pipe, "_ensure_analysis", lambda: None)
    monkeypatch.setattr(pipe, "_detect_adaptive", lambda image: detections[int(image[0, 0, 0])])
    monkeypatch.setattr(pipeline_module, "parse_face", lambda image, record, parser: record)
    return [np.full((200, 200, 3), i, np.uint8) for i in range(len(detections))]


def test_reference_identity_follows_person_when_face_order_changes(pipe, monkeypatch):
    a = _face(0, [1, 0])
    b = _face(1, [0, 1], 80)
    moved_b = _face(1, [0, 1])
    moved_a = _face(0, [1, 0], 80)
    images = _reference_detector(pipe, monkeypatch, [[a, b], [moved_b, moved_a]])
    reference = pipe.analyze_references(images, source_index=1, label="B")
    assert len(reference.records) == 2
    assert reference.records[0] is b and reference.records[1] is moved_b
    assert reference.gender == 1
    np.testing.assert_allclose(reference.identity, [0, 1])


def test_reference_single_face_photos_do_not_inherit_seed_group_index(pipe, monkeypatch):
    chosen = _face(1, [0, 1], 80)
    portrait = _face(1, [0, 1])
    images = _reference_detector(pipe, monkeypatch, [[_face(0, [1, 0]), chosen], [portrait]])
    reference = pipe.analyze_references(images, source_index=1)
    assert reference.records[1] is portrait


def test_low_quality_reference_does_not_seed_identity(pipe, monkeypatch):
    unusable = _face(0, [1, 0])
    unusable.quality = .05
    accepted = _face(1, [0, 1])
    images = _reference_detector(pipe, monkeypatch, [[unusable], [accepted]])
    reference = pipe.analyze_references(images)
    assert len(reference.records) == 1 and reference.records[0] is accepted
    np.testing.assert_allclose(reference.identity, [0, 1])


def test_unrelated_reference_is_not_averaged_into_identity(pipe, monkeypatch):
    images = _reference_detector(pipe, monkeypatch,
                                 [[_face(0, [1, 0])], [_face(1, [0, 1])]])
    with pytest.raises((ValueError, RuntimeError), match="(?i)reference|identity|person|match"):
        pipe.analyze_references(images)


def test_ambiguous_reference_group_requires_clear_person(pipe, monkeypatch):
    images = _reference_detector(pipe, monkeypatch,
                                 [[_face(0, [1, 0])],
                                  [_face(0, [1, 0]), _face(0, [1, 0], 80)]])
    with pytest.raises((ValueError, RuntimeError), match="(?i)ambiguous|multiple|more than one"):
        pipe.analyze_references(images)


def test_missing_reference_embedding_is_reported(pipe, monkeypatch):
    images = _reference_detector(pipe, monkeypatch, [[_face(0, [1, 0])], [_face(0, None)]])
    with pytest.raises((ValueError, RuntimeError), match="(?i)reference|embedding|identity|match"):
        pipe.analyze_references(images)


@pytest.mark.parametrize("embedding", [None, [0, 0], [float("nan"), 1]])
def test_invalid_seed_embedding_is_reported(pipe, monkeypatch, embedding):
    images = _reference_detector(pipe, monkeypatch, [[_face(0, embedding)]])
    with pytest.raises((ValueError, RuntimeError), match="(?i)embedding|identity"):
        pipe.analyze_references(images)


def test_adaptive_detection_keeps_large_face_and_recovers_small_people(pipe, monkeypatch):
    large = _face(1, [1, 0, 0], size=200)
    small = _face(0, [0, 1, 0], 250, size=50)
    refined = _face(0, [0, 1, 0], 251, size=50)
    newly_found = _face(1, [0, 0, 1], 330, size=50)
    calls = []

    def detect(image, det_size=None):
        calls.append(det_size)
        return [large, small] if det_size is None else [refined, newly_found]

    monkeypatch.setattr(pipe, "_detect", detect)
    records = pipe._detect_adaptive(np.zeros((400, 400, 3), np.uint8))
    assert len(calls) == 2 and calls[1] > pipe.config.det_size
    assert len(records) == 3
    assert any(record is large for record in records)
    assert any(record is newly_found for record in records)
    assert sum(abs(record.bbox[0] - 250) <= 2 for record in records) == 1
    assert [record.bbox[0] for record in records] == sorted(record.bbox[0] for record in records)


def test_high_resolution_scene_retries_for_completely_missed_group_member(pipe, monkeypatch):
    large = _face(1, [1, 0], size=200)
    missed = _face(0, [0, 1], 300, size=50)
    calls = []

    def detect(image, det_size=None):
        calls.append(det_size)
        return [large] if det_size is None else [large, missed]

    monkeypatch.setattr(pipe, "_detect", detect)
    records = pipe._detect_adaptive(np.zeros((1000, 1000, 3), np.uint8))
    assert len(calls) == 2
    assert len(records) == 2 and records[1] is missed


def test_adaptive_detection_does_not_retry_large_faces(pipe, monkeypatch):
    large = _face(1, [1, 0], size=200)
    calls = []

    def detect(image, det_size=None):
        calls.append(det_size)
        return [large]

    monkeypatch.setattr(pipe, "_detect", detect)
    assert pipe._detect_adaptive(np.zeros((300, 300, 3), np.uint8))[0] is large
    assert calls == [None]
