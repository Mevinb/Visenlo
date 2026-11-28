"""Group-video assignments keep each identity on a distinct detected face."""
from types import SimpleNamespace

import numpy as np

from visenlo.engine import FaceRecord
from visenlo.pipeline import FaceAssignment, PipelineConfig, ReferenceSet
from visenlo.video import _Track, _swap_frame


def _face(x, embedding, gender=0):
    embedding = None if embedding is None else np.asarray(embedding, np.float32)
    return FaceRecord(SimpleNamespace(kps=np.array([[x, 10], [x + 20, 10], [x + 10, 20],
                                                    [x + 4, 30], [x + 16, 30]], np.float32)),
                      (x, 0, x + 40, 40), np.empty((0, 2), np.float32),
                      embedding, .99, gender=gender)


def _reference(label, gender=0):
    source = _face(0, [1, 0], gender)
    return ReferenceSet(source.embedding, [source], [], label)


class _Pipeline:
    def __init__(self, targets):
        self.targets = targets
        self.swapped = []

    def _detect_adaptive(self, frame):
        return self.targets

    def _swap_face(self, frame, target, reference, *args):
        self.swapped.append((reference.label, target.bbox[0]))
        return frame.copy(), None, {}


def _run(pipeline, tracks, max_missed=10):
    return _swap_frame(pipeline, np.zeros((80, 240, 3), np.uint8), tracks,
                       None, "stub", "stub", 1, PipelineConfig(), .5, max_missed)


def test_initial_same_gender_people_are_ambiguous_even_with_one_target():
    pipe = _Pipeline([_face(0, [1, 0])])
    tracks = [_Track(FaceAssignment(_reference(label), "gender"), None) for label in ("A", "B")]
    _, count = _run(pipe, tracks)
    assert count == 0 and pipe.swapped == []
    assert all(track.anchor is None and track.missed == 1 for track in tracks)


def test_gender_hint_skips_a_frame_with_multiple_matching_people():
    pipe = _Pipeline([_face(0, [1, 0]), _face(100, [0, 1])])
    track = _Track(FaceAssignment(_reference("A"), "gender"), None)
    _, count = _run(pipe, [track])
    assert count == 0 and pipe.swapped == [] and track.anchor is None


def test_initial_explicit_index_reserves_face_before_gender_hint():
    pipe = _Pipeline([_face(0, [1, 0], 0), _face(100, [0, 1], 1)])
    gender = _Track(FaceAssignment(_reference("A", 0), "gender"), None)
    explicit = _Track(FaceAssignment(_reference("B", 1), "index", 0), None)
    _, count = _run(pipe, [gender, explicit])
    assert count == 1 and pipe.swapped == [("B", 0)]
    assert gender.anchor is None and gender.missed == 1


def test_duplicate_initial_explicit_indices_do_not_swap_one_face_twice():
    pipe = _Pipeline([_face(0, [1, 0]), _face(100, [0, 1])])
    tracks = [_Track(FaceAssignment(_reference(label), "index", 0), None) for label in ("A", "B")]
    _, count = _run(pipe, tracks)
    assert count == 1 and pipe.swapped == [("A", 0)]
    assert tracks[1].anchor is None and tracks[1].missed == 1


def test_all_faces_is_fallback_after_explicit_assignment():
    pipe = _Pipeline([_face(0, [1, 0]), _face(100, [0, 1])])
    all_faces = _Track(FaceAssignment(_reference("A"), "all"), None)
    explicit = _Track(FaceAssignment(_reference("B"), "index", 1), None)
    _, count = _run(pipe, [all_faces, explicit])
    assert count == 2 and pipe.swapped == [("B", 100), ("A", 0)]
    assert (all_faces.swaps, explicit.swaps) == (1, 1)


def test_tracking_follows_identity_when_people_cross():
    pipe = _Pipeline([_face(0, [1, 0]), _face(100, [0, 1])])
    tracks = [_Track(FaceAssignment(_reference(label), "index", index), None)
              for index, label in enumerate(("A", "B"))]
    _run(pipe, tracks)
    pipe.targets = [_face(0, [0, 1]), _face(100, [1, 0])]
    pipe.swapped.clear()
    _, count = _run(pipe, tracks)
    assert count == 2 and pipe.swapped == [("A", 100), ("B", 0)]
    assert all(track.swaps == 2 and track.missed == 0 for track in tracks)


def test_new_index_assignment_reserves_face_before_existing_track():
    # The weaker second face clears the absolute similarity threshold, but
    # remains the wrong person when the anchor's best face is reserved.
    pipe = _Pipeline([_face(0, [1, 0]), _face(100, [.4, .9165])])
    tracked = _Track(FaceAssignment(_reference("A"), "index", 0), np.array([1, 0], np.float32))
    newcomer = _Track(FaceAssignment(_reference("B"), "index", 0), None)
    _, count = _run(pipe, [tracked, newcomer])
    assert count == 1 and pipe.swapped == [("B", 0)]
    assert tracked.missed == 1 and np.array_equal(tracked.anchor, [1, 0])


def test_competing_tracks_do_not_fall_back_to_a_different_person():
    pipe = _Pipeline([_face(0, [1, 0]), _face(100, [.4, .9165])])
    tracks = [_Track(FaceAssignment(_reference(label), "index", index), np.array([1, 0], np.float32))
              for index, label in enumerate(("A", "B"))]
    _, count = _run(pipe, tracks)
    assert count == 1 and pipe.swapped == [("A", 0)]
    assert tracks[1].missed == 1 and np.array_equal(tracks[1].anchor, [1, 0])


def test_multiple_all_assignments_are_ambiguous():
    pipe = _Pipeline([_face(0, [1, 0]), _face(100, [0, 1])])
    tracks = [_Track(FaceAssignment(_reference(label), "all"), None) for label in ("A", "B")]
    _, count = _run(pipe, tracks)
    assert count == 0 and pipe.swapped == []
    assert all(track.missed == 1 for track in tracks)


def test_missing_embedding_does_not_create_invalid_anchor():
    pipe = _Pipeline([_face(0, None)])
    track = _Track(FaceAssignment(_reference("A"), "index", 0), None)
    _, count = _run(pipe, [track])
    assert count == 0 and pipe.swapped == [] and track.anchor is None


def test_ambiguous_tracking_does_not_drift_anchor():
    pipe = _Pipeline([_face(0, [1, 0]), _face(100, [1, .01])])
    track = _Track(FaceAssignment(_reference("A"), "index", 0), np.array([1, 0], np.float32))
    _, count = _run(pipe, [track])
    assert count == 0 and pipe.swapped == []
    assert track.missed == 1 and np.array_equal(track.anchor, [1, 0])


def test_missing_faces_clear_smoothing_after_track_timeout():
    pipe = _Pipeline([])
    track = _Track(FaceAssignment(_reference("A"), "index", 0), np.array([1, 0], np.float32),
                   kps=np.zeros((5, 2), np.float32), missed=2)
    _, count = _run(pipe, [track], max_missed=2)
    assert count == 0 and track.missed == 3 and track.kps is None
