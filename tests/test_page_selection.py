"""Page selections stay explicit, independent, and bound to scanned pixels."""
from types import SimpleNamespace

import numpy as np
import pytest

from visenlo.page_selection import (
    KEEP_COLOR, SLOT_COLORS, PageSelection, assign_faces, assignment_rows,
    clear_assignments, click_face, face_at, face_thumbnails, image_fingerprint,
    make_page_selection, preview_dimensions, preview_scale, render_page,
    selection_summary,
)


@pytest.fixture
def image():
    return np.full((200, 1000, 3), (8, 16, 32), np.uint8)


def _record(box):
    return SimpleNamespace(bbox=box)


def _page(image, count=20, path="page.png"):
    return make_page_selection(path, image, [_record((i * 45 + 5, 30, i * 45 + 40, 80)) for i in range(count)])


def test_many_faces_can_share_a_person_without_an_eight_face_limit(image):
    page = _page(image)
    chosen = assign_faces(page, [0, 8, 19], "Person A", {"strength": .8})
    assert chosen.assignments == {0: "A", 8: "A", 19: "A"}
    assert chosen.face_options[19] == {"strength": .8}
    assert page.assignments == {} and page.face_options == {}
    assert len(assignment_rows(chosen)) == 20
    assert assignment_rows(chosen)[19] == [19, "Person A"]
    assert "3 of 20" in selection_summary(chosen) and "Person A: 3" in selection_summary(chosen)


def test_click_assigns_reassigns_and_toggles_only_the_clicked_face(image):
    original = _page(image)
    a, index = click_face(original, 10, 40, "A", {"mouth_mode": "keep_target_mouth"})
    assert index == 0 and a.assignments == {0: "A"}
    b, index = click_face(a, 10, 40, "B", {"eye_mode": "keep_target_eyes"})
    assert b.assignments == {0: "B"} and b.face_options[0] == {"eye_mode": "keep_target_eyes"}
    kept, index = click_face(b, 10, 40, "B")
    assert index == 0 and kept.assignments == {} and kept.face_options == {}
    assert a.assignments == {0: "A"} and original.assignments == {}


def test_keep_and_clear_remove_face_options_too(image):
    page = assign_faces(_page(image), [0, 1], "A", {"strength": .5})
    kept, _ = click_face(page, 10, 40, "Keep")
    assert kept.assignments == {1: "A"} and kept.face_options == {1: {"strength": .5}}
    cleared = clear_assignments(page)
    assert cleared.assignments == {} and cleared.face_options == {}
    assert page.assignments == {0: "A", 1: "A"}


def test_options_never_alias_another_face_input_or_earlier_state(image):
    options = {"strength": .4}
    page = assign_faces(_page(image), [0, 1], "A", options)
    options["strength"] = 1
    assert page.face_options[0]["strength"] == .4
    updated = assign_faces(page, [2], "B", {"strength": .8})
    updated.face_options[0]["strength"] = .1
    assert updated.face_options[1]["strength"] == .4
    assert page.face_options[0]["strength"] == .4


def test_pages_have_independent_assignment_state(image):
    first = assign_faces(_page(image, path="one.png"), [4], "C")
    second = _page(image, path="two.png")
    assert first.assignments == {4: "C"} and second.assignments == {}
    assert not any(isinstance(value, np.ndarray) for value in vars(first).values())
    assert not hasattr(first, "image")


def test_hit_test_uses_smallest_containing_face_and_exact_hits_before_tolerance(image):
    nested = make_page_selection("page.png", image, [_record((0, 0, 100, 100)), _record((20, 20, 40, 40))])
    assert face_at(nested, 30, 30) == 1
    adjacent = make_page_selection("page.png", image, [_record((0, 0, 50, 50)), _record((52, 0, 60, 50))])
    assert face_at(adjacent, 49, 25) == 0
    assert face_at(adjacent, 61, 25) == 1


@pytest.mark.parametrize("point", [(300, 150), (-1, 40), (1000, 40), (float("nan"), 40), (10, float("inf"))])
def test_empty_or_invalid_click_never_selects_a_neighbor(image, point):
    page = _page(image)
    updated, index = click_face(page, *point, "A")
    assert updated is page and index is None and updated.assignments == {}


@pytest.mark.parametrize("bad_index", [-1, 20, 1.5, True, None, "no-face"])
def test_invalid_bulk_face_indices_fail_without_partial_assignment(image, bad_index):
    page = _page(image)
    with pytest.raises(ValueError):
        assign_faces(page, [0, bad_index], "A")
    assert page.assignments == {} and page.face_options == {}


@pytest.mark.parametrize("options", [{"strength": -1}, {"strength": 1.1}, {"strength": float("nan")},
                                    {"mouth_mode": "invented"}, {"eye_mode": "invented"}, {"unknown": 1}])
def test_invalid_face_controls_are_rejected(image, options):
    with pytest.raises(ValueError):
        assign_faces(_page(image), [0], "A", options)


def test_changed_page_pixels_or_shape_cannot_reuse_face_selections(image):
    page = _page(image)
    page.validate_image(image.copy())
    changed = image.copy()
    changed[0, 0, 0] += 1
    with pytest.raises(ValueError, match="changed.*Scan"):
        page.validate_image(changed)
    reshaped = image.reshape((400, 500, 3))
    assert image_fingerprint(reshaped) != image_fingerprint(image)
    with pytest.raises(ValueError, match="changed.*Scan"):
        page.validate_image(reshaped)


def test_preview_is_bounded_rgb_and_preserves_click_coordinates(image):
    page = assign_faces(_page(image), [0], "A")
    before = image.copy()
    preview = render_page(image, page, max_side=500)
    assert preview.mode == "RGB" and preview.size == (500, 100)
    assert preview_dimensions(page, 500) == (500, 100)
    assert preview_scale(page, 500) == (.5, .5)
    assert preview_dimensions(page, None) == (1000, 200)
    assert preview.getpixel((490, 90)) == (32, 16, 8)
    assert preview.getpixel((3, 20)) == SLOT_COLORS["A"]
    assert preview.getpixel((25, 20)) == KEEP_COLOR
    assert np.array_equal(image, before)
    sx, sy = preview_scale(page, 500)
    assert face_at(page, 5 / sx, 20 / sy) == 0


def test_thumbnails_preserve_face_indices_and_assignments(image):
    page = assign_faces(_page(image), [19], "D")
    thumbnails = face_thumbnails(image, page, size=24)
    assert len(thumbnails) == 20
    assert thumbnails[19][1] == "Face 19 · Person D"
    assert thumbnails[0][1] == "Face 0 · Keep"
    assert all(max(thumbnail.size) <= 24 for thumbnail, _ in thumbnails)


def test_empty_page_can_render_and_stays_unselected(image):
    page = make_page_selection("empty.png", image, [])
    assert face_at(page, 10, 10) is None and assignment_rows(page) == []
    assert selection_summary(page) == "0 of 0 faces selected · 0 kept"
    assert render_page(image, page).size == (1000, 200)
