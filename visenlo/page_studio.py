"""Model-light controller for selecting repeated character faces across pages.

Only detections and assignments live in session state. Pages are loaded one at
a time, and cached selections are bound to the exact decoded image pixels.
"""
from __future__ import annotations

from pathlib import Path

from .page_selection import (assign_faces, clear_assignments, click_face,
                             face_thumbnails, make_page_selection, preview_scale,
                             render_page, selection_summary)
from .pipeline import FaceAssignment, SwapCancelled


def empty_state(min_face_size=48):
    return {"min_face_size": int(min_face_size), "pages": {}, "errors": {}}


def sync_pages(paths, state, min_face_size):
    """Drop removed pages; detector-setting changes require a fresh scan."""
    if not state or state.get("min_face_size") != int(min_face_size):
        return empty_state(min_face_size)
    return {"min_face_size": int(min_face_size),
            "pages": {p: page for p, page in state.get("pages", {}).items() if p in paths},
            "errors": {p: error for p, error in state.get("errors", {}).items() if p in paths}}


def page_choices(state):
    return [(f"{i + 1}. {Path(path).name} · {len(page.records)} faces · {len(page.assignments)} selected", path)
            for i, (path, page) in enumerate(state.get("pages", {}).items())]


def scan_pages(paths, pipeline, load_image, state=None, min_face_size=48):
    """Yield progress per page; reuse unchanged scans without losing choices."""
    state = sync_pages(paths, state, min_face_size)
    pages, errors = dict(state["pages"]), dict(state["errors"])
    for completed, path in enumerate(paths, 1):
        if pipeline.cancel_event.is_set():
            raise SwapCancelled("Page scan cancelled")
        try:
            image = load_image(path)
            page = pages.get(path)
            if page is not None:
                try:
                    page.validate_image(image)
                except ValueError:
                    page = None
            if page is None:
                page = make_page_selection(path, image, pipeline.detect_page_faces(image))
            pages[path] = page
            errors.pop(path, None)
        except SwapCancelled:
            raise
        except Exception as exc:
            pages.pop(path, None)
            errors[path] = str(exc).replace(path, Path(path).name)
        state = {"min_face_size": int(min_face_size), "pages": dict(pages), "errors": dict(errors)}
        yield state, completed, len(paths)


def page_view(state, path, load_image):
    page = state.get("pages", {}).get(path) if state else None
    if page is None:
        return {"image": None, "thumbnails": [], "choices": [],
                "summary": "Find faces on your pages, choose a reference person, then click the faces to replace."}
    image = load_image(path)
    page.validate_image(image)
    return {"image": render_page(image, page), "thumbnails": face_thumbnails(image, page),
            "choices": [(f"Face {i} · Person {page.assignments[i]}" if i in page.assignments else f"Face {i} · Keep", str(i))
                        for i in range(len(page.records))], "summary": selection_summary(page)}


def _replace_page(state, path, page):
    return {**state, "pages": {**state["pages"], path: page}}


def _page_for_edit(state, path, load_image):
    if not state or path not in state.get("pages", {}):
        raise ValueError("Find faces on this page before making a selection.")
    page = state["pages"][path]
    page.validate_image(load_image(path))
    return page


def paint_click(state, path, x, y, slot, load_image, options=None):
    page = _page_for_edit(state, path, load_image)
    sx, sy = preview_scale(page)
    updated, index = click_face(page, float(x) / sx, float(y) / sy, slot, options)
    return _replace_page(state, path, updated), index


def paint_thumbnail(state, path, index, slot, load_image, options=None):
    page = _page_for_edit(state, path, load_image)
    try:
        index = int(index)
    except (TypeError, ValueError) as exc:
        raise ValueError("Choose a face thumbnail.") from exc
    if not 0 <= index < len(page.records):
        raise ValueError("This face no longer belongs to the selected page. Find faces again.")
    # Thumbnail clicks toggle the selected person's assignment just like canvas clicks.
    person = str(slot).removeprefix("Person ")
    value = "Keep" if page.assignments.get(index) == person else slot
    return _replace_page(state, path, assign_faces(page, [index], value, options))


def paint_checked(state, path, indices, slot, load_image, options=None):
    page = _page_for_edit(state, path, load_image)
    if not indices:
        raise ValueError("Check one or more faces first, or click a face directly on the page.")
    return _replace_page(state, path, assign_faces(page, indices, slot, options))


def keep_page(state, path, load_image):
    page = _page_for_edit(state, path, load_image)
    return _replace_page(state, path, clear_assignments(page))


def assignments_for_page(state, path, image, reference_sets, min_face_size):
    """Resolve only reviewed choices, preserving their cached detection indices."""
    if not state or state.get("min_face_size") != int(min_face_size):
        raise ValueError("Face detection settings changed. Find faces again before swapping selected pages.")
    page = state.get("pages", {}).get(path)
    if page is None:
        raise ValueError("This page has not been scanned. Find faces before selecting faces on it.")
    page.validate_image(image)
    assignments = []
    for index, slot in sorted(page.assignments.items()):
        if not isinstance(index, int) or not 0 <= index < len(page.records):
            raise ValueError("A selected face is stale. Find faces again before swapping this page.")
        if slot not in reference_sets:
            raise ValueError(f"Face {index} is assigned to Person {slot}, which needs reference photos or a saved identity.")
        assignments.append(FaceAssignment(reference_sets[slot], "index", index))
    return assignments, page.records, {i: dict(page.face_options.get(i, {})) for i in page.assignments}
