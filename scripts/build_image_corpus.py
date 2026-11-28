#!/usr/bin/env python3
"""Rebuild controlled face-swap cases from the downloaded public photographs.

Original files are never changed. Every transformed case records its source
IDs, parameters, checksum, and purpose; the local browser uses small thumbnails.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import io
import json
from pathlib import Path
import sys

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TAGS = (
    "frontal", "profile", "group", "mixed_group", "same_presentation_group",
    "small_faces", "more_than_eight", "occlusion", "eyewear", "head_roll",
    "low_light", "low_resolution", "blur", "exif_orientation", "reordered_references",
    "unrelated_references", "repeated_panels", "boundary_faces", "no_face",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _safe(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe fixture path: {relative}")
    return path


def build(root):
    root = Path(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = {source["id"]: source for source in manifest["sources"]}
    bases = manifest["fixture_bases"]
    a_id, b_id = bases["reference_a"], bases["reference_b"]
    for source in sources.values():
        path = _safe(root, source["relative_path"])
        if not path.is_file() or digest(path) != source["sha256"]:
            raise ValueError(f"Missing or changed original {source['id']}; run scripts/fetch_test_images.py")
    a_photo = load_rgb(_safe(root, sources[a_id]["relative_path"]))
    b_photo = load_rgb(_safe(root, sources[b_id]["relative_path"]))

    def portrait(photo, source_id):
        box = bases.get("portrait_crops", {}).get(source_id)
        if box:
            w, h = photo.size
            photo = photo.crop(tuple(round(v * (w if i % 2 == 0 else h)) for i, v in enumerate(box)))
        return ImageOps.pad(photo, (320, 400), color=(224, 224, 220), method=Image.Resampling.LANCZOS)

    a, b = portrait(a_photo, a_id), portrait(b_photo, b_id)
    cases = []

    def add(identifier, image, category, tags, source_ids, description, expected=None,
            references=None, operation=None, parameters=None, extension="png", exif=None):
        path = root / "cases" / category / f"{identifier}.{extension}"
        path.parent.mkdir(parents=True, exist_ok=True)
        save = {"quality": 94} if extension == "jpg" else {"compress_level": 6}
        if exif is not None:
            save["exif"] = exif
        image.save(path, **save)
        case = {"id": identifier, "kind": "derived", "target": str(path.relative_to(root)),
                "references": references or [sources[a_id]["relative_path"]], "source_ids": source_ids,
                "description": description, "tags": tags, "expected": expected or {},
                "sha256": digest(path), "width": image.width, "height": image.height,
                "derivation": {"operation": operation or identifier, "parameters": parameters or {}}}
        cases.append(case)
        return case["target"]

    for source in sources.values():
        expected = {}
        if "portrait" in source.get("tags", []):
            expected["face_count"] = 1
        if "no_face" in source.get("tags", []):
            expected["face_count"] = 0
        cases.append({"id": "original_" + source["id"], "kind": "original", "target": source["relative_path"],
                      "references": [sources[b_id if source["id"] == a_id else a_id]["relative_path"]],
                      "source_ids": [source["id"]], "description": source["description"],
                      "tags": source.get("tags", []), "expected": expected,
                      "sha256": source["sha256"], "width": source["width"], "height": source["height"]})

    ref_a = add("reference_a_crop", a, "references", ["frontal", "reference", "single_face"], [a_id],
                "Reference A: a documented crop and resize of the first original portrait.", {"face_count": 1},
                operation="portrait_crop_pad", parameters={"size": [320, 400], "crop": bases.get("portrait_crops", {}).get(a_id)})
    ref_b = add("reference_b_crop", b, "references", ["frontal", "reference", "single_face"], [b_id],
                "Reference B: a documented crop and resize of the second original portrait.", {"face_count": 1},
                operation="portrait_crop_pad", parameters={"size": [320, 400], "crop": bases.get("portrait_crops", {}).get(b_id)})

    def row(tiles, gap=40):
        image = Image.new("RGB", (sum(tile.width for tile in tiles) + gap * (len(tiles) - 1), max(tile.height for tile in tiles)), (232, 232, 228))
        x = 0
        for tile in tiles:
            image.paste(tile, (x, (image.height - tile.height) // 2))
            x += tile.width + gap
        return image

    pair = row([a, b])
    paired = add("mixed_pair_a_b", pair, "selection", ["group", "mixed_group", "two_faces", "gender_matching", "explicit_selection"],
                 [a_id, b_id], "Two different real portraits. Select either face explicitly; leave the other unchanged.",
                 {"face_count": 2, "manual_target_index": 1}, [ref_a, ref_b], "side_by_side", {"order": [a_id, b_id], "gap": 40})
    reversed_pair = add("reordered_pair_b_a", row([b, a]), "selection", ["group", "reordered_references", "two_faces"],
                       [a_id, b_id], "The same portraits in reversed positions; identity must follow the person rather than index.",
                       {"face_count": 2, "reference_identity_source": a_id}, [paired, ref_a], "side_by_side", {"order": [b_id, a_id], "gap": 40})
    add("reference_identity_reordered", pair, "identity", ["reordered_references", "identity_consistency"], [a_id, b_id],
        "Reference group A/B then B/A, seed face0: aggregate A only, never A plus B.",
        {"face_count": 2, "reference_source_index": 0, "reference_identity_source": a_id}, [paired, reversed_pair], "identity_reference_fixture")
    add("reference_identity_unrelated", b, "identity", ["unrelated_references", "identity_consistency"], [a_id, b_id],
        "References intentionally belong to different documented people. Reject their aggregation.",
        {"face_count": 1, "reference_set_should_fail": True}, [ref_a, ref_b], "unrelated_reference_fixture")
    for source_id in (bases.get("reference_a_alternate"), bases.get("reference_b_alternate")):
        if not source_id:
            continue
        primary = a_id if sources[source_id].get("subject_id") == sources[a_id].get("subject_id") else b_id
        add("same_identity_" + source_id, a if primary == a_id else b, "identity", ["same_identity_pair", "identity_consistency"],
            [primary, source_id], "Two original photographs of the same source-documented person form a reference set.",
            {"face_count": 1, "same_subject_id": sources[source_id].get("subject_id")},
            [sources[primary]["relative_path"], sources[source_id]["relative_path"]], "same_person_reference_fixture")
    add("ambiguous_same_person_twice", row([a, a]), "selection", ["group", "same_presentation_group", "gender_ambiguity", "duplicate_identity"],
        [a_id], "The same real person appears twice. Gender or anchor matching must not silently choose a target.",
        {"face_count": 2, "automatic_match_should_fail": True}, [ref_a], "duplicate_portrait", {"count": 2})
    add("ambiguous_three_faces", row([b, a, b]), "selection", ["group", "mixed_group", "gender_ambiguity"], [a_id, b_id],
        "Two appearances of reference B surround A; explicit assignment is required for B.",
        {"face_count": 3, "automatic_reference_b_should_fail": True}, [ref_b], "duplicate_portrait", {"order": [b_id, a_id, b_id]})

    def panels(columns, rows, identifier):
        gutter = 24
        page = Image.new("RGB", (columns * pair.width + (columns + 1) * gutter,
                                 rows * pair.height + (rows + 1) * gutter), "white")
        boxes = []
        for y in range(rows):
            for x in range(columns):
                left, top = gutter + x * (pair.width + gutter), gutter + y * (pair.height + gutter)
                page.paste(pair, (left, top))
                boxes.append([left, top, left + pair.width, top + pair.height])
        return add(identifier, page, "pages", ["repeated_panels", "group", "mixed_group", "more_than_eight", "page_selection"],
                   [a_id, b_id], "A page assembled from real portrait photos; this is a controlled panel layout, not an original comic photograph.",
                   {"face_count": columns * rows * 2, "panel_regions": boxes, "preserve_original_dimensions": True},
                   [ref_a, ref_b], "panel_grid", {"columns": columns, "rows": rows, "gutter": gutter})

    panels(2, 3, "six_panels_twelve_faces")
    panels(3, 4, "twelve_panels_twentyfour_faces")
    panels(1, 6, "tall_page_twelve_faces")
    for size in (96, 48):
        image = a.resize((size, round(a.height * size / a.width)), Image.Resampling.LANCZOS)
        add(f"reference_width_{size}", image, "quality", ["low_resolution", "small_faces", "reference_quality"], [a_id],
            f"Real reference portrait downsampled to {size}px wide; low-quality references should be reported clearly.",
            references=[ref_b], operation="resize", parameters={"width": size})
    for radius in (2, 6):
        add(f"blur_radius_{radius}", a.filter(ImageFilter.GaussianBlur(radius)), "quality", ["blur", "reference_quality"], [a_id],
            "Controlled Gaussian blur of the real reference portrait.", references=[ref_b], operation="gaussian_blur", parameters={"radius": radius})
    for factor in (.25, .5, 1.8):
        add(f"brightness_{str(factor).replace('.', '_')}", ImageEnhance.Brightness(a).enhance(factor), "lighting",
            ["low_light" if factor < 1 else "overexposure", "lighting"], [a_id],
            "Controlled brightness change of the same photographed face.", references=[ref_b], operation="brightness", parameters={"factor": factor})
    add("grayscale_photo", ImageOps.grayscale(pair).convert("RGB"), "lighting", ["grayscale", "two_faces", "group"], [a_id, b_id],
        "Real photographed faces converted to grayscale for monochrome page tests.", {"face_count": 2}, [ref_a, ref_b], "grayscale")
    add("head_roll_20_degrees", a.rotate(20, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(232, 232, 228)),
        "pose", ["head_roll", "rotation"], [a_id], "Whole-photo rotation tests alignment without synthesizing a new pose.",
        references=[ref_b], operation="rotate", parameters={"degrees": 20})
    add("portrait_sideways_90", a.rotate(90, expand=True), "orientation", ["rotation", "sideways", "orientation"], [a_id],
        "Pixels are actually sideways, without an EXIF correction. Detection may require manual orientation correction.",
        references=[ref_b], operation="rotate", parameters={"degrees": 90})
    exif = Image.Exif()
    exif[274] = 6
    add("exif_orientation_6", a.rotate(90, expand=True), "orientation", ["exif_orientation", "orientation"], [a_id],
        "JPEG pixels rotated left with EXIF orientation6; the app should display and process the upright portrait.",
        {"face_count": 1, "exif_orientation": 6, "oriented_size": list(a.size)}, [ref_b], "jpeg_exif_orientation",
        {"orientation": 6}, "jpg", exif)
    buffer = io.BytesIO()
    a.save(buffer, format="JPEG", quality=7)
    with Image.open(io.BytesIO(buffer.getvalue())) as compressed:
        add("heavy_jpeg_compression", compressed.convert("RGB"), "quality", ["jpeg_artifacts", "reference_quality"], [a_id],
            "A real portrait encoded at JPEG quality7 and decoded again; artifacts are intentional.", references=[ref_b],
            operation="jpeg_roundtrip", parameters={"quality": 7})
    for label, rectangle in (("upper", (0, 0, 320, 150)), ("lower", (0, 230, 320, 400)), ("vertical", (135, 0, 185, 400))):
        image = a.copy()
        ImageDraw.Draw(image).rectangle(rectangle, fill=(42, 46, 52))
        add("simulated_occlusion_" + label, image, "occlusion", ["occlusion", "simulated_occlusion"], [a_id],
            "A flat obstruction is deliberately overlaid on a real photo; it is not a natural hand/glasses example.",
            references=[ref_b], operation="rectangle_occlusion", parameters={"box": rectangle})
    scene = Image.new("RGB", (1600, 1000), (226, 226, 221))
    scene.paste(b.resize((480, 600)), (1020, 140))
    scene.paste(a.resize((64, 80)), (180, 700))
    add("large_face_and_tiny_face", scene, "scale", ["small_faces", "different_scales", "group", "mixed_group"], [a_id, b_id],
        "A 64px-wide photo beside a 480px-wide photo exercises recovery of small faces when a large face is present.",
        {"face_count": 2}, [ref_a, ref_b], "different_scales", {"portrait_widths": [64, 480]})
    add("partial_face_left_edge", a.crop((a.width // 2, 0, a.width, a.height)), "pose", ["boundary_faces", "partial_face"], [a_id],
        "Half the portrait is outside the image; any surviving detection must remain in bounds.", references=[ref_b],
        operation="crop", parameters={"box": [a.width // 2, 0, a.width, a.height]})
    add("blank_no_face_control", Image.new("RGB", (640, 480), (128, 128, 128)), "negative", ["no_face", "negative_control"], [],
        "A deliberately blank generated control. It is not represented as a downloaded photograph.", {"face_count": 0},
        references=[ref_a], operation="solid_control", parameters={"rgb": [128, 128, 128]})
    cases[-1]["kind"] = "control"
    manifest["cases"] = cases
    manifest["generator_versions"] = {"Pillow": PIL.__version__, "numpy": np.__version__}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    write_browser(root, manifest)
    write_coverage(root, manifest)
    return manifest


def write_browser(root, manifest):
    thumbs = root / "thumbnails"
    thumbs.mkdir(exist_ok=True)
    cards = []
    for case in manifest["cases"]:
        image = load_rgb(_safe(root, case["target"]))
        image.thumbnail((360, 240), Image.Resampling.LANCZOS)
        preview = thumbs / f"{case['id']}.jpg"
        image.save(preview, quality=82)
        tags = ", ".join(case["tags"])
        refs = " · ".join(f'<a href="{html.escape(path, quote=True)}">Reference {i + 1}</a>' for i, path in enumerate(case["references"]))
        cards.append(f'<article><a href="{html.escape(case["target"], quote=True)}"><img loading="lazy" src="thumbnails/{preview.name}" alt="{html.escape(case["id"], quote=True)}"></a>'
                     f'<h2>{html.escape(case["id"])}</h2><b>{case["kind"]}</b><p>{html.escape(case["description"])}</p><small>{html.escape(tags)}</small><p>{refs}</p></article>')
    source_rows = "".join(f'<tr><td>{html.escape(s["id"])}</td><td><a href="{html.escape(s["source_page"], quote=True)}">Original source</a></td>'
                          f'<td>{html.escape(str(s["creator"]))}</td><td><a href="{html.escape(s["license_url"], quote=True)}">{html.escape(s["license"])}</a></td></tr>' for s in manifest["sources"])
    (root / "index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Visenlo real-photo test corpus</title><style>body{font:15px/1.5 system-ui;margin:32px;background:#f5f5f1;color:#172016}h1{font-size:32px}input{padding:14px;width:min(600px,90%);margin:12px 0 24px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:20px}article{padding:16px;background:white;border:1px solid #d7ddce}img{width:100%;height:230px;object-fit:contain;background:#e7e9e3}h2{font:600 14px system-ui;overflow-wrap:anywhere}small{color:#4f5d46}table{border-collapse:collapse}td{border:1px solid #ccd4c4;padding:8px}a{color:#285e37}[hidden]{display:none!important}</style>'
        f'<h1>Visenlo real-photo test corpus</h1><p>{len(manifest["sources"])} downloaded photographs · {len(manifest["cases"])} test cases. Original photos and controlled variants are labeled separately. Click any image for its full file.</p>'
        '<input aria-label="Filter cases" placeholder="Filter by problem, e.g. profile, blur, panels, small_faces" oninput="for(const card of document.querySelectorAll(\'article\'))card.hidden=!card.textContent.toLowerCase().includes(this.value.toLowerCase())">'
        '<main>' + "".join(cards) + '</main><h1>Sources and attribution</h1><table><tr><th>ID</th><th>Source</th><th>Creator</th><th>Rights</th></tr>'
        + source_rows + '</table></html>')


def write_coverage(root, manifest):
    original = Counter(tag for case in manifest["cases"] if case["kind"] == "original" for tag in case["tags"])
    derived = Counter(tag for case in manifest["cases"] if case["kind"] in ("derived", "control") for tag in case["tags"])
    lines = ["# Coverage of known face-swap failure modes", "",
             "Original means a downloaded real photograph. Derived means a documented deterministic transform or layout; generated controls are explicitly labeled.", "",
             "| Problem tag | Original-photo cases | Controlled cases |", "| --- | ---: | ---: |"]
    for tag in REQUIRED_TAGS:
        lines.append(f"| {tag} | {original[tag]} | {derived[tag]} |")
    gaps = [tag for tag in REQUIRED_TAGS if not original[tag] and not derived[tag]]
    lines += ["", "Known gaps: " + (", ".join(gaps) if gaps else "all listed categories have at least one fixture."), "",
              "Coverage of a category is not a claim that every pose or image distribution is covered, or that a model passes the cases. Detection observations belong in reports/detection.json and are separate from curated expectations.", "",
              "Not represented as solved: heavily stylized drawn faces, every demographic/lighting combination, twins, and complete comic-art identity quality. Photo-based panel fixtures exercise layout and selection, not a claim of manga-art realism."]
    report_path = root / "reports/detection.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        summary = report.get("summary", {})
        lines += ["", "## Recorded local detector check", "",
                  f"Runtime: {report.get('runtime', 'unspecified')}; minimum face size: {report.get('min_face_size', 'unspecified')}px.", "",
                  f"{summary.get('cases', 0)} cases recorded: {summary.get('pass', 0)} matched their curated count, "
                  f"{summary.get('fail', 0)} count mismatches, {summary.get('observed', 0)} observation-only cases, "
                  f"{summary.get('error', 0)} processing errors.", "",
                  "This checks detection counts, not finished swap quality or all identity/selection behavior. Full observations and box previews are in [the local report](reports/detection.json)."]
        for case in report.get("cases", []):
            if case.get("status") in ("fail", "error"):
                detail = "; ".join(case.get("expectation_failures", [])) or case.get("error", "review required")
                lines.append(f"- `{case['id']}`: {detail}.")
        if any(case.get("id") == "original_michelle_obama_2009" and case.get("status") == "fail" for case in report.get("cases", [])):
            lines += ["", "The Michelle2009 scene includes a framed painted face behind the photographed person. Keep that extra detection as an explicit-selection regression case; the count mismatch has not been hidden or changed to force a pass."]
    (root / "COVERAGE.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "testdata/public")
    args = parser.parse_args()
    try:
        manifest = build(args.root)
    except (OSError, ValueError, KeyError) as exc:
        print(f"[fail] {exc}", file=sys.stderr)
        return 1
    print(f"Built {len(manifest['cases'])} cases from {len(manifest['sources'])} real original photos.")
    print(f"Browse {args.root / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
