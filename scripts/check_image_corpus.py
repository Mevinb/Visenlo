#!/usr/bin/env python3
"""Validate the public photo corpus, with opt-in local CPU face detection.

Integrity checks do not initialize models, download files, or modify images.
``--detect`` records model observations separately from curated expectations;
it never turns a detector's answer into ground truth in the manifest.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import time
from urllib.parse import urlsplit

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "testdata" / "public"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "TIFF", "BMP", "GIF"}


def corpus_path(root: Path, value: str) -> Path:
    """Resolve a portable relative path without escaping the corpus root."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("image paths must be non-empty relative POSIX paths")
    relative = Path(value)
    if relative.is_absolute() or PureWindowsPath(value).drive or any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError("image paths must stay inside the corpus root")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("image path or symlink escapes the corpus root")
    return resolved


def _http_url(value) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except ValueError:
        return False


def _positive_int(value, *, allow_zero=False) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= (0 if allow_zero else 1)


def load_manifest(root: Path, manifest_path: Path | None = None) -> dict:
    path = manifest_path or root / "manifest.json"
    with path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict):
        raise ValueError("the manifest must contain a JSON object")
    return manifest


def validate_manifest(root=DEFAULT_CORPUS, manifest_path=None) -> dict:
    """Return integrity errors and coverage counts without loading ML models."""
    root = Path(root).resolve()
    manifest_path = Path(manifest_path) if manifest_path is not None else None
    report = {"valid": False, "source_count": 0, "case_count": 0, "coverage": {},
              "source_coverage": {}, "formats": {}, "errors": []}
    errors = report["errors"]
    try:
        manifest = load_manifest(root, manifest_path)
    except (OSError, ValueError) as exc:
        errors.append(f"Cannot read manifest: {exc}")
        return report
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        errors.append("schema_version must be 1")
    sources, cases = manifest.get("sources"), manifest.get("cases")
    if not isinstance(sources, list) or not sources:
        errors.append("sources must be a non-empty list")
        sources = []
    if not isinstance(cases, list) or not cases:
        errors.append("cases must be a non-empty list")
        cases = []
    report["source_count"], report["case_count"] = len(sources), len(cases)
    images, formats = {}, Counter()

    def image_info(value, owner):
        if not isinstance(value, str):
            errors.append(f"{owner}: missing image path")
            return None
        if value in images:
            return images[value]
        try:
            path = corpus_path(root, value)
            if not path.is_file():
                raise ValueError("file is missing")
            with Image.open(path) as image:
                info = {"width": image.width, "height": image.height, "format": image.format}
                if image.format not in _IMAGE_FORMATS:
                    raise ValueError(f"unsupported raster format {image.format}")
                image.verify()
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            info["sha256"] = digest.hexdigest()
            images[value] = info
            formats[info["format"]] += 1
            return info
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            errors.append(f"{owner}: {value}: {exc}")
            images[value] = None
            return None

    def tags_for(item, owner):
        tags = item.get("tags")
        if not isinstance(tags, list) or not all(isinstance(tag, str) and tag.strip() for tag in tags):
            errors.append(f"{owner}: tags must be a list of non-empty strings")
            return []
        return sorted(set(tags))

    source_ids, source_paths, source_tags = {}, {}, Counter()
    for position, source in enumerate(sources):
        owner = f"source[{position}]"
        if not isinstance(source, dict):
            errors.append(f"{owner}: source must be an object")
            continue
        identifier = source.get("id")
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            errors.append(f"{owner}: id must be a portable unique slug")
        elif identifier in source_ids:
            errors.append(f"{owner}: duplicate source id {identifier}")
        else:
            source_ids[identifier] = source
        owner = f"source {identifier or position}"
        for field in ("creator", "license"):
            if not isinstance(source.get(field), str) or not source[field].strip():
                errors.append(f"{owner}: {field} is required")
        for field in ("source_page", "image_url", "license_url"):
            if not _http_url(source.get(field)):
                errors.append(f"{owner}: {field} must be an HTTP(S) URL")
        source_tags.update(tags_for(source, owner))
        relative_path = source.get("relative_path")
        if isinstance(relative_path, str):
            if relative_path in source_paths:
                errors.append(f"{owner}: duplicate source path {relative_path}")
            source_paths[relative_path] = source
        info = image_info(relative_path, owner)
        digest = source.get("sha256")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            errors.append(f"{owner}: sha256 must be a 64-character hexadecimal digest")
        elif info is not None and digest.lower() != info["sha256"]:
            errors.append(f"{owner}: sha256 does not match downloaded file")
        for dimension in ("width", "height"):
            if not _positive_int(source.get(dimension)):
                errors.append(f"{owner}: {dimension} must be a positive integer")
            elif info is not None and source[dimension] != info[dimension]:
                errors.append(f"{owner}: {dimension} does not match image dimensions")

    case_ids, coverage = set(), Counter()
    for position, case in enumerate(cases):
        owner = f"case[{position}]"
        if not isinstance(case, dict):
            errors.append(f"{owner}: case must be an object")
            continue
        identifier = case.get("id")
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            errors.append(f"{owner}: id must be a portable unique slug")
        elif identifier in case_ids:
            errors.append(f"{owner}: duplicate case id {identifier}")
        else:
            case_ids.add(identifier)
        owner = f"case {identifier or position}"
        if not isinstance(case.get("description"), str) or not case["description"].strip():
            errors.append(f"{owner}: description is required")
        coverage.update(tags_for(case, owner))
        kind = case.get("kind")
        if kind not in ("original", "derived", "control"):
            errors.append(f"{owner}: kind must be original, derived or control")
        derivation = case.get("derivation", {})
        solid_control = (kind == "control" and isinstance(derivation, dict)
                         and derivation.get("operation") == "solid_control")
        if kind == "control" and not solid_control:
            errors.append(f"{owner}: control cases require derivation.operation=solid_control")
        info = image_info(case.get("target"), owner)
        references = case.get("references")
        if not isinstance(references, list):
            errors.append(f"{owner}: references must be a list")
        else:
            for reference in references:
                image_info(reference, f"{owner} reference")
        linked = case.get("source_ids")
        if not isinstance(linked, list) or not all(isinstance(value, str) for value in linked) or (not linked and not solid_control):
            errors.append(f"{owner}: source_ids must be a non-empty list except for an explicit solid control")
            linked = []
        else:
            if solid_control and linked:
                errors.append(f"{owner}: a generated solid control must have source_ids=[]")
            for identifier in linked:
                if identifier not in source_ids:
                    errors.append(f"{owner}: unknown source id {identifier}")
        if kind == "original" and linked and case.get("target") not in {
                source_ids[identifier].get("relative_path") for identifier in linked if identifier in source_ids}:
            errors.append(f"{owner}: original target must match a linked source file")
        if "sha256" in case:
            digest = case["sha256"]
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                errors.append(f"{owner}: target sha256 must be a 64-character hexadecimal digest")
            elif info is not None and digest.lower() != info["sha256"]:
                errors.append(f"{owner}: target sha256 does not match file")
        for dimension in ("width", "height"):
            if dimension in case:
                if not _positive_int(case[dimension]):
                    errors.append(f"{owner}: target {dimension} must be a positive integer")
                elif info is not None and case[dimension] != info[dimension]:
                    errors.append(f"{owner}: target {dimension} does not match image dimensions")
        expected = case.get("expected", {})
        if not isinstance(expected, dict):
            errors.append(f"{owner}: expected must be an object")
            continue
        for field in ("face_count", "min_faces", "max_faces"):
            if field in expected and not _positive_int(expected[field], allow_zero=True):
                errors.append(f"{owner}: expected.{field} must be a non-negative integer")
        if case.get("detector", "page") not in ("image", "page"):
            errors.append(f"{owner}: detector must be image or page")
    report["coverage"] = dict(sorted(coverage.items()))
    report["source_coverage"] = dict(sorted(source_tags.items()))
    report["formats"] = dict(sorted(formats.items()))
    report["valid"] = not errors
    return report


def _expected_count_errors(expected, count):
    errors = []
    if "face_count" in expected and count != expected["face_count"]:
        errors.append(f"expected {expected['face_count']} face(s), observed {count}")
    if "min_faces" in expected and count < expected["min_faces"]:
        errors.append(f"expected at least {expected['min_faces']} face(s), observed {count}")
    if "max_faces" in expected and count > expected["max_faces"]:
        errors.append(f"expected at most {expected['max_faces']} face(s), observed {count}")
    return errors


def detect_cases(root, manifest, *, models_path=None, min_face_size=24, threads=4,
                 case_ids=(), tags=(), limit=None, annotate=False, pipeline=None):
    """Observe selected cases sequentially; an injected pipeline supports unit tests."""
    root = Path(root).resolve()
    selected = [case for case in manifest["cases"] if (not case_ids or case["id"] in case_ids)
                and (not tags or set(case.get("tags", ())).intersection(tags))]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("No corpus cases match the requested detection filters")
    if pipeline is None:
        os.environ["VISENLO_DEVICE"] = "cpu"
        os.environ["VISENLO_THREADS"] = str(threads)
        sys.path.insert(0, str(ROOT))
        from visenlo.pipeline import PipelineConfig, VisenloPipeline
        pipeline = VisenloPipeline(str(models_path or ROOT / "models"),
                                   PipelineConfig(min_face_size=min_face_size, save_swaps=False,
                                                  codeformer_enabled=False))
    observed = []
    for number, case in enumerate(selected, 1):
        started = time.perf_counter()
        entry = {"id": case["id"], "target": case["target"], "detector": case.get("detector", "page"),
                 "expected": case.get("expected", {}), "faces": []}
        try:
            import numpy as np
            import cv2
            with Image.open(corpus_path(root, case["target"])) as source:
                image = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(source).convert("RGB")), cv2.COLOR_RGB2BGR)
            records = (pipeline.detect_page_faces(image) if entry["detector"] == "page"
                       else pipeline.detect_faces(image))
            for index, record in enumerate(records):
                gender = None if record.gender is None else int(record.gender)
                entry["faces"].append({"index": index, "bbox": [int(value) for value in record.bbox],
                                       "predicted_gender": gender, "detection_score": float(record.score),
                                       "quality": float(record.quality)})
            entry["observed_face_count"] = len(records)
            entry["expectation_failures"] = _expected_count_errors(entry["expected"], len(records))
            checks = any(key in entry["expected"] for key in ("face_count", "min_faces", "max_faces"))
            entry["status"] = "fail" if entry["expectation_failures"] else ("pass" if checks else "observed")
            if annotate:
                sys.path.insert(0, str(ROOT))
                from visenlo.page_selection import make_page_selection, render_page
                destination = root / "reports" / "annotated" / f"{case['id']}.png"
                destination.parent.mkdir(parents=True, exist_ok=True)
                render_page(image, make_page_selection(case["target"], image, records)).save(destination)
                entry["annotation"] = destination.relative_to(root).as_posix()
        except Exception as exc:
            entry["status"], entry["error"] = "error", str(exc)
        entry["seconds"] = round(time.perf_counter() - started, 3)
        observed.append(entry)
        print(f"[{number}/{len(selected)}] {case['id']}: {entry['status']}"
              + (f" ({entry['observed_face_count']} face(s))" if "observed_face_count" in entry else ""), flush=True)
    counts = Counter(entry["status"] for entry in observed)
    return {"schema_version": 1, "runtime": "CPUExecutionProvider", "min_face_size": min_face_size,
            "gender_note": "predicted_gender is the model's 0/1 estimate, not a person's identity or ground truth",
            "summary": {"cases": len(observed), **dict(counts)}, "cases": observed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_CORPUS, help="Public corpus directory")
    parser.add_argument("--manifest", type=Path, help="Alternate manifest JSON")
    parser.add_argument("--json", action="store_true", help="Print the integrity report as JSON")
    parser.add_argument("--detect", action="store_true", help="Run existing local models on CPU; never download weights")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--min-face-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--case", action="append", default=[], dest="case_ids", help="Only this case id (repeatable)")
    parser.add_argument("--tag", action="append", default=[], help="Only cases bearing one of these tags (repeatable)")
    parser.add_argument("--limit", type=int, help="Bound the number of detector runs")
    parser.add_argument("--annotate", action="store_true", help="Save bounded numbered face-box previews")
    parser.add_argument("--output", type=Path, help="Detection report; default: ROOT/reports/detection.json")
    args = parser.parse_args(argv)
    if args.min_face_size <= 0 or args.threads <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("minimum face size, threads and limit must be positive")
    integrity = validate_manifest(args.root, args.manifest)
    if args.json:
        print(json.dumps(integrity, indent=2))
    else:
        print(f"Corpus: {integrity['source_count']} source photo(s), {integrity['case_count']} case(s)")
        print("Coverage: " + ", ".join(f"{tag}={count}" for tag, count in integrity["coverage"].items()))
        for error in integrity["errors"]:
            print(f"[FAIL] {error}")
        if integrity["valid"]:
            print("[ok] Image paths, hashes, dimensions, provenance fields and case references verified")
    if not integrity["valid"]:
        return 1
    if not args.detect:
        return 0
    manifest = load_manifest(args.root, args.manifest)
    unknown = set(args.case_ids) - {case["id"] for case in manifest["cases"]}
    if unknown:
        parser.error("unknown case id(s): " + ", ".join(sorted(unknown)))
    try:
        detection = detect_cases(args.root, manifest, models_path=args.models, min_face_size=args.min_face_size,
                                 threads=args.threads, case_ids=args.case_ids, tags=args.tag,
                                 limit=args.limit, annotate=args.annotate)
    except ValueError as exc:
        parser.error(str(exc))
    destination = args.output or args.root / "reports" / "detection.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(detection, indent=2) + "\n", encoding="utf-8")
    print(f"Detection report: {destination}")
    return 1 if any(entry["status"] in ("fail", "error") for entry in detection["cases"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
