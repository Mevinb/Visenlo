"""Photo-corpus integrity checks: synthetic metadata by default, real files opt in."""
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_image_corpus", ROOT / "scripts" / "check_image_corpus.py")
corpus = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(corpus)


@pytest.fixture
def fixture_corpus(tmp_path):
    root = tmp_path / "corpus"
    image_path = root / "originals" / "photo.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (20, 16), "red").save(image_path)
    source = {"id": "photo", "relative_path": "originals/photo.png",
              "source_page": "https://example.org/photo", "image_url": "https://example.org/photo.png",
              "creator": "Synthetic unit-test fixture", "license": "CC0-1.0",
              "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
              "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
              "width": 20, "height": 16, "tags": ["frontal"]}
    manifest = {"schema_version": 1, "sources": [source],
                "cases": [{"id": "frontal", "description": "Synthetic metadata fixture, not a downloaded photo",
                           "target": "originals/photo.png", "references": [], "source_ids": ["photo"],
                           "kind": "original", "tags": ["frontal", "single_face"], "expected": {"face_count": 1}}]}
    write_manifest(root, manifest)
    return root, manifest


def write_manifest(root, manifest):
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_integrity_and_coverage_do_not_require_models(fixture_corpus, monkeypatch, capsys):
    root, manifest = fixture_corpus
    second = deepcopy(manifest["cases"][0])
    second.update(id="repeated", kind="derived", tags=["frontal", "multi_panel", "frontal"])
    manifest["cases"].append(second)
    write_manifest(root, manifest)
    report = corpus.validate_manifest(root)
    assert report["valid"] and report["errors"] == []
    assert report["source_count"] == 1 and report["case_count"] == 2
    assert report["coverage"] == {"frontal": 2, "multi_panel": 1, "single_face": 1}
    assert report["formats"] == {"PNG": 1}
    monkeypatch.setattr(corpus, "detect_cases", lambda *args, **kwargs: pytest.fail("integrity unexpectedly ran models"))
    assert corpus.main(["--root", str(root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]


@pytest.mark.parametrize("path", ["../outside.png", "/tmp/outside.png", "C:/outside.png",
                                  "C:outside.png", "originals/../photo.png", "originals\\photo.png"])
def test_manifest_rejects_escaping_and_nonportable_paths(fixture_corpus, path):
    root, manifest = fixture_corpus
    manifest["cases"][0]["target"] = path
    write_manifest(root, manifest)
    report = corpus.validate_manifest(root)
    assert not report["valid"]
    assert any("corpus root" in error or "relative POSIX" in error for error in report["errors"])


def test_symlink_cannot_point_outside_corpus(fixture_corpus, tmp_path):
    root, manifest = fixture_corpus
    outside = tmp_path / "outside.png"
    Image.new("RGB", (20, 16), "green").save(outside)
    linked = root / "originals" / "linked.png"
    linked.symlink_to(outside)
    manifest["cases"][0].update(target="originals/linked.png", kind="derived")
    write_manifest(root, manifest)
    assert any("symlink escapes" in error for error in corpus.validate_manifest(root)["errors"])


def test_changed_source_bytes_fail_the_recorded_hash(fixture_corpus):
    root, _ = fixture_corpus
    Image.new("RGB", (20, 16), "blue").save(root / "originals/photo.png")
    assert any("sha256 does not match" in error for error in corpus.validate_manifest(root)["errors"])


def test_source_dimensions_and_hash_format_are_checked(fixture_corpus):
    root, manifest = fixture_corpus
    manifest["sources"][0].update(width=21, height=True, sha256="not a digest")
    write_manifest(root, manifest)
    errors = corpus.validate_manifest(root)["errors"]
    assert any("width does not match" in error for error in errors)
    assert any("height must be a positive integer" in error for error in errors)
    assert any("64-character" in error for error in errors)


def test_target_optional_hash_and_dimensions_are_checked(fixture_corpus):
    root, manifest = fixture_corpus
    manifest["cases"][0].update(sha256="0" * 64, width=99, height=22)
    write_manifest(root, manifest)
    errors = corpus.validate_manifest(root)["errors"]
    assert sum("target" in error for error in errors) == 3


def test_required_provenance_is_not_guessed(fixture_corpus):
    root, manifest = fixture_corpus
    source = manifest["sources"][0]
    source.update(license="", creator="", license_url="https://[bad", source_page="file:///tmp/photo")
    write_manifest(root, manifest)
    errors = corpus.validate_manifest(root)["errors"]
    assert any("license is required" in error for error in errors)
    assert any("creator is required" in error for error in errors)
    assert any("license_url" in error for error in errors)
    assert any("source_page" in error for error in errors)


def test_duplicate_ids_are_reported(fixture_corpus):
    root, manifest = fixture_corpus
    manifest["sources"].append(deepcopy(manifest["sources"][0]))
    manifest["cases"].append(deepcopy(manifest["cases"][0]))
    write_manifest(root, manifest)
    errors = corpus.validate_manifest(root)["errors"]
    assert any("duplicate source id" in error for error in errors)
    assert any("duplicate case id" in error for error in errors)


def test_case_source_and_reference_links_must_exist(fixture_corpus):
    root, manifest = fixture_corpus
    manifest["cases"][0].update(source_ids=["missing"], references=["originals/missing.png"])
    write_manifest(root, manifest)
    errors = corpus.validate_manifest(root)["errors"]
    assert any("unknown source id missing" in error for error in errors)
    assert any("file is missing" in error for error in errors)


def test_original_case_cannot_disguise_an_unlinked_image(fixture_corpus):
    root, manifest = fixture_corpus
    Image.new("RGB", (20, 16), "blue").save(root / "other.png")
    manifest["cases"][0]["target"] = "other.png"
    write_manifest(root, manifest)
    assert any("original target must match" in error for error in corpus.validate_manifest(root)["errors"])


def test_explicit_solid_control_does_not_claim_a_photograph_source(fixture_corpus):
    root, manifest = fixture_corpus
    Image.new("RGB", (20, 16), "gray").save(root / "blank.png")
    manifest["cases"].append({"id": "blank", "description": "Generated flat no-face control",
                              "target": "blank.png", "references": [], "source_ids": [],
                              "kind": "control", "tags": ["no_face"],
                              "derivation": {"operation": "solid_control"},
                              "expected": {"face_count": 0}})
    write_manifest(root, manifest)
    assert corpus.validate_manifest(root)["valid"]


@pytest.mark.parametrize("kind,derivation", [("derived", {"operation": "solid_control"}),
                                             ("original", {}), ("control", {"operation": "crop"})])
def test_other_cases_cannot_omit_their_photograph_sources(fixture_corpus, kind, derivation):
    root, manifest = fixture_corpus
    manifest["cases"][0].update(kind=kind, source_ids=[], derivation=derivation)
    write_manifest(root, manifest)
    report = corpus.validate_manifest(root)
    assert not report["valid"] and any("source_ids" in error for error in report["errors"])


def test_expected_face_counts_are_nonnegative_integers(fixture_corpus):
    root, manifest = fixture_corpus
    manifest["cases"][0]["expected"] = {"face_count": True, "min_faces": -1, "max_faces": .5}
    write_manifest(root, manifest)
    assert sum("non-negative integer" in error for error in corpus.validate_manifest(root)["errors"]) == 3


def test_corrupt_image_is_not_accepted_as_a_fixture(fixture_corpus):
    root, _ = fixture_corpus
    (root / "originals/photo.png").write_bytes(b"<html>download failed</html>")
    assert not corpus.validate_manifest(root)["valid"]


def test_missing_and_invalid_manifest_return_reports(tmp_path):
    assert not corpus.validate_manifest(tmp_path)["valid"]
    write_manifest(tmp_path, [])
    assert "JSON object" in corpus.validate_manifest(tmp_path)["errors"][0]
    write_manifest(tmp_path, {"schema_version": 1, "sources": [], "cases": []})
    assert len(corpus.validate_manifest(tmp_path)["errors"]) == 2


class _Detector:
    def __init__(self):
        self.calls = []

    def detect_page_faces(self, image):
        self.calls.append("page")
        return [SimpleNamespace(bbox=(1, 2, 4, 5), gender=0, score=.9, quality=.8)]

    def detect_faces(self, image):
        self.calls.append("image")
        return []


def test_detection_observations_do_not_replace_curated_expectations(fixture_corpus, capsys):
    root, manifest = fixture_corpus
    case = manifest["cases"][0]
    wrong = {**deepcopy(case), "id": "wrong", "expected": {"min_faces": 2}}
    unannotated = {**deepcopy(case), "id": "observe", "expected": {}}
    no_face = {**deepcopy(case), "id": "empty", "detector": "image", "expected": {"face_count": 0}}
    manifest["cases"].extend([wrong, unannotated, no_face])
    original_manifest = deepcopy(manifest)
    detector = _Detector()
    report = corpus.detect_cases(root, manifest, pipeline=detector)
    assert [entry["status"] for entry in report["cases"]] == ["pass", "fail", "observed", "pass"]
    assert report["summary"] == {"cases": 4, "pass": 2, "fail": 1, "observed": 1}
    assert report["cases"][0]["faces"][0]["predicted_gender"] == 0
    assert "not a person's identity" in report["gender_note"]
    assert detector.calls == ["page", "page", "page", "image"]
    assert manifest == original_manifest


def test_detection_filters_and_limits_bound_work(fixture_corpus):
    root, manifest = fixture_corpus
    manifest["cases"].append({**deepcopy(manifest["cases"][0]), "id": "second", "tags": ["profile"]})
    detector = _Detector()
    report = corpus.detect_cases(root, manifest, case_ids=["second"], tags=["profile"], limit=1, pipeline=detector)
    assert [entry["id"] for entry in report["cases"]] == ["second"] and detector.calls == ["page"]
    with pytest.raises(ValueError, match="No corpus cases"):
        corpus.detect_cases(root, manifest, tags=["not-present"], pipeline=detector)


@pytest.mark.skipif(os.environ.get("VISENLO_TEST_IMAGE_CORPUS") != "1",
                    reason="Set VISENLO_TEST_IMAGE_CORPUS=1 to check downloaded public test photos")
def test_downloaded_public_photo_corpus_is_consistent():
    if not (corpus.DEFAULT_CORPUS / "manifest.json").is_file():
        pytest.skip("Public photo corpus has not been downloaded")
    report = corpus.validate_manifest(corpus.DEFAULT_CORPUS)
    assert report["valid"], "\n".join(report["errors"])
