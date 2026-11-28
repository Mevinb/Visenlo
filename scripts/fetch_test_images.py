#!/usr/bin/env python3
"""Fetch the curated public photo corpus, checking the recorded bytes.

No accounts, scraping, or model downloads. The manifest records the exact
public source URL, image URL, attribution, rights, and expected SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def safe_path(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str):
        raise ValueError("Corpus paths must be strings")
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Unsafe corpus path: {relative}")
    return path


def fetch_sources(root, manifest, only=()):
    failures = []
    selected = set(only)
    unknown = selected - {source["id"] for source in manifest["sources"]}
    if unknown:
        raise ValueError("Unknown source IDs: " + ", ".join(sorted(unknown)))
    for source in manifest["sources"]:
        if selected and source["id"] not in selected:
            continue
        target = safe_path(root, source["relative_path"])
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == source["sha256"]:
            print(f"[keep] {source['id']}", flush=True)
            continue
        temporary = target.with_suffix(target.suffix + ".download")
        try:
            if not source["image_url"].startswith("https://"):
                raise ValueError("Image downloads must use HTTPS")
            request = urllib.request.Request(source["image_url"], headers={
                "User-Agent": "Visenlo-public-test-corpus/1.0 (local regression fixtures)"})
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
                while chunk := response.read(256 * 1024):
                    size += len(chunk)
                    if size > 30 * 1024 * 1024:
                        raise ValueError("Photo exceeds the 30 MiB per-file download limit")
                    output.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != source["sha256"]:
                raise ValueError("Image bytes changed at the source; review the new asset before updating its checksum")
            temporary.replace(target)
            print(f"[ok] {source['id']} ({size / 1024:.0f} KiB)", flush=True)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            failures.append(source["id"])
            print(f"[fail] {source['id']}: {exc}", file=sys.stderr, flush=True)
            temporary.unlink(missing_ok=True)
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                print("Source rate limit reached; retry later. Existing files have been kept.", file=sys.stderr)
                break
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "testdata/public")
    parser.add_argument("--source", action="append", default=[], help="Download only this source ID (repeatable)")
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text())
    failures = fetch_sources(args.root, manifest, args.source)
    if failures:
        return 1
    print("Original photos are ready. Run scripts/build_image_corpus.py to recreate the regression cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
