# Public real-photo regression corpus

Open **[index.html](index.html)** to browse and filter the local images by problem.
The browser uses small local thumbnails; clicking an image opens its full file.

The collection contains downloaded photographs with individual source links,
credits, rights, exact file hashes, and visual-review notes in
[manifest.json](manifest.json). Sources are Wikimedia Commons, NASA, and the
official institutions credited on those file pages. The original downloaded
provider renditions remain unchanged. Subject IDs come from source captions,
not recognition guesses.

| Folder / file | Contents |
| --- | --- |
| `originals/portraits/` | Frontal and environmental portraits, multiple photos of the same person, glasses, facial hair, age and hairstyle variation |
| `originals/scenes/` | Real pairs, groups and crowds, head roll, different scales, helmets, a profile photo, and a real no-face negative |
| `cases/references/` | Documented portrait crops for consistent source inputs |
| `cases/selection/` | Explicit selection, ambiguous automatic matching, and reordered people |
| `cases/identity/` | Same-person reference pairs, reordered references, and deliberately unrelated references |
| `cases/pages/` | Photo-based grids with 12/24 faces and a tall page, for repeated-character assignment |
| `cases/quality/`, `lighting/`, `pose/`, `orientation/`, `scale/`, `occlusion/` | Controlled transforms with recorded parameters |
| `cases/negative/` | A clearly labeled generated blank control |
| [COVERAGE.md](COVERAGE.md) | Mapping from known failure categories to fixtures and remaining limits |
| `reports/detection.json` | Local model observations, separate from curated expectations |
| `reports/annotated/` | Numbered detection previews when `--annotate` is requested |

Original photos, deterministic photo variants, and generated controls have
different `kind` values. The panel layouts are assemblies of real photographs,
not downloaded manga pages or examples of generated manga realism. Simulated
occlusion cases are named explicitly; they are not described as natural hands
or eyeglasses.

## Recreate or verify the folder

Run from the `ReactorX` directory:

```bash
.venv/bin/python scripts/fetch_test_images.py
.venv/bin/python scripts/build_image_corpus.py
.venv/bin/python scripts/check_image_corpus.py
```

The fetcher keeps existing matching files, downloads the exact manifest URLs,
checks SHA-256, and stops on a source rate limit. It does not download models or
modify originals. The builder records its Pillow/NumPy versions because image
encoding may differ between library versions.

Run the optional model check using already installed local weights:

```bash
.venv/bin/python scripts/check_image_corpus.py --detect --annotate --threads 4
# Or inspect a bounded subset:
.venv/bin/python scripts/check_image_corpus.py --detect --case mixed_pair_a_b --case six_panels_twelve_faces
# Include real-file integrity checks in pytest:
VISENLO_TEST_IMAGE_CORPUS=1 .venv/bin/python -m pytest tests/test_image_corpus.py -q
```

`--detect` is sequential CPU detection. Pass/fail refers to curated face-count
expectations where provided; `observed` means no count oracle was supplied.
The report does not turn detector results into ground truth. Predicted gender
is the model's binary estimate and is not a person's identity label. The
identity/selection expectations in a case are additional review recipes;
the detection runner alone does not evaluate swap quality, identity fidelity,
mouth/eye preservation, or all UI gestures.

## Review recipes

- **Wrong person in a group:** use `mixed_pair_a_b`, choose one face, and check
  that the other person's region stays unchanged.
- **References becoming mixed:** use `reference_identity_reordered` with the
  supplied pair references, then `reference_identity_unrelated`, which must
  reject combining two different people.
- **Repeated manga appearances:** use the12/24-face and tall-page fixtures.
  Assign a subset, including indices above 7, to A/B, switch pages, and verify
  selections stay attached to their reviewed boxes and page dimensions stay
  unchanged.
- **Ambiguous automatic selection:** use `ambiguous_same_person_twice`,
  `ambiguous_three_faces`, and the real same-presentation groups.
- **Detector and quality failures:** use the original crowd, profile, helmets,
  background-painted-face scene, partial-edge, blur, lighting, tiny-face and
  EXIF cases. A difficult image is retained even if the model currently fails;
  record the result rather than weakening the expected behavior to match it.

## Attribution and storage

Rights and attribution differ per source. Keep each source's credit, license
link and recorded notes with that image and any adaptations. The local browser
includes a source/credit table. For example, the 2009 Obama portrait is CC BY 3.0
and the Quinn Dombrowski profile photo is CC BY-SA 2.0; the manifest records the
individual public-domain government photographs separately.

Downloaded photos, derived images, thumbnails, draft source fragments and
model reports stay local and are ignored by Git. The source ZIP includes only
this README, the manifest, coverage notes and the fetching/building/checking
scripts. It excludes all image files and test outputs. Other private files
under `testdata/` remain excluded.
