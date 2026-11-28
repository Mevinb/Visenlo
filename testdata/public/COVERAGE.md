# Coverage of known face-swap failure modes

Original means a downloaded real photograph. Derived means a documented deterministic transform or layout; generated controls are explicitly labeled.

| Problem tag | Original-photo cases | Controlled cases |
| --- | ---: | ---: |
| frontal | 7 | 2 |
| profile | 1 | 0 |
| group | 8 | 9 |
| mixed_group | 6 | 6 |
| same_presentation_group | 3 | 1 |
| small_faces | 2 | 3 |
| more_than_eight | 2 | 3 |
| occlusion | 1 | 3 |
| eyewear | 1 | 0 |
| head_roll | 3 | 1 |
| low_light | 0 | 2 |
| low_resolution | 0 | 2 |
| blur | 0 | 2 |
| exif_orientation | 0 | 1 |
| reordered_references | 0 | 2 |
| unrelated_references | 0 | 1 |
| repeated_panels | 0 | 3 |
| boundary_faces | 0 | 1 |
| no_face | 1 | 1 |

Known gaps: all listed categories have at least one fixture.

Coverage of a category is not a claim that every pose or image distribution is covered, or that a model passes the cases. Detection observations belong in reports/detection.json and are separate from curated expectations.

Not represented as solved: heavily stylized drawn faces, every demographic/lighting combination, twins, and complete comic-art identity quality. Photo-based panel fixtures exercise layout and selection, not a claim of manga-art realism.

## Recorded local detector check

Runtime: CPUExecutionProvider; minimum face size: 24px.

56 cases recorded: 29 matched their curated count, 1 count mismatches, 26 observation-only cases, 0 processing errors.

This checks detection counts, not finished swap quality or all identity/selection behavior. Full observations and box previews are in [the local report](reports/detection.json).
- `original_michelle_obama_2009`: expected 1 face(s), observed 2.

The Michelle2009 scene includes a framed painted face behind the photographed person. Keep that extra detection as an explicit-selection regression case; the count mismatch has not been hidden or changed to force a pass.
