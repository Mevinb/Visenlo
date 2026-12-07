"""Edit record written into saved results.

Each saved PNG carries a short record of the edit: that a face was swapped,
with which model and finishing settings, and where the changed faces are. It
answers "which settings made this one?" later on, and tells anyone who opens
the file that the picture was edited. File names, identity names and
embeddings are never written.

The record sits in ``tEXt`` chunks, where common tools find it (exiftool,
Pillow's ``Image.text``). Pixels are untouched.
"""

from __future__ import annotations

import json
import struct
import time
import zlib

GENERATOR = "Visenlo"
_PNG = b"\x89PNG\r\n\x1a\n"
_SETTINGS = ("quality_mode", "min_face_size", "verification_threshold", "color_strength", "sharpen_strength",
             "restoration_blend", "codeformer_weight", "occluder_enabled", "mouth_mode", "eye_mode",
             "mask_mode", "blend_mode", "inswapper_precision", "boost_dealias")


def edit_record(model, cfg, reports=()) -> dict:
    """Describe one finished swap. `cfg` is the PipelineConfig that produced it."""
    settings = {name: getattr(cfg, name) for name in _SETTINGS}
    settings["restorer"] = cfg.restorer if cfg.codeformer_enabled else None
    # The person's label stays out: it can hold the name of a saved identity.
    faces = [{"index": int(report.face_index), "bbox": [int(value) for value in report.bbox],
              "boost": int(report.boost), "profile": report.profile,
              "similarity": None if report.similarity is None else round(float(report.similarity), 3),
              "verified": bool(report.verified), "restoration": report.restoration,
              "notes": list(report.extras)} for report in reports]
    return {"generator": GENERATOR, "edit": "face swap", "ai_modified": True,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": str(model),
            "settings": settings, "faces": faces}


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def embed(encoded: bytes, record: dict | None) -> bytes:
    """Return PNG bytes carrying `record`; anything else passes through unchanged."""
    if not record or not encoded.startswith(_PNG):
        return encoded
    fields = (("Software", GENERATOR),
              ("Description", f"AI-edited image (face swap) made with {GENERATOR}, model {record.get('model')}"),
              ("visenlo", json.dumps(record, separators=(",", ":"), sort_keys=True)))
    chunks = b"".join(_chunk(b"tEXt", key.encode("latin-1") + b"\0" + value.encode("latin-1", "replace"))
                      for key, value in fields)
    # Text chunks may sit anywhere after the header chunk; keep them first.
    head = 8 + 12 + struct.unpack(">I", encoded[8:12])[0]
    return encoded[:head] + chunks + encoded[head:]


def parse_record(data: bytes) -> dict | None:
    """The edit record inside PNG bytes, or None."""
    if not data.startswith(_PNG):
        return None
    try:
        position = 8
        while position + 8 <= len(data):
            length, kind = struct.unpack(">I4s", data[position:position + 8])
            body = data[position + 8:position + 8 + length]
            if kind in (b"IDAT", b"IEND"):
                break
            if kind == b"tEXt" and body.startswith(b"visenlo\0"):
                record = json.loads(body[8:].decode("latin-1"))
                return record if isinstance(record, dict) else None
            position += 12 + length
    except ValueError:
        pass
    return None


def read_record(path) -> dict | None:
    """The edit record of a saved PNG file, or None when it has none."""
    with open(path, "rb") as handle:
        # The record sits in the file header, ahead of the pixel data.
        return parse_record(handle.read(1 << 20))
