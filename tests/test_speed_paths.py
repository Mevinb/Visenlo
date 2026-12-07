"""Faster paths must hand back exactly what the slower ones did."""
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

import app
from visenlo import parsing
from visenlo.parsing import LABELS, BisenetParser, label_graph

CPU = ["CPUExecutionProvider"]


def _parser_model(path, rng, classes=19, size=16):
    """A one-layer stand-in for the parser export: scores first, auxiliary heads after."""
    weight = numpy_helper.from_array(rng.normal(size=(classes, 3, 3, 3)).astype(np.float32), "weight")
    nodes = [helper.make_node("Conv", ["input", "weight"], ["output"], pads=[1, 1, 1, 1]),
             helper.make_node("Identity", ["output"], ["aux"])]
    graph = helper.make_graph(
        nodes, "parser fixture",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, size, size])],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", classes, size, size]) for name in ("output", "aux")],
        [weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)])
    model.ir_version = 8
    onnx.save(model, path)
    return path


def test_label_graph_only_appends_the_class_choice(tmp_path, rng):
    path = _parser_model(tmp_path / "parser.onnx", rng)
    original = path.read_bytes()
    edited = onnx.load_model_from_string(label_graph(path))
    assert path.read_bytes() == original
    assert [output.name for output in edited.graph.output] == [LABELS]
    added = edited.graph.node[-1]
    assert added.op_type == "ArgMax" and list(added.input) == ["output"]
    assert {a.name: a.i for a in added.attribute} == {"axis": 1, "keepdims": 0}
    assert list(edited.graph.node[:-1]) == list(onnx.load(path).graph.node)
    assert list(edited.graph.initializer) == list(onnx.load(path).graph.initializer)


def test_labels_from_the_graph_equal_the_argmax_of_the_scores(tmp_path, rng):
    path = str(_parser_model(tmp_path / "parser.onnx", rng))
    fast = BisenetParser(path, CPU)
    with patch.object(parsing, "label_graph", side_effect=RuntimeError("unexpected export")):
        plain = BisenetParser(path, CPU)
    assert fast.labels_in_graph and not plain.labels_in_graph
    assert fast.size == plain.size == 16
    for shape in ((16, 16, 3), (40, 28, 3), (9, 30, 3)):
        crop = rng.integers(0, 256, shape, dtype=np.uint8)
        quick, slow = fast(crop), plain(crop)
        assert quick.dtype == slow.dtype == np.int32 and quick.shape == shape[:2]
        assert np.array_equal(quick, slow)
    assert len(np.unique(fast(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)))) > 3


def test_tied_scores_choose_the_first_class_both_ways(tmp_path):
    weight = numpy_helper.from_array(np.zeros((4, 3, 3, 3), np.float32), "weight")
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "weight"], ["output"], pads=[1, 1, 1, 1])], "flat scores",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8, 8])], [weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)])
    model.ir_version = 8
    path = str(tmp_path / "flat.onnx")
    onnx.save(model, path)
    crop = np.full((8, 8, 3), 120, np.uint8)
    assert not BisenetParser(path, CPU)(crop).any()


# --- studio ----------------------------------------------------------------------
def test_gallery_gets_the_saved_file_only_where_gradio_can_serve_it(tmp_path):
    pixels = np.zeros((4, 6, 3), np.uint8)
    pixels[:, :, 0] = 200                                   # blue in BGR
    in_temp = os.path.join(tempfile.gettempdir(), "visenlo-result.png")
    assert app._gallery_item(pixels, in_temp) == in_temp
    assert app._gallery_item(pixels, os.path.join(os.getcwd(), "outputs", "2026-12-06_00.png")).endswith("2026-12-06_00.png")
    elsewhere = app._gallery_item(pixels, "/srv/other-disk/outputs/2026-12-06_00.png")
    assert isinstance(elsewhere, Image.Image) and elsewhere.getpixel((0, 0)) == (0, 0, 200)


def test_batch_sends_result_files_and_does_not_resend_the_gallery_before_each_image(tmp_path, tmp_config_dir):
    saved = []

    class Pipeline:
        cancel_event = __import__("threading").Event()

        def analyze_references(self, images, index, label=""):
            return object()

        def swap(self, target, assignments, model):
            path = tmp_path / f"result_{len(saved)}.png"
            Image.fromarray(target[:, :, ::-1]).save(path)
            saved.append(str(path))
            return SimpleNamespace(image=target, status="Visenlo complete", saved_path=str(path), debug={})

    targets = []
    for index, color in enumerate(("red", "green", "blue")):
        path = tmp_path / f"page{index}.png"
        Image.new("RGB", (24, 24), color).save(path)
        targets.append(str(path))
    settings = [app.SETTING_DEFAULTS[key] for key in app.SETTING_KEYS]
    with patch.object(app, "_check_models", return_value=("", True)), \
         patch.object(app, "get_pipeline", return_value=Pipeline()):
        updates = list(app.run_images(targets, [targets[0]], None, None, None, "(none)", "(none)", "(none)", "(none)",
                                      None, "Single face (index)", 0, 0, *(["Keep"] * app.MAX_MAP_FACES), *settings))
    galleries = [update[0] for update in updates]
    assert galleries[0] == []
    before_each = [galleries[1], galleries[3], galleries[5]]
    after_each = [galleries[2], galleries[4], galleries[6]]
    assert all(isinstance(item, dict) and "value" not in item for item in before_each)
    assert [len(gallery) for gallery in after_each] == [1, 2, 3]
    assert galleries[-1] == [(path, f"page{index}.png") for index, path in enumerate(saved)]
    assert [after for _, after in updates[-1][2]] == saved
    assert "3 of 3 images completed" in updates[-1][1]


def test_page_being_edited_is_decoded_once_until_its_file_changes(tmp_path):
    app._decoded_page.cache_clear()
    path = tmp_path / "page.png"
    Image.new("RGB", (30, 20), "red").save(path)
    decodes = []
    real = app._load_bgr

    def counting(file):
        decodes.append(file)
        return real(file)

    with patch.object(app, "_load_bgr", side_effect=counting):
        first, again = app._load_page(str(path)), app._load_page(str(path))
        assert first is again and len(decodes) == 1
        assert np.array_equal(first, real(str(path))) and not first.flags.writeable
        Image.new("RGB", (30, 20), "blue").save(path)
        os.utime(path, ns=(1, 1))
        changed = app._load_page(str(path))
        assert len(decodes) == 2 and changed[0, 0].tolist() == [255, 0, 0]
        # A file that cannot be inspected is read directly, so the usual error surfaces.
        with pytest.raises(FileNotFoundError):
            app._load_page(str(tmp_path / "missing.png"))
    app._decoded_page.cache_clear()


# --- model thread ----------------------------------------------------------------
def test_model_calls_from_any_thread_run_on_one_thread(tmp_path, monkeypatch):
    import threading

    from visenlo.pipeline import PipelineConfig, VisenloPipeline

    pipe = VisenloPipeline(str(tmp_path / "models"), PipelineConfig(save_swaps=False))
    seen = []
    monkeypatch.setattr(pipe, "_ensure_analysis", lambda: None)
    monkeypatch.setattr(pipe, "_detect_adaptive", lambda image: seen.append(threading.get_ident()) or [])
    image = np.zeros((64, 64, 3), np.uint8)
    callers = [threading.Thread(target=pipe.detect_faces, args=(image,)) for _ in range(4)]
    for caller in callers:
        caller.start()
        caller.join()
    assert pipe.detect_faces(image) == [] and pipe.detect_page_faces(image) == []
    assert len(seen) == 6 and len(set(seen)) == 1
    assert seen[0] not in {caller.ident for caller in callers} | {threading.get_ident()}
    # Public calls made from inside a model call run in place instead of waiting for themselves.
    with pytest.raises(ValueError, match="at least one reference"):
        pipe.process([], image)
    with pytest.raises(RuntimeError, match="No usable reference"):
        pipe.process([image], image)
    assert len(set(seen)) == 1


def test_errors_and_cancellation_reach_the_caller(tmp_path, monkeypatch):
    from visenlo.pipeline import PipelineConfig, SwapCancelled, VisenloPipeline

    pipe = VisenloPipeline(str(tmp_path / "models"), PipelineConfig(save_swaps=False))
    monkeypatch.setattr(pipe, "_ensure_analysis", lambda: None)

    def cancelled(image):
        raise SwapCancelled("Swap cancelled")

    monkeypatch.setattr(pipe, "_detect_adaptive", cancelled)
    with pytest.raises(SwapCancelled):
        pipe.detect_faces(np.zeros((64, 64, 3), np.uint8))
    with pytest.raises(ValueError, match="uint8 BGR"):
        pipe.detect_page_faces("not an image")


def test_dropped_pipeline_is_released_with_its_thread(tmp_path, monkeypatch):
    import gc
    import threading
    import time
    import weakref

    from visenlo.pipeline import PipelineConfig, VisenloPipeline

    pipe = VisenloPipeline(str(tmp_path / "models"), PipelineConfig(save_swaps=False))
    monkeypatch.setattr(pipe, "_ensure_analysis", lambda: None)
    monkeypatch.setattr(pipe, "_detect_adaptive", lambda image: [])
    pipe.detect_faces(np.zeros((64, 64, 3), np.uint8))
    thread = next(t for t in threading.enumerate() if t.ident == pipe._model_thread)
    alive = weakref.ref(pipe)
    monkeypatch.undo()
    del pipe
    gc.collect()
    assert alive() is None
    deadline = time.time() + 5
    while thread.is_alive() and time.time() < deadline:
        time.sleep(.02)
    assert not thread.is_alive()
