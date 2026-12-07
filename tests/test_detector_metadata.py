"""Correct the known dynamic detector export without touching model data."""

import onnx
import pytest
from onnx import TensorProto, helper

from visenlo.runtime import dynamic_detector_model


def _detector_model():
    shapes = [(rows, features) for features in (1, 4, 10) for rows in (12800, 3200, 800)]
    outputs = [helper.make_tensor_value_info(str(index), TensorProto.FLOAT, [rows, features])
               for index, (rows, features) in enumerate(shapes)]
    graph = helper.make_graph(
        [], "detector metadata fixture",
        [helper.make_tensor_value_info("input.1", TensorProto.FLOAT, [1, 3, "height", "width"])],
        outputs,
        [helper.make_tensor("retained_weight", TensorProto.FLOAT, [2], [0.25, -0.75])],
    )
    return helper.make_model(graph)


def test_dynamic_detector_changes_only_output_row_metadata_and_preserves_file(tmp_path):
    model = _detector_model()
    original = model.SerializeToString()
    path = tmp_path / "det_10g.onnx"
    path.write_bytes(original)

    corrected = onnx.load_model_from_string(dynamic_detector_model(path))
    assert path.read_bytes() == original
    for before, after in zip(model.graph.output, corrected.graph.output):
        before_shape = before.type.tensor_type.shape.dim
        after_shape = after.type.tensor_type.shape.dim
        assert after_shape[0].HasField("dim_param")
        assert not after_shape[0].HasField("dim_value")
        assert after_shape[1] == before_shape[1]
        # Restoring only the row annotations must recreate the entire model,
        # including weights, graph topology, inputs and all other metadata.
        after_shape[0].CopyFrom(before_shape[0])
    assert corrected == model


@pytest.mark.parametrize("layout", ["fixed_input", "other_feature_size", "other_row_count", "already_dynamic"])
def test_unrecognized_detector_metadata_passes_through_unchanged(tmp_path, layout):
    model = _detector_model()
    if layout == "fixed_input":
        for dim in model.graph.input[0].type.tensor_type.shape.dim[2:]:
            dim.dim_value = 640
    elif layout == "other_feature_size":
        model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 2
    elif layout == "other_row_count":
        model.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 51200
    else:
        model.graph.output[0].type.tensor_type.shape.dim[0].dim_param = "anchors"
    original = model.SerializeToString()
    path = tmp_path / "det_10g.onnx"
    path.write_bytes(original)

    assert dynamic_detector_model(path) == original
    assert path.read_bytes() == original
