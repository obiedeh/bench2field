"""Tests for ``tools/make_tiny_model.py``, the bring-up ONNX model writer.

The tool builds a small conv net (3x3 Conv+ReLU layers and a global average
pool) with fixed random weights. Bring-up runs depend on three properties:
the graph passes the ONNX checker, the weights are the same on every call
(seeded generator), and the input and output shapes follow the arguments.
These tests check those properties, the script entry point that writes the
file, and, when ``onnxruntime`` is installed, that the model runs and gives a
non-negative output of the declared shape. The module needs ``onnx`` (the
``tools`` extra), so the file is skipped without it, as the other ONNX tests
are. Small spatial sizes keep every test well under a second.
"""

import runpy
import sys
from pathlib import Path

import pytest

onnx = pytest.importorskip("onnx")

import numpy as np  # noqa: E402
from onnx import numpy_helper  # noqa: E402

TOOL = Path(__file__).parents[1] / "tools" / "make_tiny_model.py"
build = runpy.run_path(str(TOOL))["build"]


def _dims(value_info) -> list[int]:
    return [d.dim_value for d in value_info.type.tensor_type.shape.dim]


def _weights(model) -> dict[str, np.ndarray]:
    return {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}


def test_default_model_shapes_and_structure():
    model = build()

    onnx.checker.check_model(model)
    assert model.graph.name == "tiny_conv"
    assert model.ir_version == 8
    assert [(o.domain, o.version) for o in model.opset_import] == [("", 17)]
    assert [i.name for i in model.graph.input] == ["x"]
    assert [o.name for o in model.graph.output] == ["y"]
    assert _dims(model.graph.input[0]) == [1, 3, 224, 224]
    assert _dims(model.graph.output[0]) == [1, 32, 1, 1]
    ops = [n.op_type for n in model.graph.node]
    assert ops == ["Conv", "Relu"] * 4 + ["GlobalAveragePool"]


def test_weight_shapes_chain_channels():
    channels = (4, 8, 2)
    weights = _weights(build(channels=channels, size=16))

    c_in = 3
    for i, c_out in enumerate(channels):
        assert weights[f"w{i}"].shape == (c_out, c_in, 3, 3)
        assert weights[f"w{i}"].dtype == np.float32
        assert weights[f"b{i}"].shape == (c_out,)
        assert not weights[f"b{i}"].any()
        c_in = c_out
    assert len(weights) == 2 * len(channels)


def test_conv_nodes_keep_spatial_size():
    model = build(channels=(4, 4), size=8)

    for node in model.graph.node:
        if node.op_type == "Conv":
            pads = next(a for a in node.attribute if a.name == "pads")
            assert list(pads.ints) == [1, 1, 1, 1]


def test_custom_size_and_channels_set_io_shapes():
    model = build(channels=(5, 7), size=32)

    assert _dims(model.graph.input[0]) == [1, 3, 32, 32]
    assert _dims(model.graph.output[0]) == [1, 7, 1, 1]


def test_weights_are_deterministic():
    first = _weights(build(channels=(4, 8), size=16))
    second = _weights(build(channels=(4, 8), size=16))

    assert first.keys() == second.keys()
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    assert build().SerializeToString() == build().SerializeToString()


def test_weights_are_small_and_non_trivial():
    w0 = _weights(build())["w0"]

    assert 0.0 < float(np.abs(w0).max()) < 0.5
    assert float(w0.std()) == pytest.approx(0.05, rel=0.2)


def test_script_writes_loadable_model(tmp_path, monkeypatch, capsys):
    out = tmp_path / "tiny_conv.onnx"
    monkeypatch.setattr(sys, "argv", [str(TOOL), str(out)])

    runpy.run_path(str(TOOL), run_name="__main__")

    assert capsys.readouterr().out.strip() == f"wrote {out}"
    loaded = onnx.load(str(out))
    onnx.checker.check_model(loaded)
    assert loaded.SerializeToString() == build().SerializeToString()


def test_model_runs_in_onnxruntime():
    ort = pytest.importorskip("onnxruntime")
    model = build(channels=(4, 6), size=16)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    x = np.random.default_rng(1).standard_normal((1, 3, 16, 16)).astype(np.float32)

    (y,) = session.run(None, {"x": x})

    assert y.shape == (1, 6, 1, 1)
    assert y.dtype == np.float32
    assert (y >= 0).all()  # ReLU before the average pool
    (y_again,) = session.run(None, {"x": x})
    np.testing.assert_array_equal(y, y_again)
