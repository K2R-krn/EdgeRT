#!/usr/bin/env python3
"""onnx_to_ert.py - convert an ONNX model into EdgeRT's .ert format.

The converter is intentionally "dumb": it copies ONNX operators and their
attributes 1:1 and resolves shapes. All optimisation (batch-norm folding,
activation fusion, memory planning, quantisation) happens in C++ - that is
the point of the project.

Usage:
  python3 converter/onnx_to_ert.py model.onnx model.ert [--test-vectors]

--test-vectors also writes <model>.input.bin and <model>.expected.bin: a
random input and ONNX Runtime's output for it, which the C++ tests and
edgert_run --expect compare against.
"""
import argparse
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ert_format as ert  # noqa: E402

A = onnx.AttributeProto


def _shape(type_proto):
    dims = []
    for d in type_proto.tensor_type.shape.dim:
        # Symbolic dims (e.g. "batch") become 1: EdgeRT plans memory for a fixed shape.
        dims.append(d.dim_value if d.HasField("dim_value") else 1)
    return dims


def _attr(a):
    if a.type == A.INT:
        return int(a.i)
    if a.type == A.FLOAT:
        return float(a.f)
    if a.type == A.INTS:
        return [int(x) for x in a.ints]
    if a.type == A.FLOATS:
        return [float(x) for x in a.floats]
    if a.type == A.STRING:
        return a.s.decode()
    raise ValueError(f"unsupported attribute type {a.type} for '{a.name}'")


def convert(onnx_path, ert_path):
    model = shape_inference.infer_shapes(onnx.load(onnx_path))
    gr = model.graph
    g = ert.Graph()

    for init in gr.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        g.add_value(ert.Value(init.name, data=arr))

    infos = {vi.name: vi for vi in list(gr.value_info) + list(gr.input) + list(gr.output)}

    def value_for(name):
        if not g.has(name):
            vi = infos.get(name)
            shape = _shape(vi.type) if vi is not None else []
            g.add_value(ert.Value(name, "float32", shape))
        return g.index(name)

    for inp in gr.input:
        if not g.has(inp.name):  # older exporters list initializers as inputs too
            g.inputs.append(value_for(inp.name))

    for i, node in enumerate(gr.node):
        if node.op_type == "Constant":
            arr = numpy_helper.to_array(node.attribute[0].t)
            g.add_value(ert.Value(node.output[0], data=arr))
            continue
        ins = [value_for(x) if x else -1 for x in node.input]
        outs = [value_for(x) for x in node.output]
        attrs = {a.name: _attr(a) for a in node.attribute}
        g.nodes.append(ert.Node(node.op_type, node.name or f"{node.op_type}_{i}", ins, outs, attrs))

    g.outputs = [g.index(o.name) for o in gr.output]
    ert.save(g, ert_path)
    n_const = sum(v.data is not None for v in g.values)
    print(f"wrote {ert_path}: {len(g.nodes)} nodes, {n_const} constants, "
          f"{os.path.getsize(ert_path) / 1e6:.2f} MB")
    return g


def write_test_vectors(onnx_path, ert_path, seed=0, x=None):
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    if x is None:
        x = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    y = sess.run(None, {inp.name: x})[0].astype(np.float32)
    base = os.path.splitext(ert_path)[0]
    x.tofile(base + ".input.bin")
    y.tofile(base + ".expected.bin")
    print(f"wrote test vectors: input {list(x.shape)}, output {list(y.shape)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("ert")
    ap.add_argument("--test-vectors", action="store_true")
    args = ap.parse_args()
    convert(args.onnx, args.ert)
    if args.test_vectors:
        write_test_vectors(args.onnx, args.ert)
