#!/usr/bin/env python3
"""make_mobilenetv2.py - build MobileNetV2 (224x224, 1000 classes) as ONNX.

Same layer structure as torchvision's mobilenet_v2, written node by node with
onnx.helper so no PyTorch is needed. Weights are random (He-initialised), which
is fine for what this model is used for: checking EdgeRT computes exactly what
ONNX Runtime computes, and benchmarking speed. For real ImageNet weights, run
export_torchvision.py on a machine with PyTorch.

Every conv is emitted *unfused* as Conv -> BatchNormalization -> Clip(0, 6),
like a naive export, so EdgeRT's graph passes have real work to do.
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import onnx_to_ert  # noqa: E402

rng = np.random.default_rng(42)
nodes, inits = [], []
counter = [0]


def uid(prefix):
    counter[0] += 1
    return f"{prefix}_{counter[0]}"


def const(name, arr):
    inits.append(numpy_helper.from_array(np.asarray(arr), name))
    return name


def conv_bn(x, cin, cout, k, stride, group=1, relu6=True):
    name = uid("conv")
    fan_in = cin // group * k * k
    w = (rng.standard_normal((cout, cin // group, k, k)) * np.sqrt(2.0 / fan_in)).astype(np.float32)
    nodes.append(helper.make_node("Conv", [x, const(name + ".w", w)], [name], kernel_shape=[k, k],
                                  strides=[stride, stride], pads=[k // 2] * 4, group=group, name=name))
    bn = name + ".bn"
    stats = [rng.uniform(0.5, 1.5, cout), rng.normal(0, 0.1, cout),
             rng.normal(0, 0.1, cout), rng.uniform(0.5, 1.5, cout)]
    ins = [const(f"{bn}.{s}", v.astype(np.float32)) for s, v in zip(["gamma", "beta", "mean", "var"], stats)]
    nodes.append(helper.make_node("BatchNormalization", [name] + ins, [bn], epsilon=1e-5, name=bn))
    if not relu6:
        return bn
    out = bn + ".relu6"
    nodes.append(helper.make_node("Clip", [bn, "clip_min", "clip_max"], [out], name=out))
    return out


def build():
    const("clip_min", np.array(0.0, np.float32))
    const("clip_max", np.array(6.0, np.float32))
    x = conv_bn("input", 3, 32, 3, 2)
    cin = 32
    for t, c, n, s in [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2),
                       (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]:
        for i in range(n):
            stride = s if i == 0 else 1
            hidden = cin * t
            h = conv_bn(x, cin, hidden, 1, 1) if t != 1 else x            # expand
            h = conv_bn(h, hidden, hidden, 3, stride, group=hidden)       # depthwise
            h = conv_bn(h, hidden, c, 1, 1, relu6=False)                  # project (linear)
            if stride == 1 and cin == c:                                   # residual
                out = uid("add")
                nodes.append(helper.make_node("Add", [x, h], [out], name=out))
                h = out
            x, cin = h, c
    x = conv_bn(x, cin, 1280, 1, 1)
    nodes.append(helper.make_node("GlobalAveragePool", [x], ["pool"], name="pool"))
    nodes.append(helper.make_node("Flatten", ["pool"], ["flat"], axis=1, name="flatten"))
    w = (rng.standard_normal((1000, 1280)) * np.sqrt(1.0 / 1280)).astype(np.float32)
    nodes.append(helper.make_node("Gemm", ["flat", const("fc.w", w), const("fc.b", np.zeros(1000, np.float32))],
                                  ["logits"], transB=1, name="fc"))
    graph = helper.make_graph(nodes, "mobilenetv2",
                              [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
                              [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1000])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    models = os.path.join(HERE, "..", "models")
    os.makedirs(models, exist_ok=True)
    onnx_path = os.path.join(models, "mobilenetv2.onnx")
    ert_path = os.path.join(models, "mobilenetv2.ert")
    onnx.save(build(), onnx_path)
    print(f"wrote {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.1f} MB)")
    onnx_to_ert.convert(onnx_path, ert_path)
    onnx_to_ert.write_test_vectors(onnx_path, ert_path)
