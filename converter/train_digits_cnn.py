#!/usr/bin/env python3
"""train_digits_cnn.py - train a tiny CNN on scikit-learn's 8x8 digits, export to ONNX.

This is EdgeRT's "hello world" model: small enough to debug by hand, but a
real trained network with a real accuracy number, so we can measure exactly
how much accuracy int8 quantisation costs.

The dataset ships inside scikit-learn (1797 images, no download), and the
network is trained with plain numpy so the project needs no PyTorch.

  image [1,1,8,8]
   -> Conv 3x3 (8)  -> ReLU -> MaxPool 2x2      [1,8,4,4]
   -> Conv 3x3 (16) -> ReLU -> MaxPool 2x2      [1,16,2,2]
   -> Flatten -> Gemm (32) -> ReLU -> Gemm (10) logits

Writes into models/: digits_cnn.onnx, digits_cnn.ert (+ test vectors), and
digits_test_images.bin / digits_test_labels.bin for edgert_run --eval.
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")
sys.path.insert(0, HERE)
import onnx_to_ert  # noqa: E402

rng = np.random.default_rng(0)


# ----------------------------------------------------------------- layers
def im2col3x3(x):
    """[N,C,H,W] -> [N*H*W, C*9] patches for a 3x3, stride 1, pad 1 conv."""
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))  # N,C,H,W,3,3
    return win.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, c * 9)


def conv_fwd(x, W, b):
    n, _, h, w = x.shape
    cols = im2col3x3(x)
    out = cols @ W.reshape(W.shape[0], -1).T + b
    return out.reshape(n, h, w, -1).transpose(0, 3, 1, 2), cols


def conv_bwd(dout, cols, x_shape, W):
    n, c, h, w = x_shape
    d2 = dout.transpose(0, 2, 3, 1).reshape(-1, W.shape[0])
    dW = (d2.T @ cols).reshape(W.shape)
    db = d2.sum(0)
    dcols = (d2 @ W.reshape(W.shape[0], -1)).reshape(n, h, w, c, 3, 3)
    dxp = np.zeros((n, c, h + 2, w + 2), dtype=np.float32)
    for kh in range(3):
        for kw in range(3):
            dxp[:, :, kh:kh + h, kw:kw + w] += dcols[..., kh, kw].transpose(0, 3, 1, 2)
    return dxp[:, :, 1:-1, 1:-1], dW, db


def pool_fwd(x):
    n, c, h, w = x.shape
    r = x.reshape(n, c, h // 2, 2, w // 2, 2)
    out = r.max(axis=(3, 5))
    mask = r == out[:, :, :, None, :, None]
    return out, mask


def pool_bwd(dout, mask):
    d = mask * dout[:, :, :, None, :, None]
    n, c, h2, _, w2, _ = d.shape
    return d.reshape(n, c, h2 * 2, w2 * 2)


# ----------------------------------------------------------------- model
def he(shape, fan_in):
    return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)


P = {
    "W1": he((8, 1, 3, 3), 9), "b1": np.zeros(8, np.float32),
    "W2": he((16, 8, 3, 3), 72), "b2": np.zeros(16, np.float32),
    "W3": he((32, 64), 64), "b3": np.zeros(32, np.float32),
    "W4": he((10, 32), 32), "b4": np.zeros(10, np.float32),
}


def forward(x, cache=None):
    a1, c1 = conv_fwd(x, P["W1"], P["b1"])
    r1 = np.maximum(a1, 0)
    p1, m1 = pool_fwd(r1)
    a2, c2 = conv_fwd(p1, P["W2"], P["b2"])
    r2 = np.maximum(a2, 0)
    p2, m2 = pool_fwd(r2)
    f = p2.reshape(len(x), -1)
    h = f @ P["W3"].T + P["b3"]
    hr = np.maximum(h, 0)
    logits = hr @ P["W4"].T + P["b4"]
    if cache is not None:
        cache.update(locals())
    return logits


def train_step(x, y, lr, state, t):
    c = {}
    logits = forward(x, c)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-9).mean()
    d = p
    d[np.arange(len(y)), y] -= 1
    d /= len(y)
    g = {"W4": d.T @ c["hr"], "b4": d.sum(0)}
    dh = (d @ P["W4"]) * (c["h"] > 0)
    g["W3"], g["b3"] = dh.T @ c["f"], dh.sum(0)
    dp2 = (dh @ P["W3"]).reshape(c["p2"].shape)
    da2 = pool_bwd(dp2, c["m2"]) * (c["a2"] > 0)
    dp1, g["W2"], g["b2"] = conv_bwd(da2, c["c2"], c["p1"].shape, P["W2"])
    da1 = pool_bwd(dp1, c["m1"]) * (c["a1"] > 0)
    _, g["W1"], g["b1"] = conv_bwd(da1, c["c1"], x.shape, P["W1"])
    for k in P:  # Adam
        m, v = state.setdefault(k, (np.zeros_like(P[k]), np.zeros_like(P[k])))
        m = 0.9 * m + 0.1 * g[k]
        v = 0.999 * v + 0.001 * g[k] ** 2
        state[k] = (m, v)
        P[k] -= (lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)).astype(np.float32)
    return loss


# ----------------------------------------------------------------- export
def export_onnx(path):
    init = [numpy_helper.from_array(P[k], k) for k in P]
    nodes = [
        helper.make_node("Conv", ["image", "W1", "b1"], ["a1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["a1"], ["r1"]),
        helper.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Conv", ["p1", "W2", "b2"], ["a2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["a2"], ["r2"]),
        helper.make_node("MaxPool", ["r2"], ["p2"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["p2"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "W3", "b3"], ["h"], transB=1),
        helper.make_node("Relu", ["h"], ["hr"]),
        helper.make_node("Gemm", ["hr", "W4", "b4"], ["logits"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "digits_cnn",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 8, 8])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 10])], init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    os.makedirs(MODELS, exist_ok=True)
    digits = load_digits()
    X = (digits.images / 16.0).astype(np.float32)[:, None]  # [N,1,8,8] in [0,1]
    y = digits.target.astype(np.int64)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

    state, t = {}, 0
    for epoch in range(30):
        order = rng.permutation(len(Xtr))
        for i in range(0, len(order), 64):
            t += 1
            idx = order[i:i + 64]
            loss = train_step(Xtr[idx], ytr[idx], 3e-3, state, t)
        if epoch % 5 == 4:
            acc = (forward(Xte).argmax(1) == yte).mean()
            print(f"epoch {epoch + 1:2d}  loss {loss:.3f}  test acc {acc * 100:.1f}%")

    onnx_path = os.path.join(MODELS, "digits_cnn.onnx")
    ert_path = os.path.join(MODELS, "digits_cnn.ert")
    export_onnx(onnx_path)
    onnx_to_ert.convert(onnx_path, ert_path)
    onnx_to_ert.write_test_vectors(onnx_path, ert_path, x=Xte[:1].copy())
    Xte.astype(np.float32).tofile(os.path.join(MODELS, "digits_test_images.bin"))
    # Calibration images for int8 quantisation come from the *training* split,
    # so the reported int8 accuracy is measured on images the quantiser never saw.
    Xtr[:100].astype(np.float32).tofile(os.path.join(MODELS, "digits_calib_images.bin"))
    yte.astype(np.int32).tofile(os.path.join(MODELS, "digits_test_labels.bin"))
    print(f"wrote {len(Xte)} test images for evaluation")


if __name__ == "__main__":
    main()
