#!/usr/bin/env python3
"""compare_onnxruntime.py - EdgeRT (fp32 and int8) vs ONNX Runtime, same machine, same threads.

  python3 bench/compare_onnxruntime.py --edgert build/edgert_run --threads 1 4

Prints a Markdown table you can paste into the README. ONNX Runtime runs with
all graph optimisations enabled (it also fuses Conv+BN+ReLU), so this is a
fair comparison against a production runtime.
"""
import argparse
import os
import re
import statistics
import subprocess
import time

import numpy as np
import onnxruntime as ort

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODELS = os.path.join(ROOT, "models")


def ort_latency(onnx_path, threads, iters):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    x = np.random.default_rng(0).standard_normal([d if isinstance(d, int) else 1 for d in inp.shape]).astype(np.float32)
    for _ in range(3):
        sess.run(None, {inp.name: x})
    ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        ms.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ms)


def edgert_latency(exe, ert_path, threads, iters):
    out = subprocess.run([exe, ert_path, "--bench", str(iters), "--threads", str(threads)],
                         capture_output=True, text=True, check=True).stdout
    return float(re.search(r"median ([\d.]+) ms", out).group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edgert", default=os.path.join(ROOT, "build", "edgert_run"))
    ap.add_argument("--threads", type=int, nargs="+", default=[1])
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()

    rows = []
    for name, calib in [("digits_cnn", ["--calib", f"{MODELS}/digits_calib_images.bin", "--calib-count", "100"]),
                        ("mobilenetv2", [])]:
        onnx_path, ert = f"{MODELS}/{name}.onnx", f"{MODELS}/{name}.ert"
        if not os.path.exists(ert):
            continue
        int8 = f"{MODELS}/{name}_int8.ert"
        if not os.path.exists(int8):
            subprocess.run([args.edgert, ert, "--quantize", int8] + calib, check=True, capture_output=True)
        for t in args.threads:
            o = ort_latency(onnx_path, t, args.iters)
            f = edgert_latency(args.edgert, ert, t, args.iters)
            q = edgert_latency(args.edgert, int8, t, args.iters)
            rows.append((name, t, o, f, q))

    print("| model | threads | ONNX Runtime fp32 | EdgeRT fp32 | EdgeRT int8 |")
    print("|---|---|---|---|---|")
    for name, t, o, f, q in rows:
        print(f"| {name} | {t} | {o:.3f} ms | {f:.3f} ms ({o / f:.2f}x) | {q:.3f} ms ({o / q:.2f}x) |")
    print("\n(x) = speed relative to ONNX Runtime; >1 means EdgeRT is faster.")


if __name__ == "__main__":
    main()
