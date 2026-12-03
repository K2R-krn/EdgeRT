#!/usr/bin/env python3
"""export_torchvision.py - export a *pretrained* torchvision model to ONNX + .ert.

Run this on your own machine (it needs PyTorch + internet for the weights):

  pip install torch torchvision onnx onnxruntime
  python3 converter/export_torchvision.py mobilenet_v2

do_constant_folding=False keeps BatchNormalization nodes in the graph, so
EdgeRT's own batch-norm folding pass is what removes them.
"""
import os
import sys

import torch
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import onnx_to_ert  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "mobilenet_v2"
model = getattr(torchvision.models, name)(weights="DEFAULT").eval()
models = os.path.join(HERE, "..", "models")
os.makedirs(models, exist_ok=True)
onnx_path = os.path.join(models, f"{name}_pretrained.onnx")
torch.onnx.export(model, torch.randn(1, 3, 224, 224), onnx_path, opset_version=13,
                  input_names=["input"], output_names=["logits"], do_constant_folding=False,
                  training=torch.onnx.TrainingMode.PRESERVE, dynamo=False)
ert_path = onnx_path.replace(".onnx", ".ert")
onnx_to_ert.convert(onnx_path, ert_path)
onnx_to_ert.write_test_vectors(onnx_path, ert_path)
