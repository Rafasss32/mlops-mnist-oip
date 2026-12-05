"""Скачивает mnist-12.onnx с Hugging Face и сохраняет веса в safetensors.

Запускается только на этапе сборки образа (builder): здесь нужны onnx и numpy,
в итоговый образ они не попадают.
"""
import os
import sys
import urllib.request

import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

MODEL_URL = "https://huggingface.co/onnxmodelzoo/mnist-12/resolve/main/mnist-12.onnx"


def main(onnx_path: str, out_path: str) -> None:
    for p in (onnx_path, out_path):
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, onnx_path)
    graph = onnx.load(onnx_path).graph
    w = {t.name: numpy_helper.to_array(t).astype("float32") for t in graph.initializer}
    tensors = {
        "conv1.weight": w["Parameter5"],                    # [8, 1, 5, 5]
        "conv1.bias": w["Parameter6"].reshape(8),
        "conv2.weight": w["Parameter87"],                   # [16, 8, 5, 5]
        "conv2.bias": w["Parameter88"].reshape(16),
        "fc.weight": w["Parameter193"].reshape(256, 10),    # как Reshape в графе
        "fc.bias": w["Parameter194"].reshape(10),
    }
    save_file({k: v.copy() for k, v in tensors.items()}, out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
