"""Проверки сервиса: совпадение с onnxruntime, контракт OIP, отсутствие 500 на мусорном входе.

Перед запуском: python scripts/convert.py build/mnist-12.onnx build/model.safetensors
"""
import json
import os
import random

os.environ.setdefault("MODEL_PATH", "build/model.safetensors")
os.environ.setdefault("MODEL_NAME", "mnist")
os.environ.setdefault("APP_VERSION", "test")

import numpy as np                 # noqa: E402  только для тестов, в образ не попадает
import onnxruntime as ort          # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app, model_loaded  # noqa: E402

assert model_loaded.wait(10), "модель не загрузилась за 10 с"
client = TestClient(app)
URL = "/v2/models/mnist/infer"


def body(data, shape=(1, 1, 28, 28), **extra):
    t = {"name": "Input3", "datatype": "FP32", "shape": list(shape), "data": data}
    return {"inputs": [t], **extra}


def test_matches_onnxruntime():
    sess = ort.InferenceSession("build/mnist-12.onnx")
    x = (np.random.default_rng(1).random((3, 1, 28, 28)) * 255).astype("float32")
    r = client.post(URL, json=body(x.tolist(), shape=x.shape, id="req-1"))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["id"] == "req-1" and out["outputs"][0]["shape"] == [3, 10]
    got = np.array(out["outputs"][0]["data"]).reshape(3, 10)
    ref = np.concatenate([sess.run(None, {"Input3": x[i:i + 1]})[0] for i in range(3)])
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-3), "логиты расходятся с onnxruntime"


def test_metadata_and_health():
    assert client.get("/v2/health/live").json() == {"live": True}
    assert client.get("/v2/health/ready").json() == {"ready": True}
    meta = client.get("/v2/models/mnist").json()
    assert meta["inputs"][0] == {"name": "Input3", "datatype": "FP32", "shape": [-1, 1, 28, 28]}
    assert client.get("/v2/models/mnist/versions/12/ready").json()["ready"] is True
    assert client.get("/v2/models/other").status_code == 404


def test_bad_inputs_are_400():
    ok = [0.0] * 784
    cases = [
        b"not json", b"[1,2]", b"{}", b"9" * 5000, b"[" * 100000,
        json.dumps(body(ok, shape=(1, 1, 28, 27))).encode(),
        json.dumps(body(ok[:-1])).encode(),
        json.dumps(body(["a"] * 784)).encode(),
        json.dumps(body([10 ** 400] + ok[1:])).encode(),
        json.dumps(body(ok, shape=(65, 1, 28, 28))).encode(),
        json.dumps({"inputs": [{**body(ok)["inputs"][0], "datatype": "INT8"}]}).encode(),
        json.dumps(body(ok, outputs=[{"name": "nope"}])).encode(),
        b'{"inputs":[{"name":"Input3","datatype":"FP32","shape":[1,1,28,28],"data":[NaN' + b",0" * 783 + b"]}]}",
    ]
    for raw in cases:
        r = client.post(URL, content=raw, headers={"content-type": "application/json"})
        assert r.status_code == 400, (raw[:60], r.status_code, r.text)
        assert "error" in r.json()


def test_random_fuzz_never_500():
    rng = random.Random(0)
    values = [0, -1, 1e38, -3.4e38, 255.5, 1e-45, True, None, "x", [], {}, 2 ** 70]
    for _ in range(300):
        n = rng.choice([1, 1, 2, 0, -1, 100])
        shape = [n, 1, 28, 28] if rng.random() < 0.8 else [rng.randint(-5, 30) for _ in range(rng.randint(0, 5))]
        size = max(n, 0) * 784 if rng.random() < 0.8 else rng.randint(0, 2000)
        data = [rng.choice(values) if rng.random() < 0.01 else rng.uniform(-1e3, 1e3) for _ in range(size)]
        r = client.post(URL, json=body(data, shape=shape))
        assert r.status_code in (200, 400), (shape, r.status_code, r.text)
        if r.status_code == 200:
            assert all(np.isfinite(r.json()["outputs"][0]["data"]))
