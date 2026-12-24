"""REST-сервис по Open Inference Protocol (KServe V2) для модели mnist-12."""
import json
import logging
import math
import os
import socket
import threading
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from app.model import Mnist12

MODEL_NAME = os.environ["MODEL_NAME"]
MODEL_PATH = os.environ["MODEL_PATH"]
APP_VERSION = os.environ["APP_VERSION"]
MODEL_VERSION = "12"
INPUT_NAME = "Input3"
OUTPUT_NAME = "Plus214_Output_0"
LABEL_NAME = "label"
# База признаков (Redis): сдвиг логита каждого класса, ключи feature:bias:0..9. Без DB_HOST база не нужна.
DB_HOST = os.environ.get("DB_HOST")
DB_PORT = int(os.environ.get("DB_PORT", "6379"))
DB_PASSWORD = os.environ.get("DB_PASSWORD")
BIAS_KEYS = [f"feature:bias:{c}" for c in range(10)]
INPUT_SHAPE = [-1, 1, 28, 28]
MAX_BATCH = 64
FP32_MAX = 3.4028234663852886e38

log = logging.getLogger("uvicorn.error")
model: Mnist12 | None = None
model_loaded = threading.Event()


def _load_model() -> None:
    """Ждёт файл модели (его кладёт Job на PVC), загружает его; при ошибке загрузки процесс падает."""
    global model
    while not os.path.exists(MODEL_PATH):
        log.warning("model file %s not found yet, waiting", MODEL_PATH)
        time.sleep(5)
    try:
        model = Mnist12(MODEL_PATH)
    except Exception:
        log.exception("failed to load model from %s", MODEL_PATH)
        os._exit(1)
    model_loaded.set()
    log.info("model %s loaded from %s", MODEL_NAME, MODEL_PATH)


threading.Thread(target=_load_model, daemon=True).start()
app = FastAPI(title="mnist-12 Open Inference Protocol")


class BadRequest(Exception):
    pass


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


@app.exception_handler(HTTPException)
async def http_error(_, exc: HTTPException):
    return error(exc.status_code, str(exc.detail))


@app.exception_handler(Exception)
async def unexpected_error(_, exc: Exception):
    return error(500, f"internal error: {type(exc).__name__}")


def model_metadata() -> dict:
    return {
        "name": MODEL_NAME,
        "versions": [MODEL_VERSION],
        "platform": "python-pure",
        "inputs": [{"name": INPUT_NAME, "datatype": "FP32", "shape": INPUT_SHAPE}],
        "outputs": [{"name": OUTPUT_NAME, "datatype": "FP32", "shape": [-1, 10]},
                    {"name": LABEL_NAME, "datatype": "INT64", "shape": [-1]}],
        "parameters": {"app_version": APP_VERSION},
    }


def check_model(name: str, version: str | None) -> JSONResponse | None:
    if not model_loaded.is_set():
        return error(503, "model is loading")
    if name != MODEL_NAME:
        return error(404, f"unknown model '{name}'")
    if version is not None and version != MODEL_VERSION:
        return error(404, f"unknown version '{version}' of model '{name}'")
    return None


@app.get("/v2/health/live")
def live():
    return {"live": True}


@app.get("/v2/health/ready")
def ready():
    if not model_loaded.is_set():
        return JSONResponse(status_code=503, content={"ready": False})
    if DB_HOST:   # без базы признаков inference отвечает 503, поэтому реплика не Ready
        try:
            _class_bias()
        except DbError as e:
            return JSONResponse(status_code=503, content={"ready": False, "error": str(e)})
    return {"ready": True}


@app.get("/v2")
def server_metadata():
    return {"name": "mnist-oip", "version": APP_VERSION, "extensions": []}


@app.get("/v2/models/{name}")
@app.get("/v2/models/{name}/versions/{version}")
def get_model(name: str, version: str | None = None):
    return check_model(name, version) or model_metadata()


@app.get("/v2/models/{name}/ready")
@app.get("/v2/models/{name}/versions/{version}/ready")
def model_ready(name: str, version: str | None = None):
    return check_model(name, version) or {"name": name, "ready": True}


def _flatten(data) -> list:
    """Данные тензора можно прислать плоским списком или вложенными списками по форме."""
    if not isinstance(data, list):
        raise BadRequest("'data' must be a list")
    flat, stack = [], [iter(data)]
    while stack:
        for item in stack[-1]:
            if isinstance(item, list):
                stack.append(iter(item))
                break
            flat.append(item)
        else:
            stack.pop()
    return flat


def _parse_input(body) -> tuple[int, list[float]]:
    if not isinstance(body, dict):
        raise BadRequest("request body must be a JSON object")
    inputs = body.get("inputs")
    if not isinstance(inputs, list) or len(inputs) != 1:
        raise BadRequest(f"'inputs' must be a list with one tensor '{INPUT_NAME}'")
    t = inputs[0]
    if not isinstance(t, dict):
        raise BadRequest("input tensor must be a JSON object")
    if t.get("name") != INPUT_NAME:
        raise BadRequest(f"unknown input '{t.get('name')}', expected '{INPUT_NAME}'")
    if t.get("datatype") != "FP32":
        raise BadRequest(f"datatype must be FP32, got '{t.get('datatype')}'")
    params = t.get("parameters")
    if isinstance(params, dict) and "binary_data_size" in params:
        raise BadRequest("binary tensor data is not supported")
    shape = t.get("shape")
    if (not isinstance(shape, list) or len(shape) != 4
            or not all(isinstance(d, int) and not isinstance(d, bool) for d in shape)):
        raise BadRequest("shape must be a list of 4 integers [N, 1, 28, 28]")
    n = shape[0]
    if shape[1:] != INPUT_SHAPE[1:] or not 1 <= n <= MAX_BATCH:
        raise BadRequest(f"shape must be [N, 1, 28, 28] with 1 <= N <= {MAX_BATCH}, got {shape}")
    data = _flatten(t.get("data"))
    if len(data) != n * Mnist12.INPUT_SIZE:
        raise BadRequest(f"'data' has {len(data)} values, shape {shape} needs {n * Mnist12.INPUT_SIZE}")
    pixels = []
    for v in data:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise BadRequest("'data' must contain only numbers")
        if abs(v) > FP32_MAX or not math.isfinite(v):   # abs сначала: огромный int не влезет во float
            raise BadRequest("'data' values must be finite FP32 numbers")
        pixels.append(min(max(float(v), 0.0), 255.0))   # пиксели модели - 0..255
    return n, pixels


def _requested_outputs(body: dict) -> None:
    outs = body.get("outputs")
    if outs is None:
        return
    if not isinstance(outs, list) or not all(isinstance(o, dict) for o in outs):
        raise BadRequest("'outputs' must be a list of objects")
    for o in outs:
        if o.get("name") not in (OUTPUT_NAME, LABEL_NAME):
            raise BadRequest(f"unknown output '{o.get('name')}', expected '{OUTPUT_NAME}' or '{LABEL_NAME}'")
        p = o.get("parameters")
        if isinstance(p, dict) and p.get("binary_data"):
            raise BadRequest("binary tensor data is not supported")


class DbError(Exception):
    pass


def _resp_cmd(*args: str) -> bytes:
    out = [f"*{len(args)}\r\n".encode()]
    for a in args:
        b = a.encode()
        out.append(b"$%d\r\n%s\r\n" % (len(b), b))
    return b"".join(out)


def _read_reply(f):
    line = f.readline().rstrip(b"\r\n")
    if not line:
        raise DbError("connection closed by feature db")
    kind, rest = line[:1], line[1:]
    if kind == b"-":
        raise DbError(rest.decode())
    if kind in (b"+", b":"):
        return rest.decode()
    if kind == b"$":
        size = int(rest)
        return None if size < 0 else f.read(size + 2)[:-2].decode()
    if kind == b"*":
        return [_read_reply(f) for _ in range(int(rest))]
    raise DbError(f"unexpected reply from feature db: {line!r}")


def _class_bias() -> list[float]:
    """Читает сдвиги классов из Redis (протокол RESP напрямую: в образе нет клиента БД)."""
    try:
        with socket.create_connection((DB_HOST, DB_PORT), timeout=3) as sock:
            f = sock.makefile("rb")
            if DB_PASSWORD:
                sock.sendall(_resp_cmd("AUTH", DB_PASSWORD))
                _read_reply(f)
            sock.sendall(_resp_cmd("MGET", *BIAS_KEYS))
            values = _read_reply(f)
    except OSError as e:
        raise DbError(f"feature db {DB_HOST}:{DB_PORT} unavailable: {e}") from e
    missing = [k for k, v in zip(BIAS_KEYS, values) if v is None]
    if missing:
        raise DbError(f"feature db has no keys {missing}")
    try:
        return [float(v) for v in values]
    except ValueError as e:
        raise DbError(f"feature db value is not a number: {e}") from e


def _predict(n: int, pixels: list[float]) -> tuple[list[float], list[int]]:
    size = Mnist12.INPUT_SIZE
    bias = _class_bias() if DB_HOST else [0.0] * 10
    logits, labels = [], []
    for i in range(n):
        row = [x + b for x, b in zip(model.predict_one(pixels[i * size:(i + 1) * size]), bias)]
        logits.extend(row)
        labels.append(max(range(10), key=row.__getitem__))
    return logits, labels


@app.post("/v2/models/{name}/infer")
@app.post("/v2/models/{name}/versions/{version}/infer")
async def infer(name: str, request: Request, version: str | None = None):
    if (resp := check_model(name, version)) is not None:
        return resp
    try:
        body = json.loads(await request.body())
    except (ValueError, RecursionError):
        return error(400, "request body must be valid JSON")
    try:
        n, pixels = _parse_input(body)
        _requested_outputs(body)
        req_id = body.get("id")
        if req_id is not None and not isinstance(req_id, str):
            raise BadRequest("'id' must be a string")
    except BadRequest as e:
        return error(400, str(e))

    try:
        logits, labels = await run_in_threadpool(_predict, n, pixels)
    except DbError as e:
        return error(503, str(e))
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "id": req_id if req_id is not None else str(uuid.uuid4()),
        "outputs": [{"name": OUTPUT_NAME, "datatype": "FP32", "shape": [n, 10], "data": logits},
                    {"name": LABEL_NAME, "datatype": "INT64", "shape": [n], "data": labels}],
    }
