"""MNIST-12 (ONNX Model Zoo) на чистом Python: веса из safetensors, без numpy и onnxruntime.

Граф модели: Conv5x5(1->8, SAME) + bias -> ReLU -> MaxPool2 -> Conv5x5(8->16, SAME) + bias
-> ReLU -> MaxPool3 -> Flatten(256) -> MatMul(256x10) + bias. Вход: [N, 1, 28, 28], пиксели 0..255.
"""
from array import array
from operator import mul

from safetensors import deserialize

K = 5      # размер ядра свёрток
PAD = 2    # SAME для ядра 5 и шага 1


def _load(path: str) -> dict[str, tuple[list[int], list[float]]]:
    with open(path, "rb") as f:
        raw = f.read()
    tensors = {}
    for name, info in deserialize(raw):
        if info["dtype"] != "F32":
            raise ValueError(f"{name}: ожидался F32, в файле {info['dtype']}")
        values = array("f")
        values.frombytes(bytes(info["data"]))
        tensors[name] = (list(info["shape"]), values.tolist())
    return tensors


def _rows(values: list[float], n_rows: int) -> list[list[float]]:
    size = len(values) // n_rows
    return [values[i * size:(i + 1) * size] for i in range(n_rows)]


def _conv_relu_pool(x: list[float], cin: int, size: int, weights, bias, pool: int) -> list[float]:
    """Свёртка SAME + bias, ReLU и MaxPool(pool, шаг pool). x: [cin, size, size] построчно."""
    p = size + 2 * PAD
    padded = [[0.0] * p for _ in range(cin * p)]   # строки: канал c, строка y -> c * p + y
    for c in range(cin):
        for y in range(size):
            row = padded[c * p + y + PAD]
            row[PAD:PAD + size] = x[(c * size + y) * size:(c * size + y + 1) * size]

    cout = len(weights)
    conv = [[0.0] * (size * size) for _ in range(cout)]
    for y in range(size):
        rows = [padded[c * p + y + ky] for c in range(cin) for ky in range(K)]
        for xx in range(size):
            patch = [v for r in rows for v in r[xx:xx + K]]   # порядок (c, ky, kx), как у весов
            pos = y * size + xx
            for o in range(cout):
                conv[o][pos] = sum(map(mul, patch, weights[o])) + bias[o]

    out_size = size // pool
    out = []
    for o in range(cout):
        ch = conv[o]
        for oy in range(out_size):
            for ox in range(out_size):
                m = 0.0   # ReLU перед max-пулингом равен max(0, max окна)
                for dy in range(pool):
                    base = (oy * pool + dy) * size + ox * pool
                    m = max(m, max(ch[base:base + pool]))
                out.append(m)
    return out


class Mnist12:
    INPUT_SIZE = 28 * 28

    def __init__(self, path: str):
        t = _load(path)
        self.w1 = _rows(t["conv1.weight"][1], 8)
        self.b1 = t["conv1.bias"][1]
        self.w2 = _rows(t["conv2.weight"][1], 16)
        self.b2 = t["conv2.bias"][1]
        fc = _rows(t["fc.weight"][1], 256)                     # [256][10]
        self.fc_cols = [[fc[i][j] for i in range(256)] for j in range(10)]
        self.fc_b = t["fc.bias"][1]

    def predict_one(self, pixels: list[float]) -> list[float]:
        """pixels: 784 чисел (одна картинка 28x28 построчно) -> 10 логитов."""
        h = _conv_relu_pool(pixels, 1, 28, self.w1, self.b1, pool=2)   # [8, 14, 14]
        h = _conv_relu_pool(h, 8, 14, self.w2, self.b2, pool=3)        # [16, 4, 4]
        return [sum(map(mul, h, col)) + b for col, b in zip(self.fc_cols, self.fc_b)]
