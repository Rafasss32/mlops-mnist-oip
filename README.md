# MNIST-12 по Open Inference Protocol

Веб-сервис для модели [onnxmodelzoo/mnist-12](https://huggingface.co/onnxmodelzoo/mnist-12)
(распознавание рукописных цифр 28×28, Apache-2.0) по контракту
[Open Inference Protocol](https://github.com/kserve/open-inference-protocol) (KServe V2, REST).

Образ: `ghcr.io/rafasss32/mnist-oip:latest`

## Как устроено

- В образе разрешены только fastapi, uvicorn, grpcio, onnx, safetensors, поэтому нет ни numpy, ни onnxruntime.
- При сборке образа первый этап скачивает `mnist-12.onnx` с Hugging Face и сохраняет веса в
  `model.safetensors` ([scripts/convert.py](scripts/convert.py)). onnx и numpy есть только на этом этапе.
- Сеть (две свёртки 5×5, ReLU, max-pooling, полносвязный слой) посчитана на чистом Python
  ([app/model.py](app/model.py)). Веса читаются из safetensors. Логиты совпадают с onnxruntime
  до 1e-6 (тест `test_matches_onnxruntime`).
- В итоговом образе: fastapi, uvicorn, safetensors и их зависимости, pip удалён. Размер 141 МБ.

## Запуск

```bash
docker run -p 8080:8080 ghcr.io/rafasss32/mnist-oip:latest
```

## API

| Метод | Путь | Ответ |
|---|---|---|
| GET | `/v2/health/live`, `/v2/health/ready` | `{"live": true}`, `{"ready": true}` |
| GET | `/v2` | метаданные сервера |
| GET | `/v2/models/mnist` (и `/versions/12`) | метаданные модели: входы и выходы |
| GET | `/v2/models/mnist/ready` | готовность модели |
| POST | `/v2/models/mnist/infer` (и `/versions/12/infer`) | логиты 10 классов |

Вход `Input3`: FP32, форма `[N, 1, 28, 28]`, 1 ≤ N ≤ 64, пиксели 0..255 (значения вне диапазона
обрезаются). Данные — плоский список или вложенные списки. Выход `Plus214_Output_0`: FP32, `[N, 10]`.
На неверный запрос сервис отвечает 400 с `{"error": "..."}`, на неизвестную модель — 404.

```bash
curl -X POST localhost:8080/v2/models/mnist/infer -H 'content-type: application/json' \
  -d '{"inputs":[{"name":"Input3","datatype":"FP32","shape":[1,1,28,28],"data":[0, 0, ..., 0]}]}'
```

## CI/CD

[.github/workflows/ci.yml](.github/workflows/ci.yml) на каждый пуш в `main`:
1. тесты: совпадение с onnxruntime, контракт, 300 случайных «мусорных» запросов без единого 500;
2. сборка образа, smoke-тест контейнера, проверка размера (< 1 ГБ) и пакетов в образе;
3. публикация в GHCR с тегами `latest` и коротким SHA коммита (на тег `v*` — ещё и с ним).

Локально:

```bash
pip install -r requirements-dev.txt
python scripts/convert.py build/mnist-12.onnx build/model.safetensors
python -m pytest -q tests
```

## Нагрузочное тестирование

[Locust](loadtest/locustfile.py): каждый пользователь шлёт случайную картинку 28×28 без пауз
(0–0,1 с между запросами), 60 секунд. Контейнер ограничен 4 CPU (как на сервере проверки),
uvicorn с 4 воркерами.

| Пользователей | Запросов | Ошибок | RPS | p50, мс | p95, мс | p99, мс | Макс., мс |
|---|---|---|---|---|---|---|---|
| 10 | 4338 | 0 | 72,8 | 80 | 150 | 170 | 219 |
| 50 | 5914 | 0 | 99,1 | 310 | 1100 | 1400 | 1638 |

Память контейнера под нагрузкой — 193 МБ.

Вывод: потолок около 100 запросов в секунду на 4 CPU. Одна картинка считается на чистом Python
около 30 мс, поэтому дальше растёт только очередь, и задержка увеличивается. Ошибок нет ни при какой нагрузке.

```bash
locust -f loadtest/locustfile.py --headless -u 50 -r 50 -t 60s --host http://localhost:8080
```
