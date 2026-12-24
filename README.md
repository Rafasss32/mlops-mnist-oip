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
обрезаются). Данные - плоский список или вложенные списки. Выход `Plus214_Output_0`: FP32, `[N, 10]`.
На неверный запрос сервис отвечает 400 с `{"error": "..."}`, на неизвестную модель - 404.

```bash
curl -X POST localhost:8080/v2/models/mnist/infer -H 'content-type: application/json' \
  -d '{"inputs":[{"name":"Input3","datatype":"FP32","shape":[1,1,28,28],"data":[0, 0, ..., 0]}]}'
```

## CI/CD

[.github/workflows/ci.yml](.github/workflows/ci.yml) на каждый пуш в `main`:
1. тесты: совпадение с onnxruntime, контракт, 300 случайных «мусорных» запросов без единого 500;
2. сборка образа, smoke-тест контейнера, проверка размера (< 1 ГБ) и пакетов в образе;
3. публикация в GHCR с тегами `latest` и коротким SHA коммита (на тег `v*` - ещё и с ним).

Локально:

```bash
pip install -r requirements-dev.txt
python scripts/convert.py build/mnist-12.onnx build/model.safetensors
python -m pytest -q tests
```

## Нагрузочное тестирование

[Locust](loadtest/locustfile.py): каждый пользователь шлёт случайную картинку 28×28 без пауз
(0-0,1 с между запросами), 60 секунд. Контейнер ограничен 4 CPU (как на сервере проверки),
uvicorn с 4 воркерами.

| Пользователей | Запросов | Ошибок | RPS | p50, мс | p95, мс | p99, мс | Макс., мс |
|---|---|---|---|---|---|---|---|
| 10 | 4338 | 0 | 72,8 | 80 | 150 | 170 | 219 |
| 50 | 5914 | 0 | 99,1 | 310 | 1100 | 1400 | 1638 |

Память контейнера под нагрузкой - 193 МБ.

Вывод: потолок около 100 запросов в секунду на 4 CPU. Одна картинка считается на чистом Python
около 30 мс, поэтому дальше растёт только очередь, и задержка увеличивается. Ошибок нет ни при какой нагрузке.

```bash
locust -f loadtest/locustfile.py --headless -u 50 -r 50 -t 60s --host http://localhost:8080
```

## ДЗ2: Kubernetes

Манифесты - в [k8s/](k8s/), параметры для проверки - в [check.yaml](check.yaml),
пример запроса (цифра 7) - [examples/infer-request.json](examples/infer-request.json).

| Объект | Имя | Что делает |
|---|---|---|
| Deployment | `inference` | 2 реплики образа `mnist-oip:1.0.0`, requests/limits, пробы, том модели readOnly |
| Service | `inference` | ClusterIP, порт 8080 |
| ConfigMap | `inference-config` | `MODEL_NAME`, `MODEL_PATH` |
| PVC | `inference-data` | файл модели |
| Job | `model-download` | скачивает mnist-12 и кладёт веса на том |
| HPA | `inference` | 2-3 реплики по CPU (цель 50%) |
| Secret | `inference-db` | пароль тестовой базы признаков (`password`) |
| Deployment, Service | `feature-db` | Redis без диска: сдвиги логитов классов `feature:bias:0..9`, при старте нули |

Сервис грузит модель с `MODEL_PATH` в фоне: пока файла нет или он не загружен, `/v2/health/ready`
отвечает 503, и реплика не Ready. Версия образа (`APP_VERSION`) видна в `GET /v2` в поле `version`
и в метаданных модели в `parameters.app_version`.

База признаков (задание 8): сервис берёт адрес из `DB_HOST`, пароль - из Secret `inference-db`,
и перед ответом прибавляет к логиту каждого класса его сдвиг из Redis. Второй выход `label` - итоговый
класс. Пока база недоступна, `/v2/health/ready` отвечает 503. Пароль в `k8s/secret.yaml` - только для
тестовой базы; скрипт курса подменяет его временным.

### Запуск в kind

```bash
docker build --target serve -t mnist-oip:1.0.0 .
docker build --target serve --build-arg APP_VERSION=2.0.0 -t mnist-oip:2.0.0 .
docker build --target downloader -t mnist-oip-downloader:1.0.0 .
docker pull redis:7.4-alpine
kind create cluster --name mlops
kind load docker-image --name mlops mnist-oip:1.0.0 mnist-oip:2.0.0 mnist-oip-downloader:1.0.0 redis:7.4-alpine
# metrics-server для HPA (в kind - без проверки сертификата kubelet)
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl -n kube-system patch deploy metrics-server --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'

kubectl create namespace hw2
kubectl -n hw2 apply -f k8s/
kubectl -n hw2 wait --for=condition=complete job/model-download --timeout=300s
kubectl -n hw2 rollout status deploy/inference
```

### Проверки

```bash
# DNS из отдельного Pod
kubectl -n hw2 run probe --rm -i --restart=Never --image=curlimages/curl -- \
  curl -s http://inference.hw2.svc.cluster.local:8080/v2/models/mnist
# port-forward: метаданные и inference
kubectl -n hw2 port-forward svc/inference 8080:8080 &
curl -s localhost:8080/v2/models/mnist
curl -s -X POST localhost:8080/v2/models/mnist/infer -H 'content-type: application/json' \
  -d @examples/infer-request.json
# смена MODEL_NAME через ConfigMap
kubectl -n hw2 patch configmap inference-config -p '{"data":{"MODEL_NAME":"mnist-v2"}}'
kubectl -n hw2 rollout restart deploy/inference && kubectl -n hw2 rollout status deploy/inference
curl -s localhost:8080/v2/models/mnist-v2
# восстановление после удаления Pod (модель с того же тома, Job не перезапускается)
kubectl -n hw2 delete pod -l app=inference --wait=false
kubectl -n hw2 rollout status deploy/inference && kubectl -n hw2 get job,pods
# обновление и откат (задание 6)
kubectl -n hw2 set image deploy/inference inference=mnist-oip:2.0.0
kubectl -n hw2 rollout status deploy/inference && curl -s localhost:8080/v2
kubectl -n hw2 rollout undo deploy/inference
kubectl -n hw2 rollout status deploy/inference && curl -s localhost:8080/v2
# HPA под нагрузкой (задание 7)
kubectl -n hw2 create configmap load-request --from-file=examples/infer-request.json
kubectl -n hw2 run load --image=curlimages/curl --overrides='{"spec":{"volumes":[{"name":"r","configMap":{"name":"load-request"}}],"containers":[{"name":"load","image":"curlimages/curl","volumeMounts":[{"name":"r","mountPath":"/r"}],"command":["sh","-c","while true; do curl -s -o /dev/null -X POST http://inference:8080/v2/models/mnist/infer -H content-type:application/json -d @/r/infer-request.json; done"]}]}}'
kubectl -n hw2 get hpa inference -w      # 2 -> 3
kubectl -n hw2 delete pod load            # через ~1 мин после снятия нагрузки снова 2
# база признаков (задание 8): сдвиг класса 3 меняет ответ с 7 на 3
curl -s -X POST localhost:8080/v2/models/mnist/infer -d @examples/infer-request.json   # label: [7]
kubectl -n hw2 exec deploy/feature-db -c redis -- redis-cli SET feature:bias:3 100000
curl -s -X POST localhost:8080/v2/models/mnist/infer -d @examples/infer-request.json   # label: [3]
```

Если Docker работает на cgroup v1, kubelet 1.37 в kind не стартует; тогда кластер создаётся с конфигом:

```yaml
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
kubeadmConfigPatches:
  - |
    kind: KubeletConfiguration
    failCgroupV1: false
```

### Результаты прогона (kind 0.33, Kubernetes 1.37.0, 21.12.2026)

Развёртывание: Job `model-download` завершился за 9 с, на томе `model.safetensors` 24 408 байт,
обе реплики Ready.

```text
NAME                       STATUS     COMPLETIONS   DURATION
job.batch/model-download   Complete   1/1           9s
pod/inference-657794698b-9r46d   1/1     Running
pod/inference-657794698b-j5zfk   1/1     Running
persistentvolumeclaim/inference-data   Bound   100Mi   RWO
```

DNS из отдельного Pod и port-forward:

```text
$ curl -s http://inference.hw2.svc.cluster.local:8080/v2/models/mnist
{"name":"mnist","versions":["12"],"platform":"python-pure","inputs":[{"name":"Input3", ...}]}
$ curl -s -X POST localhost:8080/v2/models/mnist/infer -d @examples/infer-request.json
{"model_name":"mnist","model_version":"12","id":"example-7","outputs":[{"name":"Plus214_Output_0",
 "datatype":"FP32","shape":[1,10],"data":[-1944.3,839.9,3157.5,2500.9,-4332.7,-3732.9,-6287.3,7373.0,-1093.5,708.5]}]}
```

Максимум логитов у класса 7 на каждой из двух реплик (запрос через `kubectl exec` в каждый Pod).

| Проверка | Результат |
|---|---|
| `MODEL_NAME=mnist-v2` в ConfigMap + `rollout restart` | `/v2/models/mnist-v2` отдаёт `"name":"mnist-v2"`, старое имя - 404 |
| Удалены обе реплики | снова 2/2 Ready; в логах `model mnist loaded from /models/model.safetensors`; Job по-прежнему 1/1, не перезапускался |
| `set image mnist-oip:2.0.0` | `GET /v2` → `"version":"2.0.0"` |
| `rollout undo` | `GET /v2` → `"version":"1.0.0"` |

HPA под нагрузкой (Pod `load` шлёт запросы без пауз):

```text
11:08:24  cpu: 121%/50%   REPLICAS 2
11:08:34  cpu: 158%/50%   REPLICAS 3    <- New size: 3; cpu above target
          (нагрузка снята)
11:09:54  cpu: 1%/50%     REPLICAS 3
11:10:54  cpu: 1%/50%     REPLICAS 2    <- New size: 2; All metrics below target
```

Скрипт курса (`hw2-windows-amd64 -manifests`, kind, 24.12.2026): 13 из 13.

```text
PASS  2/2  Deployment, реплики и ресурсы
PASS  2/2  Service, DNS и inference
PASS  2/2  Пробы и восстановление реплик
PASS  2/2  Загрузка и сохранность модели на PVC
PASS  2/2  ConfigMap и смена имени модели
PASS  1/1  Обновление и откат
PASS  1/1  База признаков и Secret
PASS  1/1  Масштабирование HPA
```
