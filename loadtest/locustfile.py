"""Нагрузочный тест: случайная картинка 28x28 на каждый запрос к /v2/models/mnist/infer."""
import random

from locust import HttpUser, between, task


class InferUser(HttpUser):
    wait_time = between(0.0, 0.1)

    @task
    def infer(self):
        data = [random.uniform(0, 255) for _ in range(784)]
        body = {"inputs": [{"name": "Input3", "datatype": "FP32", "shape": [1, 1, 28, 28], "data": data}]}
        self.client.post("/v2/models/mnist/infer", json=body)
