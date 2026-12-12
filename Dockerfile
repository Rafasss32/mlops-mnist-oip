# Этап 1: инструменты конвертации (onnx и numpy только здесь)
FROM python:3.12-slim AS tools
WORKDIR /build
RUN pip install --no-cache-dir onnx==1.23.2 numpy==2.5.5 safetensors==0.8.0
COPY scripts/convert.py .

# Образ Job model-download (ДЗ2): скачивает mnist-12 и кладёт веса на том
FROM tools AS downloader
ENTRYPOINT ["python", "/build/convert.py"]

# Этап 2: скачать mnist-12 с Hugging Face и сохранить веса в safetensors
FROM tools AS convert
RUN python convert.py mnist-12.onnx model.safetensors && chmod 644 model.safetensors

# Этап 3: зависимости сервиса в отдельный каталог
FROM python:3.12-slim AS deps
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Этап 4: сервис без модели (ДЗ2: модель приходит с тома, MODEL_NAME и MODEL_PATH - из ConfigMap)
FROM python:3.12-slim AS serve
ARG APP_VERSION=1.0.0
RUN python -m pip uninstall -y pip \
    && useradd --create-home --uid 10001 app
COPY --from=deps /install /usr/local
WORKDIR /app
COPY app ./app
ENV APP_VERSION=${APP_VERSION} PYTHONUNBUFFERED=1
USER app
EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "4"]

# Итоговый образ ДЗ1 - только fastapi, uvicorn, safetensors (и их зависимости), модель внутри
FROM serve
COPY --from=convert /build/model.safetensors ./model/model.safetensors
ENV MODEL_NAME=mnist MODEL_PATH=/app/model/model.safetensors
