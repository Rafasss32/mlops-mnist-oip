# Этап 1: скачать mnist-12 с Hugging Face и сохранить веса в safetensors (onnx и numpy только здесь)
FROM python:3.12-slim AS convert
WORKDIR /build
RUN pip install --no-cache-dir onnx==1.23.2 numpy==2.5.5 safetensors==0.8.0
COPY scripts/convert.py .
RUN python convert.py mnist-12.onnx model.safetensors && chmod 644 model.safetensors

# Этап 2: зависимости сервиса в отдельный каталог
FROM python:3.12-slim AS deps
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Этап 3: итоговый образ — только fastapi, uvicorn, safetensors (и их зависимости), без pip
FROM python:3.12-slim
RUN python -m pip uninstall -y pip \
    && useradd --create-home --uid 10001 app
COPY --from=deps /install /usr/local
WORKDIR /app
COPY app ./app
COPY --from=convert /build/model.safetensors ./model/model.safetensors
ENV MODEL_PATH=/app/model/model.safetensors PYTHONUNBUFFERED=1
USER app
EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "4"]
