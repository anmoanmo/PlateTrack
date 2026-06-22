ARG NODE_IMAGE=node:22-bookworm-slim
ARG PYTHON_IMAGE=python:3.11-slim
FROM ${NODE_IMAGE} AS frontend-build

WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PLATETRACK_ROOT=/app \
    PLATETRACK_STORAGE=/data/storage \
    PLATETRACK_DETECTOR_WEIGHTS=/app/models/detector/plate_detector.pt \
    PLATETRACK_RECOGNIZER_WEIGHTS=/app/models/recognizer/current.pt \
    PLATETRACK_DEVICE=cpu

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt ./requirements-docker.txt
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY . .
COPY --from=frontend-build /app/frontend/dist /app/frontend/dist

RUN mkdir -p /data/storage /app/storage/cache/ultralytics /app/storage/cache/matplotlib

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
