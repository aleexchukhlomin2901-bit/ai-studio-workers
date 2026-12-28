# ACE-Step (text-to-music) — RunPod Serverless Worker
#
#   cd runpod-workers && docker build -f ace-step/Dockerfile -t <registry>/ace-step-worker:1.0.0 .
#   # воспроизводимая сборка: --build-arg ACE_STEP_REF=<commit-sha>
#   # без предзагрузки весов в образ: --build-arg PRELOAD_MODEL=0 (+ network volume)
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ARG ACE_STEP_REF=main
ARG PRELOAD_MODEL=1

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/runpod-volume/hf-cache \
    HUGGINGFACE_HUB_CACHE=/runpod-volume/hf-cache \
    WORKER_BACKEND=ace-step \
    WORKER_CHECKPOINT_DIR=/app/checkpoints

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY common ./common
COPY ace-step/requirements.txt ./requirements.txt
RUN python3 -m pip install --upgrade pip \
    && python3 -m pip install -r requirements.txt \
    && python3 -m pip install --no-deps ./common

# G9.80: свежий diffusers регистрирует custom ops с device_types (нужен torch >= 2.6),
# а базовый образ runpod/pytorch содержит 2.4.0. Обновляем torch-стек на cu124
# (CUDA базового образа 12.4), иначе импорт acestep падает на старте воркера.
RUN python3 -m pip install --upgrade \
      "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" \
      --index-url https://download.pytorch.org/whl/cu124

# ACE-Step ставится из исходников с --no-deps: иначе pip заменит CUDA-сборку torch
# на версию из PyPI вместе с torchaudio/torchvision.
RUN python3 -m pip install --no-deps "git+https://github.com/ACE-Step/ACE-Step.git@${ACE_STEP_REF}"

# Веса (≈8.3 ГБ) кладутся в образ, чтобы cold start не зависел от сети HF.
RUN if [ "$PRELOAD_MODEL" = "1" ]; then \
      python3 -c "from huggingface_hub import snapshot_download; snapshot_download('ACE-Step/ACE-Step-v1-3.5B', local_dir='/app/checkpoints')"; \
    fi

COPY ace-step/handler.py ./
COPY ace-step/worker ./worker
COPY ace-step/config ./config

RUN python3 -c "from worker import VERSION; from worker_common.media import make_png; print('build ok', VERSION, len(make_png(8, 8)))"

CMD ["python3", "-u", "handler.py"]
