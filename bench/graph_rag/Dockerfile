# syntax=docker/dockerfile:1

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 bench

COPY --chown=bench:bench . ./

ENV PYTHONUNBUFFERED=1 \
    HOME=/home/bench \
    HF_HOME=/home/bench/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1

USER 10001


CMD ["python", "run_hotpotqa.py"]
