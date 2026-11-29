# syntax=docker/dockerfile:1

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 seeder

COPY --chown=seeder:seeder graphdbseeder/ ./graphdbseeder/

ENV PYTHONUNBUFFERED=1 \
    HOME=/home/seeder \
    HF_HOME=/home/seeder/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1

USER 10001

# Default job seeds HotpotQA. Override the command to seed
# 2WikiMultiHopQA instead:
#   command: ["python", "-m", "graphdbseeder.TwoWikiMultiHopGraphDbSeeder"]
CMD ["python", "-m", "graphdbseeder.HotpotQqGraphDbSeeder"]
